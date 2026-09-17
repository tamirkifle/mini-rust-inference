//! One prompt in, tokens out: prefill once, then decode until `-n` or EOS.

use std::fmt;
use std::time::{Duration, Instant};

use crate::model::Model;
use crate::sampling::Sampler;
use crate::threads;
use crate::tokenizer::Tokenizer;

/// Wall clock for one `Session::generate`, split into its two halves.
#[derive(Default)]
pub struct Stats {
    /// Filled in by the caller: nothing here can see the load happen.
    pub load: Duration,
    pub prompt_tokens: usize,
    pub prefill: Duration,
    pub decoded: usize,
    pub decode: Duration,
    /// Tokens in the KV cache when the run stopped.
    pub context: usize,
    pub stopped_at_eos: bool,
    /// Width of the pool decode actually ran in, capped or not.
    pub threads: usize,
    pub peak_rss: u64,
}

fn rate(n: usize, d: Duration) -> f64 {
    let secs = d.as_secs_f64();
    if n == 0 || secs <= 0.0 {
        0.0
    } else {
        n as f64 / secs
    }
}

impl fmt::Display for Stats {
    /// Prefill on a short prompt measures first-touch page faults on the mapped
    /// weights more than throughput: one 6-token prompt reads 36.2 tok/s on a
    /// cold run and 180.1 on the next, same binary. And decode rate is
    /// meaningless without its context, since attention is O(context) and the
    /// 160M model loses 30.9% of it between context 95 and 831. Hence the
    /// trailing `at context N`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "load     {:.2}s", self.load.as_secs_f64())?;
        writeln!(
            f,
            "prefill  {} tokens in {:.2}s ({:.1} tok/s)",
            self.prompt_tokens,
            self.prefill.as_secs_f64(),
            rate(self.prompt_tokens, self.prefill),
        )?;
        writeln!(
            f,
            "decode   {} tokens in {:.2}s ({:.1} tok/s) at context {} on {} threads",
            self.decoded,
            self.decode.as_secs_f64(),
            rate(self.decoded, self.decode),
            self.context,
            self.threads,
        )?;
        write!(f, "peak rss {:.1} MB", self.peak_rss as f64 / 1e6)
    }
}

/// Peak resident set of this process, in bytes.
///
/// `struct rusage` opens with two 16-byte timevals, so `ru_maxrss` is the fifth
/// machine word on both platforms; reading words skips declaring the tail,
/// which differs. The units differ too: macOS bytes, Linux kilobytes, which
/// has been misread here before. Linux also carries the value across
/// `execve`, so a fresh process floors at whatever it replaced.
pub fn peak_rss() -> u64 {
    extern "C" {
        fn getrusage(who: i32, usage: *mut u8) -> i32;
    }
    const RUSAGE_SELF: i32 = 0;

    let mut words = [0i64; 32];
    if unsafe { getrusage(RUSAGE_SELF, words.as_mut_ptr().cast()) } != 0 {
        return 0;
    }
    let maxrss = words[4].max(0) as u64;
    if cfg!(target_os = "macos") {
        maxrss
    } else {
        maxrss * 1024
    }
}

/// A model, its tokenizer, its sampler, and how far the KV cache is filled.
pub struct Session<'a> {
    model: Model<'a>,
    tok: Tokenizer,
    sampler: Sampler,
    pos: usize,
}

impl<'a> Session<'a> {
    pub fn new(model: Model<'a>, tok: Tokenizer, sampler: Sampler) -> Self {
        Self {
            model,
            tok,
            sampler,
            pos: 0,
        }
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }

    /// Clamped to the file's own context, so a caller sizing a prompt against
    /// it cannot ask `forward` for a position the cache has no row for.
    pub fn max_seq(&self) -> usize {
        self.model.max_seq()
    }

    /// Prefill `prompt` from position zero, then decode at most `steps` tokens.
    /// `on_step` sees every sampled token with the logits row it came from, so
    /// `--dump-logits` and streaming share one loop. The returned ids stop short
    /// of EOS; the callback still sees it.
    pub fn generate(
        &mut self,
        prompt: &str,
        steps: usize,
        on_step: &mut dyn FnMut(u32, &[f32]),
    ) -> (Vec<u32>, Stats) {
        let ids = self.tok.encode(prompt, true);
        let mut stats = Stats {
            prompt_tokens: ids.len(),
            ..Stats::default()
        };

        let start = Instant::now();
        let mut logits = self.model.forward(&ids, 0).to_vec();
        stats.prefill = start.elapsed();
        self.pos = ids.len();

        let start = Instant::now();
        let mut out: Vec<u32> = Vec::with_capacity(steps);
        for step in 0..steps {
            if step > 0 {
                // Prefill left the cache holding 0..prompt_len, so the token
                // sampled last step is the input at `pos` and at no other.
                let prev = &out[step - 1..step];
                let model = &mut self.model;
                let pos = self.pos;
                logits = threads::with_decode_pool(|| model.forward(prev, pos).to_vec());
                self.pos += 1;
            }
            let next = self.sampler.pick(&logits);
            on_step(next, &logits);
            if next == self.tok.eos {
                stats.stopped_at_eos = true;
                break;
            }
            out.push(next);
            // The next `forward` writes at `pos`, so it needs a row free.
            if self.pos >= self.model.max_seq() {
                break;
            }
        }
        stats.decode = start.elapsed();
        stats.decoded = out.len();
        stats.context = self.pos;
        stats.peak_rss = peak_rss();
        stats.threads = threads::decode_threads();
        (out, stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pins the unit: reading kilobytes on macOS, or the wrong word of the
    /// struct, misses by 1024x or worse.
    #[test]
    fn peak_rss_counts_bytes_that_were_actually_touched() {
        const CHUNK: usize = 192 << 20;
        let mut pages = vec![0u8; CHUNK];
        for i in (0..CHUNK).step_by(4096) {
            pages[i] = 1;
        }
        // Absolute, not a delta against a reading from before the allocation:
        // Linux carries `ru_maxrss` across `execve`, so that earlier reading is
        // cargo's peak and not ours. The rest of the suite stays under 15 MB,
        // well clear of both edges.
        let after = peak_rss();
        assert!(
            (CHUNK as u64..2 * CHUNK as u64).contains(&after),
            "touched {CHUNK} bytes, peak rss reads {after}"
        );
        assert_eq!(pages[CHUNK - 4096], 1);
    }
}
