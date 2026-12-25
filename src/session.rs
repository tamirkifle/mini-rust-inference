//! One prompt in, tokens out: prefill once, then decode until `-n` or EOS.

use std::fmt;
use std::time::{Duration, Instant};

use crate::model::{Model, OpClock};
use crate::os::{peak_rss, Faults};
use crate::sampling::Sampler;
use crate::tokenizer::Tokenizer;

/// Wall clock for one `Session::generate`, split into its two halves.
#[derive(Default)]
pub struct Stats {
    /// Filled in by the caller: nothing here can see the load happen.
    pub load: Duration,
    pub prompt_tokens: usize,
    /// Prompt forward plus sampling the first token: time to first token.
    pub prefill: Duration,
    /// The mapped weights are first read in prefill, so their faults are here.
    pub prefill_faults: Faults,
    pub decode_faults: Faults,
    /// Forward passes inside `decode`, one per token after the first.
    pub decode_passes: usize,
    pub decode: Duration,
    /// The same decode time, split by kind of op.
    pub ops: OpClock,
    /// Every token the sampler picked, EOS included. The first comes from
    /// prefill, so this is `decode_passes + 1` unless the run was `-n 0`.
    pub sampled: usize,
    /// Tokens in the KV cache when the run stopped.
    pub context: usize,
    pub stopped_at_eos: bool,
    /// How many threads the kernels ran on.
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
        writeln!(f, "load     {:.3}s", self.load.as_secs_f64())?;
        writeln!(
            f,
            "prefill  {} tokens in {:.2}s ({:.1} tok/s)",
            self.prompt_tokens,
            self.prefill.as_secs_f64(),
            rate(self.prompt_tokens, self.prefill),
        )?;
        writeln!(
            f,
            "decode   {} passes in {:.2}s ({:.1} tok/s) at context {} on {} threads",
            self.decode_passes,
            self.decode.as_secs_f64(),
            rate(self.decode_passes, self.decode),
            self.context,
            self.threads,
        )?;
        // Depends on prompt length as much as on decode speed, so it sits
        // beside the two rates and never replaces them. `-n 0` has no first
        // token to put a time on.
        if self.sampled > 0 {
            let total = self.prefill + self.decode;
            writeln!(
                f,
                "total    {} tokens in {:.2}s ({:.1} tok/s), first token at {:.3}s",
                self.sampled,
                total.as_secs_f64(),
                rate(self.sampled, total),
                self.prefill.as_secs_f64(),
            )?;
        }
        let (p, d) = (self.prefill_faults, self.decode_faults);
        writeln!(
            f,
            "faults   prefill {} minor, {} major; decode {} minor, {} major",
            p.minor, p.major, d.minor, d.major
        )?;
        write!(f, "peak rss {:.1} MB", self.peak_rss as f64 / 1e6)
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

    pub fn threads(&self) -> usize {
        self.model.threads()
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

        // The first token comes out of the prompt's logits, so it is prefill's:
        // `-n 16` is one prefill and 15 decode passes, as llama.cpp counts it.
        // `-n 0` still prefills, which is how to time prefill alone.
        let (start, faults) = (Instant::now(), Faults::now());
        self.model.forward(&ids, 0);
        self.model.take_clock();
        let mut logits = self.model.logits();
        let first = (steps > 0).then(|| self.sampler.pick(logits));
        stats.prefill = start.elapsed();
        stats.prefill_faults = Faults::since(faults);
        self.pos = ids.len();

        let mut out: Vec<u32> = Vec::with_capacity(steps);
        let (start, faults) = (Instant::now(), Faults::now());
        if let Some(mut next) = first {
            stats.sampled = 1;
            loop {
                on_step(next, logits);
                if next == self.tok.eos {
                    stats.stopped_at_eos = true;
                    break;
                }
                out.push(next);
                // The next `forward` writes at `pos`, so it needs a row free.
                if out.len() == steps || self.pos >= self.model.max_seq() {
                    break;
                }
                // The cache holds 0..pos, so the token just pushed goes in at `pos`.
                logits = self.model.forward(&[next], self.pos);
                self.pos += 1;
                stats.decode_passes += 1;
                next = self.sampler.pick(logits);
                stats.sampled += 1;
            }
        }
        stats.decode = start.elapsed();
        stats.decode_faults = Faults::since(faults);
        stats.ops = self.model.take_clock();
        stats.context = self.pos;
        stats.peak_rss = peak_rss();
        stats.threads = self.model.threads();
        (out, stats)
    }
}
