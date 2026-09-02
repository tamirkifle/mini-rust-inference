//! One prompt in, tokens out: prefill once, then decode until `-n` or EOS.

use std::fmt;
use std::time::Duration;

/// Wall clock for one `Session::generate`, in the two halves that behave
/// differently.
#[derive(Default)]
pub struct Stats {
    /// Mapping the file and binding the weights. Filled in by the caller,
    /// which is the only place that can see the load happen.
    pub load: Duration,
    pub prompt_tokens: usize,
    pub prefill: Duration,
    pub decoded: usize,
    pub decode: Duration,
    /// Tokens in the KV cache when the run stopped.
    pub context: usize,
    pub stopped_at_eos: bool,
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
    /// Two traps for whoever reads these numbers later.
    ///
    /// Prefill on a short prompt mostly measures first-touch page faults on the
    /// mapped weight file, not throughput: the old engine reported 3.15 tok/s
    /// for a 13-token prompt and 60.2 tok/s for a 388-token one, same binary
    /// and same machine. And decode rate means nothing without the context it
    /// was measured at, because attention is O(context) — the 162M model drops
    /// 44% between a 38-token and an 806-token context. Hence the trailing
    /// `at context N`.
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
            "decode   {} tokens in {:.2}s ({:.1} tok/s) at context {}",
            self.decoded,
            self.decode.as_secs_f64(),
            rate(self.decoded, self.decode),
            self.context,
        )?;
        write!(f, "peak rss {:.1} MB", self.peak_rss as f64 / 1e6)
    }
}

/// Peak resident set of this process, in bytes.
///
/// `struct rusage` starts with two 16-byte timevals, so `ru_maxrss` is the
/// fifth machine word on both platforms we build for. Reading it as words
/// avoids declaring the rest of the struct, whose tail differs.
///
/// The units do not agree: macOS reports bytes, Linux reports kilobytes. That
/// has been misread here before, in both directions.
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Pins the unit. Reading `ru_maxrss` as kilobytes on macOS, or the wrong
    /// word of the struct, misses by 1024x or by orders of magnitude.
    #[test]
    fn peak_rss_counts_bytes_that_were_actually_touched() {
        const CHUNK: usize = 192 << 20;
        let before = peak_rss();
        let mut pages = vec![0u8; CHUNK];
        for i in (0..CHUNK).step_by(4096) {
            pages[i] = 1;
        }
        let after = peak_rss();
        assert!(before > 1 << 20, "peak rss before allocating: {before}");
        let grew = after.saturating_sub(before);
        assert!(
            (CHUNK as u64..2 * CHUNK as u64).contains(&grew),
            "touched {CHUNK} bytes, peak rss moved {grew}"
        );
        assert_eq!(pages[CHUNK - 4096], 1);
    }
}
