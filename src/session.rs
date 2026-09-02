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
