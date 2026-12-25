//! What `inferrs bench` reports: the machine, throughput at several context
//! lengths, and peak resident set.

use std::fmt;
use std::num::NonZeroUsize;
use std::process::Command;
use std::time::Duration;

use crate::model::Op;
use crate::session::Session;
use crate::tokenizer::Tokenizer;

/// Host facts, with `None` wherever the platform will not say.
///
/// Core count is free. Memory is not, and neither `sysinfo` nor `libc` is worth
/// a third dependency for four numbers, so this shells out and accepts that
/// anything but macOS and Linux prints `unknown`.
#[derive(Default)]
pub struct Machine {
    pub cores: Option<usize>,
    pub total_ram: Option<u64>,
    pub free_ram: Option<u64>,
}

impl Machine {
    pub fn probe() -> Self {
        let (total_ram, free_ram) = if cfg!(target_os = "macos") {
            (sysctl_u64("hw.memsize"), vm_stat_reclaimable())
        } else if cfg!(target_os = "linux") {
            let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
            (
                meminfo_bytes(&meminfo, "MemTotal"),
                meminfo_bytes(&meminfo, "MemAvailable"),
            )
        } else {
            (None, None)
        };
        Self {
            cores: std::thread::available_parallelism()
                .ok()
                .map(NonZeroUsize::get),
            total_ram,
            free_ram,
        }
    }
}

impl fmt::Display for Machine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cores = match self.cores {
            Some(n) => format!("{n} logical"),
            None => "unknown".into(),
        };
        writeln!(f, "machine")?;
        writeln!(f, "  cores   {cores}")?;
        writeln!(
            f,
            "  memory  {} total, {} free",
            gb(self.total_ram),
            gb(self.free_ram)
        )?;
        write!(
            f,
            "  os      {} {}",
            std::env::consts::OS,
            std::env::consts::ARCH
        )
    }
}

fn gb(bytes: Option<u64>) -> String {
    match bytes {
        Some(n) => format!("{:.1} GB", n as f64 / 1e9),
        None => "unknown".into(),
    }
}

fn stdout_of(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

fn sysctl_u64(key: &str) -> Option<u64> {
    stdout_of("sysctl", &["-n", key])?.trim().parse().ok()
}

/// `Pages free` alone reads a few hundred MB on a machine with room to spare:
/// macOS keeps inactive and speculative pages mapped until something asks for
/// them. Those two plus purgeable are the pool a large run actually draws on,
/// and are the pool a memory watchdog has to gate on. Free swap is the wrong
/// number: macOS pins it low while several GB stay reclaimable.
fn vm_stat_reclaimable() -> Option<u64> {
    reclaimable(&stdout_of("vm_stat", &[])?)
}

fn reclaimable(out: &str) -> Option<u64> {
    let page: u64 = out
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let pages: u64 = [
        "Pages free",
        "Pages inactive",
        "Pages speculative",
        "Pages purgeable",
    ]
    .iter()
    .filter_map(|k| vm_stat_pages(out, k))
    .sum();
    Some(pages * page)
}

fn vm_stat_pages(text: &str, key: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with(key))?;
    line.split(':')
        .nth(1)?
        .trim()
        .trim_end_matches('.')
        .parse()
        .ok()
}

/// Both fields are in kB, whatever the unit column says.
fn meminfo_bytes(text: &str, key: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with(&format!("{key}:")))?;
    Some(line.split_whitespace().nth(1)?.parse::<u64>().ok()? * 1024)
}

/// One row of the throughput table: the same prompt run `repeat` times, with
/// prefill and decode rates kept per pass so the spread survives to the print.
pub struct Point {
    pub prompt_tokens: usize,
    pub context: usize,
    pub prefill: Vec<f64>,
    pub decode: Vec<f64>,
    /// Milliseconds per decoded token, by op, one entry per pass.
    pub ops: [Vec<f64>; Op::NAMES.len()],
}

pub struct Plan {
    pub contexts: Vec<usize>,
    pub steps: usize,
    pub repeat: usize,
}

/// Repeated until it reaches the target length. Content does not matter to the
/// timings — attention costs the same per position whatever the token is — but
/// a real sentence keeps the sampled continuations from looking like a bug.
const FILLER: &str = "The engine maps the model file once and reads every tensor straight out of \
    those pages, so a longer prompt buys more attention work and not another copy of the weights.";

/// Prefill a prompt of about `target` tokens, then decode `plan.steps` from
/// there. Targets past the model's context are pulled back to it rather than
/// dropped, so a 512-token model still reports three rows.
pub fn measure(session: &mut Session<'_>, plan: &Plan) -> Vec<Point> {
    let room = session.max_seq().saturating_sub(plan.steps + 1);
    let mut targets: Vec<usize> = plan.contexts.iter().map(|&c| c.clamp(1, room)).collect();
    targets.sort_unstable();
    targets.dedup();

    let mut points = Vec::new();
    for target in targets {
        let prompt = prompt_of(session.tokenizer(), target);
        let mut point = Point {
            prompt_tokens: 0,
            context: 0,
            prefill: Vec::new(),
            decode: Vec::new(),
            ops: Default::default(),
        };
        for _ in 0..plan.repeat {
            let (_, stats) = session.generate(&prompt, plan.steps, &mut |_, _| {});
            point.prompt_tokens = stats.prompt_tokens;
            point.context = stats.context;
            point.prefill.push(rate(stats.prompt_tokens, stats.prefill));
            point.decode.push(rate(stats.decode_passes, stats.decode));
            for (ms, spent) in point.ops.iter_mut().zip(stats.ops.spent) {
                ms.push(spent.as_secs_f64() * 1e3 / stats.decode_passes.max(1) as f64);
            }
        }
        points.push(point);
    }
    points
}

fn rate(tokens: usize, d: Duration) -> f64 {
    let secs = d.as_secs_f64();
    if tokens == 0 || secs <= 0.0 {
        0.0
    } else {
        tokens as f64 / secs
    }
}

/// Binary search on word count for a prompt of at least `target` tokens. Every
/// word encodes to one token or more, so twice the target bounds the search;
/// growing a word at a time would cost hundreds of encodes for the long point.
fn prompt_of(tok: &Tokenizer, target: usize) -> String {
    let words: Vec<&str> = FILLER.split_whitespace().collect();
    let build = |n: usize| -> String {
        words
            .iter()
            .cycle()
            .take(n)
            .copied()
            .collect::<Vec<_>>()
            .join(" ")
    };
    let (mut lo, mut hi) = (1, 2 * target.max(1));
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if tok.encode(&build(mid), true).len() < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    build(lo)
}

pub struct Report {
    pub model: String,
    /// Metadata parse and weight binding only. The pages themselves fault in
    /// during the first prefill, which is why the first point of a run reads
    /// slower than the same point measured second.
    pub load: Duration,
    pub threads: usize,
    pub steps: usize,
    pub repeat: usize,
    pub points: Vec<Point>,
    pub peak_rss: u64,
    /// Print where a decoded token's time goes, under the throughput table.
    pub ops: bool,
}

impl Report {
    fn header(&self) -> String {
        let mut s = format!("  {:>7}  {:>13}", "prompt", "prefill tok/s");
        if self.repeat > 1 {
            s.push_str(&format!("  {:>7}", "spread"));
        }
        s.push_str(&format!("  {:>9}  {:>12}", "context", "decode tok/s"));
        if self.repeat > 1 {
            s.push_str(&format!("  {:>7}", "spread"));
        }
        s
    }

    /// Median milliseconds per token for each op, a column per context.
    fn budget(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "\ndecode ms per token\n  {:<10}", "context")?;
        for p in &self.points {
            write!(f, "  {:>8}        ", p.context)?;
        }
        let total = |p: &Point| p.ops.iter().map(|ms| median(ms)).sum::<f64>();
        for (i, name) in Op::NAMES.iter().enumerate() {
            write!(f, "\n  {name:<10}")?;
            for p in &self.points {
                let ms = median(&p.ops[i]);
                write!(f, "  {ms:>8.3}  {:>4.1}%", 100.0 * ms / total(p))?;
            }
        }
        write!(f, "\n  {:<10}", "sum")?;
        for p in &self.points {
            write!(f, "  {:>8.3}       ", total(p))?;
        }
        writeln!(f)
    }

    fn row(&self, p: &Point) -> String {
        let mut s = format!("  {:>7}  {:>13.1}", p.prompt_tokens, median(&p.prefill));
        if self.repeat > 1 {
            s.push_str(&format!("  {:>7.1}", spread(&p.prefill)));
        }
        s.push_str(&format!("  {:>9}  {:>12.1}", p.context, median(&p.decode)));
        if self.repeat > 1 {
            s.push_str(&format!("  {:>7.1}", spread(&p.decode)));
        }
        s
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "model   {}", self.model)?;
        writeln!(f, "  load    {:.2}s", self.load.as_secs_f64())?;
        writeln!(f, "  decode  {} threads", self.threads)?;
        writeln!(f)?;
        let passes = if self.repeat > 1 {
            format!("median of {} passes, spread is max - min", self.repeat)
        } else {
            "one pass".into()
        };
        writeln!(
            f,
            "throughput  {} tokens per row, the first one from prefill, {passes}",
            self.steps
        )?;
        writeln!(f, "{}", self.header())?;
        for p in &self.points {
            writeln!(f, "{}", self.row(p))?;
        }
        if self.ops {
            self.budget(f)?;
        }
        writeln!(f)?;
        write!(f, "peak rss  {:.1} MB", self.peak_rss as f64 / 1e6)
    }
}

fn median(xs: &[f64]) -> f64 {
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    match v.len() {
        0 => 0.0,
        n if n % 2 == 1 => v[n / 2],
        n => (v[n / 2 - 1] + v[n / 2]) / 2.0,
    }
}

fn spread(xs: &[f64]) -> f64 {
    let lo = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if xs.is_empty() {
        0.0
    } else {
        hi - lo
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `vm_stat` on this laptop, cut to the lines that are read. Both numbers
    /// in it are load-bearing: 16 KiB pages are Apple silicon and 4 KiB is
    /// everything else, and `Pages active` is the one class that is not free.
    const VM_STAT: &str = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               3000.
Pages active:                           500000.
Pages inactive:                           2000.
Pages speculative:                         500.
Pages wired down:                       200000.
Pages purgeable:                           100.
";

    #[test]
    fn vm_stat_adds_up_the_reclaimable_classes() {
        let pages = 3000 + 2000 + 500 + 100;
        assert_eq!(reclaimable(VM_STAT), Some(pages * 16384));
        assert_eq!(reclaimable("no page size here"), None);
    }

    #[test]
    fn meminfo_reads_kilobytes() {
        let text = "MemTotal:       16117684 kB\nMemFree:          123456 kB\nMemAvailable:    8000000 kB\n";
        assert_eq!(meminfo_bytes(text, "MemTotal"), Some(16_117_684 * 1024));
        assert_eq!(meminfo_bytes(text, "MemAvailable"), Some(8_000_000 * 1024));
        assert_eq!(meminfo_bytes(text, "Hugepagesize"), None);
    }

    #[test]
    fn median_is_the_middle_pass_not_the_mean() {
        assert_eq!(median(&[9.0, 1.0, 5.0]), 5.0);
        assert_eq!(median(&[1.0, 3.0]), 2.0);
        assert_eq!(spread(&[9.0, 1.0, 5.0]), 8.0);
        assert_eq!(spread(&[]), 0.0);
    }
}
