//! What `inferrs bench` reports: the machine, throughput at several context
//! lengths, and peak resident set.

use std::fmt;
use std::num::NonZeroUsize;
use std::process::Command;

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
/// and are what `bench/harness/watchdog.sh` gated against.
fn vm_stat_reclaimable() -> Option<u64> {
    let out = stdout_of("vm_stat", &[])?;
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
    .filter_map(|k| vm_stat_pages(&out, k))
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
