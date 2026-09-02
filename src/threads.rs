//! Decode runs in a private rayon pool capped at 16 threads; prefill keeps the
//! global pool, being compute-bound and actually scaling. Capping is the
//! finding: decode peaked at 16 on every machine from 20 to 128 cores, and
//! degraded up to 2x past that. The 16 itself is not tuned: the optimum moves
//! with model size rather than core count, and the first TinyLlama-1.1B sweep
//! peaked at 32, so this constant costs the 1.1B model about 10%. One number
//! cannot serve two models whose optima differ by 2x. `INFERRS_DECODE_THREADS`
//! overrides it, and 0 uncaps.

use std::num::NonZeroUsize;
use std::sync::OnceLock;

pub const DECODE_MAX_THREADS: usize = 16;

pub const DECODE_THREADS_ENV: &str = "INFERRS_DECODE_THREADS";

/// `None` means "stay on the global pool", the answer whenever a cap would not
/// actually narrow it — idle threads in a second pool buy nothing.
fn resolve(available: usize, requested: Option<usize>) -> Option<usize> {
    let cap = match requested {
        Some(0) => return None,
        Some(n) => n,
        None => DECODE_MAX_THREADS,
    };
    (cap < available).then_some(cap)
}

fn requested_from_env() -> Option<usize> {
    let raw = std::env::var(DECODE_THREADS_ENV).ok()?;
    match raw.trim() {
        "" => None,
        // A typo here would silently measure the default width, so warn. Do
        // not abort: this should never stop someone generating text.
        s => s.parse().ok().or_else(|| {
            eprintln!("warning: {DECODE_THREADS_ENV}={raw:?} is not a thread count; ignoring it");
            None
        }),
    }
}

fn pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        let width = resolve(cores, requested_from_env())?;
        rayon::ThreadPoolBuilder::new()
            .num_threads(width)
            .thread_name(|i| format!("inferrs-decode-{i}"))
            .build()
            .map_err(|e| {
                eprintln!("warning: no {width}-thread decode pool ({e}); using the global")
            })
            .ok()
    })
    .as_ref()
}

/// `rayon::current_num_threads` is pool-relative, so the band split in
/// `matmul_q8` picks up the narrower width with no kernel change. Band count
/// cannot reorder a k-ascending chain, hence the bit-identity gate.
pub fn with_decode_pool<T: Send, F: FnOnce() -> T + Send>(f: F) -> T {
    match pool() {
        Some(p) => p.install(f),
        None => f(),
    }
}

#[must_use]
pub fn decode_threads() -> usize {
    pool().map_or_else(
        rayon::current_num_threads,
        rayon::ThreadPool::current_num_threads,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cap_binds_only_where_it_narrows_the_pool() {
        assert_eq!(resolve(128, None), Some(DECODE_MAX_THREADS));
        // An M1 Pro has 10 cores, so 16 is a no-op there; so is exactly 16,
        // because a second pool of the same width buys nothing.
        assert_eq!(resolve(10, None), None);
        assert_eq!(resolve(DECODE_MAX_THREADS, None), None);
        assert_eq!(
            resolve(DECODE_MAX_THREADS + 1, None),
            Some(DECODE_MAX_THREADS)
        );
        assert_eq!(resolve(1, None), None);
    }

    #[test]
    fn an_override_narrows_below_the_cap_but_never_above_the_machine() {
        // The first line is the case the width gate runs on this laptop.
        assert_eq!(resolve(10, Some(2)), Some(2));
        assert_eq!(resolve(128, Some(32)), Some(32));
        assert_eq!(resolve(10, Some(64)), None);
        assert_eq!(resolve(10, Some(10)), None);
    }

    #[test]
    fn zero_asks_for_the_global_pool_back() {
        assert_eq!(resolve(128, Some(0)), None);
        assert_eq!(resolve(10, Some(0)), None);
    }

    /// `install` must hand back the closure's value rather than swallow it, and
    /// the pool it installs must be the one `current_num_threads` reports —
    /// that equality is what lets the band split in `matmul_q8` stay unchanged.
    #[test]
    fn the_pool_is_what_the_kernels_see() {
        let seen = with_decode_pool(rayon::current_num_threads);
        assert_eq!(seen, decode_threads());
        assert!(seen >= 1);
        assert_eq!(with_decode_pool(|| 6 * 7), 42);
    }
}
