//! What the engine asks the operating system for outside `std`.

use std::ffi::CStr;
#[cfg(target_os = "macos")]
use std::{
    ffi::{c_char, c_void},
    ptr::null_mut,
};

extern "C" {
    fn getrusage(who: i32, usage: *mut u8) -> i32;
}

/// `struct rusage` as machine words. It opens with two 16-byte timevals and
/// then holds only `long`s, in the same order on macOS and Linux as far as this
/// reads. Past that the two differ, and words skip declaring it.
fn rusage() -> [i64; 32] {
    const RUSAGE_SELF: i32 = 0;
    let mut words = [0i64; 32];
    // SAFETY: the struct is 144 bytes on both, and `words` is 256.
    if unsafe { getrusage(RUSAGE_SELF, words.as_mut_ptr().cast()) } != 0 {
        return [0; 32];
    }
    words
}

/// Peak resident set of this process, in bytes.
///
/// macOS counts it in bytes and Linux in kilobytes, which has been misread here
/// before. Linux also carries the value across `execve`, so a fresh process
/// floors at whatever it replaced.
pub fn peak_rss() -> u64 {
    let maxrss = rusage()[4].max(0) as u64;
    if cfg!(target_os = "macos") {
        maxrss
    } else {
        maxrss * 1024
    }
}

/// Page faults of this process so far. A minor one finds its page in memory
/// and only has to map it; a major one waits for the disk.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Faults {
    pub minor: u64,
    pub major: u64,
}

impl Faults {
    pub fn now() -> Self {
        let words = rusage();
        Self {
            minor: words[8].max(0) as u64,
            major: words[9].max(0) as u64,
        }
    }

    /// The ones since `earlier`.
    pub fn since(earlier: Self) -> Self {
        let now = Self::now();
        Self {
            minor: now.minor - earlier.minor,
            major: now.major - earlier.major,
        }
    }
}

/// An integer `sysctl`, on macOS. `None` elsewhere, and for a name this chip
/// does not have.
pub fn sysctl(name: &CStr) -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn sysctlbyname(
                name: *const c_char,
                old: *mut c_void,
                old_len: *mut usize,
                new: *mut c_void,
                new_len: usize,
            ) -> i32;
        }
        // Some names are an i32 and some an i64. Little-endian, so the short
        // ones land in the low half of the zeroed word.
        let (mut value, mut len) = (0u64, size_of::<u64>());
        let old = (&raw mut value).cast();
        // SAFETY: `name` is a C string, and at most `len` bytes go to `value`.
        let ok = unsafe { sysctlbyname(name.as_ptr(), old, &mut len, null_mut(), 0) } == 0;
        ok.then_some(value)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = name;
        None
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

    /// The first write to a fresh page is a minor fault, on every system. How
    /// much one fault maps differs: 16 KB here, and 2 MB on a Linux that hands
    /// out huge pages.
    #[test]
    fn faults_count_the_pages_touched_first() {
        const PAGES: usize = 4096;
        let before = Faults::now();
        let mut fresh = vec![0u8; PAGES * 16384];
        for i in (0..fresh.len()).step_by(16384) {
            fresh[i] = 1;
        }
        let got = Faults::since(before);
        let huge = (fresh.len() >> 21) as u64;
        assert!(got.minor >= huge, "{got:?} for {PAGES} pages");
        assert_eq!(fresh[0], 1);
    }
}
