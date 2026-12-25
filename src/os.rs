//! The two things the engine asks the operating system for outside `std`.

use std::ffi::CStr;
#[cfg(target_os = "macos")]
use std::{
    ffi::{c_char, c_void},
    ptr::null_mut,
};

extern "C" {
    fn getrusage(who: i32, usage: *mut u8) -> i32;
}

/// Peak resident set of this process, in bytes.
///
/// `struct rusage` opens with two 16-byte timevals, so `ru_maxrss` is the fifth
/// machine word on both platforms; reading words skips declaring the tail,
/// which differs. The units differ too: macOS bytes, Linux kilobytes, which
/// has been misread here before. Linux also carries the value across
/// `execve`, so a fresh process floors at whatever it replaced.
pub fn peak_rss() -> u64 {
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
}
