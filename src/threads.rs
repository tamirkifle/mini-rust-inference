//! The threads every kernel runs on.
//!
//! A decode step is dozens of kernels of 20 to 400 microseconds, each split
//! over all threads and joined before the next one starts. Rayon hands work to
//! sleeping threads through a queue, and `cargo bench --bench stream` put that
//! at 40 to 90 microseconds a split. Here the workers spin on one counter
//! between jobs, and eight of them take six microseconds to hand out and join.

use crate::os::sysctl;
use std::any::Any;
use std::cell::UnsafeCell;
use std::num::NonZeroUsize;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

/// A ceiling for wide machines, not a tuned value. On x86 nodes of 64 and 128
/// CPUs, 16 threads decode within 10% of the best width, and 128 threads lose
/// 32% to 55% of it.
pub const MAX_THREADS: usize = 16;

pub const THREADS_ENV: &str = "INFERRS_THREADS";

/// Polls before a worker gives its core back. Covers the serial work between
/// two kernels and the sampling between two tokens; an idle session stops
/// burning CPU within a millisecond or so.
const SPINS: u32 = 1 << 15;

type Job = *const (dyn Fn(usize) + Sync);

/// On its own cache line pair, so the workers polling `epoch` are not slowed
/// down by the others counting down `busy`.
#[repr(align(128))]
struct Line<T>(T);

struct Shared {
    /// Goes up by one per job, after `job` and `busy` are written.
    epoch: Line<AtomicUsize>,
    /// Workers that have not finished the current job.
    busy: Line<AtomicUsize>,
    job: UnsafeCell<Option<Job>>,
    quit: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

// SAFETY: `job` is the only field that is not `Sync`. `Team::run` writes it
// while every worker waits for `epoch`, and they read it only after they see
// the new value, which the Release/Acquire pair orders after the write.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

/// The calling thread plus `width - 1` workers that run one closure together.
/// `run` takes `&mut self`, so two jobs in flight do not compile.
pub struct Team {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Team {
    pub fn new(width: usize) -> Self {
        let shared = Arc::new(Shared {
            epoch: Line(AtomicUsize::new(0)),
            busy: Line(AtomicUsize::new(0)),
            job: UnsafeCell::new(None),
            quit: AtomicBool::new(false),
            panic: Mutex::new(None),
        });
        // Pushed one by one, so if a spawn fails `Drop` stops the others.
        let mut team = Self {
            shared,
            workers: Vec::new(),
        };
        for t in 1..width {
            let shared = Arc::clone(&team.shared);
            let worker = thread::Builder::new()
                .name(format!("inferrs-{t}"))
                .spawn(move || work(&shared, t))
                .expect("cannot start a worker thread");
            team.workers.push(worker);
        }
        team
    }

    pub fn width(&self) -> usize {
        self.workers.len() + 1
    }

    /// Call `f(t)` once on every thread, `t` in `0..width`, and return when the
    /// last call has. A panic in any of them comes out here.
    pub fn run(&mut self, f: &(dyn Fn(usize) + Sync)) {
        if self.workers.is_empty() {
            return f(0);
        }
        // SAFETY: only the lifetime changes. Nothing below returns or unwinds
        // before `busy` is back to 0, and a worker does not touch `job` after
        // its decrement, so `f` outlives every use of it.
        let job = unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), Job>(std::ptr::from_ref(f))
        };
        unsafe { *self.shared.job.get() = Some(job) };
        self.shared
            .busy
            .0
            .store(self.workers.len(), Ordering::Relaxed);
        self.shared.epoch.0.fetch_add(1, Ordering::Release);
        // One atomic swap each unless the worker really is parked.
        for w in &self.workers {
            w.thread().unpark();
        }
        let mine = catch_unwind(AssertUnwindSafe(|| f(0)));
        let mut spins = 0u32;
        while self.shared.busy.0.load(Ordering::Acquire) != 0 {
            // More threads than cores: the one waited for may need this core.
            // Wrapping, because an overflow panic here would unwind past `f`.
            spins = spins.wrapping_add(1);
            if spins % SPINS == 0 {
                thread::yield_now();
            }
            std::hint::spin_loop();
        }
        let theirs = self.shared.panic.lock().unwrap().take();
        if let Some(p) = mine.err().or(theirs) {
            resume_unwind(p);
        }
    }

    /// Cut `out` into pieces of `chunk` and give each to whichever thread asks
    /// next, so a slow core takes fewer of them. `f` gets the index its piece
    /// starts at, and the thread's own entry of `scratch`.
    pub fn split<T: Send, S: Send>(
        &mut self,
        out: &mut [T],
        chunk: usize,
        scratch: &mut [S],
        f: impl Fn(usize, &mut [T], &mut S) + Sync,
    ) {
        self.split_each([(out, chunk)], scratch, |_, start, piece, s| {
            f(start, piece, s)
        });
    }

    /// `split` over several outputs in one job. `f` also gets which of them its
    /// piece is from.
    pub fn split_each<T: Send, S: Send, const N: usize>(
        &mut self,
        outs: [(&mut [T], usize); N],
        scratch: &mut [S],
        f: impl Fn(usize, usize, &mut [T], &mut S) + Sync,
    ) {
        assert!(scratch.len() >= self.width(), "one scratch per thread");
        let outs = outs.map(|(out, chunk)| {
            assert!(chunk > 0, "a split needs a chunk size");
            (Raw(out.as_mut_ptr()), out.len(), chunk)
        });
        let pieces: usize = outs
            .iter()
            .map(|(_, len, chunk)| len.div_ceil(*chunk))
            .sum();
        let (next, scratch) = (AtomicUsize::new(0), Raw(scratch.as_mut_ptr()));
        let job = |t: usize| {
            // SAFETY: `t` is this thread's alone for the whole of `run`.
            let mine = unsafe { &mut *scratch.at(t) };
            loop {
                let mut i = next.fetch_add(1, Ordering::Relaxed);
                if i >= pieces {
                    break;
                }
                let mut which = 0;
                while i >= outs[which].1.div_ceil(outs[which].2) {
                    i -= outs[which].1.div_ceil(outs[which].2);
                    which += 1;
                }
                let (out, len, chunk) = &outs[which];
                let start = i * chunk;
                // SAFETY: `fetch_add` hands every piece out once, so no two
                // overlap, and `outs` stays borrowed until `run` returns.
                let piece = unsafe {
                    std::slice::from_raw_parts_mut(out.at(start), *chunk.min(&(len - start)))
                };
                f(which, start, piece, mine);
            }
        };
        // One piece is not worth waking anybody for.
        if pieces <= 1 {
            job(0);
        } else {
            self.run(&job);
        }
    }
}

impl Drop for Team {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::Relaxed);
        self.shared.epoch.0.fetch_add(1, Ordering::Release);
        for w in self.workers.drain(..) {
            w.thread().unpark();
            // A worker catches its own panics, so there is nothing in here.
            let _ = w.join();
        }
    }
}

/// A base pointer the threads of one job may share.
struct Raw<T>(*mut T);

// SAFETY: `split` gives every thread its own elements, and `T: Send` there.
unsafe impl<T: Send> Sync for Raw<T> {}

impl<T> Raw<T> {
    unsafe fn at(&self, i: usize) -> *mut T {
        unsafe { self.0.add(i) }
    }
}

fn work(shared: &Shared, t: usize) {
    let mut seen = 0usize;
    loop {
        let mut spins = 0;
        while shared.epoch.0.load(Ordering::Acquire) == seen {
            if spins < SPINS {
                spins += 1;
                std::hint::spin_loop();
            } else {
                // Returns at once if `run` has unparked this thread since, and
                // may return for no reason. The loop condition covers both.
                thread::park();
            }
        }
        // `run` cannot start another job until this one is counted down, so
        // the counter is exactly one ahead.
        seen = seen.wrapping_add(1);
        if shared.quit.load(Ordering::Relaxed) {
            return;
        }
        // SAFETY: see `Shared` for the read and `run` for the lifetime.
        let job = unsafe { &*(*shared.job.get()).expect("an epoch comes with a job") };
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| job(t))) {
            let mut first = shared.panic.lock().unwrap();
            if first.is_none() {
                *first = Some(p);
            } else {
                // Dropping a payload may panic too, and then `busy` never
                // reaches 0.
                std::mem::forget(p);
            }
        }
        shared.busy.0.fetch_sub(1, Ordering::Release);
    }
}

/// How many threads a model gets, from the machine and `INFERRS_THREADS`.
pub fn width() -> usize {
    let cores = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    // Every split waits for its last piece, and an efficiency core needs
    // several times as long for one. Linux names no such count.
    let fast = sysctl(c"hw.perflevel0.physicalcpu").map_or(cores, |n| n as usize);
    resolve(cores, fast, requested())
}

fn resolve(cores: usize, fast: usize, requested: Option<usize>) -> usize {
    match requested {
        // Spinning threads that share a core wait for each other, so asking
        // for more than there are is never what someone wants.
        Some(n) => n.clamp(1, cores),
        None => fast.clamp(1, cores.min(MAX_THREADS)),
    }
}

fn requested() -> Option<usize> {
    let raw = std::env::var(THREADS_ENV).ok()?;
    match raw.trim() {
        "" => None,
        // A typo here would silently measure the default width, so warn. Do
        // not abort: this should never stop someone generating text.
        s => s.parse().ok().filter(|n| *n > 0).or_else(|| {
            eprintln!("warning: {THREADS_ENV}={raw:?} is not a thread count; ignoring it");
            None
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lost wakeups and overlapping chunks both show up as a wrong count. The
    /// pauses let workers park, which back-to-back jobs never do.
    #[test]
    fn every_chunk_runs_exactly_once_over_many_jobs() {
        let mut team = Team::new(4);
        let mut out = vec![0u32; 1003];
        let mut calls = vec![0usize; 4];
        for job in 0..3000 {
            if job % 1000 == 0 {
                thread::sleep(std::time::Duration::from_millis(20));
            }
            team.split(&mut out, 7, &mut calls, |start, piece, calls| {
                *calls += 1;
                for (i, v) in piece.iter_mut().enumerate() {
                    *v += (start + i) as u32;
                }
            });
        }
        assert!(out.iter().enumerate().all(|(i, &v)| v == 3000 * i as u32));
        assert_eq!(calls.iter().sum::<usize>(), 3000 * 1003usize.div_ceil(7));
    }

    /// The job borrows the caller's stack, so a panic must wait for the other
    /// threads before it leaves `run`, and the team must work afterwards.
    #[test]
    fn a_panic_on_any_thread_comes_out_of_run() {
        let mut team = Team::new(3);
        for bad in 0..3 {
            let caught = catch_unwind(AssertUnwindSafe(|| {
                team.run(&|t| assert!(t != bad, "thread {t}"));
            }));
            assert!(caught.is_err(), "the panic on thread {bad} was lost");
            let hits = AtomicUsize::new(0);
            team.run(&|_| _ = hits.fetch_add(1, Ordering::Relaxed));
            assert_eq!(hits.into_inner(), 3);
        }
        let caught = catch_unwind(AssertUnwindSafe(|| team.run(&|_| panic!("everyone"))));
        assert!(caught.is_err());
    }

    #[test]
    fn the_width_is_capped_and_an_override_is_not() {
        assert_eq!(resolve(128, 128, None), MAX_THREADS);
        assert_eq!(resolve(10, 8, None), 8);
        assert_eq!(resolve(4, 8, None), 4);
        assert_eq!(resolve(10, 8, Some(10)), 10);
        assert_eq!(resolve(128, 128, Some(32)), 32);
        assert_eq!(resolve(10, 8, Some(64)), 10);
    }
}
