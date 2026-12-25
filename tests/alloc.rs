//! A decode step must not touch the heap once the session is warm.
//!
//! The counter wraps the system allocator for this whole test binary, the
//! worker threads included, so it sees a `vec!` inside a kernel as well as one here.
//! One test per binary: a second one running beside it would be counted too.

mod fixture;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use inferrs::gguf::{Cursor, Header, Mapping, Metadata, TensorTable};
use inferrs::model::Model;
use inferrs::sampling::Sampler;
use inferrs::session::Session;
use inferrs::tokenizer::Tokenizer;

struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static HEAP: Counting = Counting;

/// Allocations made while generating `n` tokens, prefill and all.
fn count(session: &mut Session<'_>, n: usize) -> usize {
    let before = ALLOCS.load(Relaxed);
    let (ids, _) = session.generate("Once upon a time", n, &mut |_, _| {});
    assert_eq!(
        ids.len(),
        n,
        "stopped early, so the two runs do not compare"
    );
    ALLOCS.load(Relaxed) - before
}

/// Two runs that differ only in how many decode steps they take. The prompt,
/// the prefill and the output vector cost the same in both and cancel.
#[test]
fn a_decode_step_allocates_nothing() {
    for name in [
        "Llama-160M-Chat-v1.Q8_0.gguf",
        "tinyllama-1.1b-chat-v1.0.Q8_0.gguf",
    ] {
        let Some(path) = fixture::present(name) else {
            continue;
        };
        let map = Mapping::open(&path).unwrap();
        let mut cur = Cursor::new(&map);
        let header = Header::parse(&mut cur).unwrap();
        let meta = Metadata::parse(&mut cur, header.metadata_count).unwrap();
        let table = TensorTable::parse(&mut cur, header.tensor_count, &meta).unwrap();
        let tok = Tokenizer::from_metadata(&meta).unwrap();
        let model = Model::load(&meta, &table, &map, 128).unwrap();
        let mut session = Session::new(model, tok, Sampler::greedy());

        count(&mut session, 4);
        let (short, long) = (count(&mut session, 4), count(&mut session, 20));
        assert_eq!(
            long,
            short,
            "{name}: 16 more decode steps made {} more allocations",
            long as i64 - short as i64
        );
    }
}
