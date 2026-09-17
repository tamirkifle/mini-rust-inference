//! Prompt token IDs recorded from `mini-rust-inference`, a predecessor engine
//! that agrees with llama.cpp on these prompts. They were captured with its
//! binary, not this one, so nothing here regenerates them.
//!
//! The two vocabularies are both 32000-entry llama SentencePiece and still
//! disagree on "café", "crab" and runs of spaces, so neither table is
//! redundant.

mod fixture;

use inferrs::gguf::{Cursor, Error, Header, Mapping, Metadata};
use inferrs::tokenizer::Tokenizer;

const PROMPTS: &[&str] = &[
    "The capital of France is",
    "Hello",
    "hello world",
    "Once upon a time, in a land far away, there lived a small dog.",
    "What's 2+3? Let me think...",
    "Le café est très chaud",
    "def fib(n): return fib(n-1) + fib(n-2)",
    "  double  spaces  ",
    "日本語のテキスト",
    "A crab 🦀 walks sideways across the beach at dawn, then vanishes into the surf without leaving a single footprint behind.",
];

#[rustfmt::skip]
const LLAMA160M: &[&[u32]] = &[
    &[1, 450, 7483, 310, 3444, 338],
    &[1, 15043],
    &[1, 22172, 3186],
    &[1, 9038, 2501, 263, 931, 29892, 297, 263, 2982, 2215, 3448, 29892, 727, 10600, 263, 2319, 11203, 29889],
    &[1, 1724, 29915, 29879, 29871, 29906, 29974, 29941, 29973, 2803, 592, 1348, 856],
    &[1, 951, 274, 28059, 707, 9577, 10329, 566],
    &[1, 822, 18755, 29898, 29876, 1125, 736, 18755, 29898, 29876, 29899, 29896, 29897, 718, 18755, 29898, 29876, 29899, 29906, 29897],
    &[1, 259, 3765, 29871, 8162, 259],
    &[1, 29871, 30325, 30346, 30968, 30199, 30572, 30454, 30255, 30279],
    &[1, 319, 274, 4201, 29871, 243, 162, 169, 131, 17042, 2039, 2625, 1994, 4822, 278, 25695, 472, 27470, 29892, 769, 1109, 17006, 964, 278, 1190, 29888, 1728, 10124, 263, 2323, 3661, 2158, 5742, 29889],
];

#[rustfmt::skip]
const TINYLLAMA: &[&[u32]] = &[
    &[1, 450, 7483, 310, 3444, 338],
    &[1, 15043],
    &[1, 22172, 3186],
    &[1, 9038, 2501, 263, 931, 29892, 297, 263, 2982, 2215, 3448, 29892, 727, 10600, 263, 2319, 11203, 29889],
    &[1, 1724, 29915, 29879, 29871, 29906, 29974, 29941, 29973, 2803, 592, 1348, 856],
    &[1, 951, 5777, 29888, 29948, 707, 9577, 10329, 566],
    &[1, 822, 18755, 29898, 29876, 1125, 736, 18755, 29898, 29876, 29899, 29896, 29897, 718, 18755, 29898, 29876, 29899, 29906, 29897],
    &[1, 1678, 1867, 431, 280, 259, 22854, 259],
    &[1, 29871, 30325, 30346, 30968, 30199, 30572, 30454, 30255, 30279],
    &[1, 319, 12220, 29890, 29871, 243, 162, 169, 131, 6686, 29879, 2625, 1994, 4822, 278, 25695, 472, 27470, 29892, 769, 1109, 17006, 964, 278, 1190, 29888, 1728, 10124, 263, 2323, 3661, 2158, 5742, 29889],
];

fn metadata(name: &str) -> Option<Metadata> {
    let path = fixture::present(name)?;
    let map = Mapping::open(&path).unwrap();
    let mut cur = Cursor::new(&map);
    let header = Header::parse(&mut cur).unwrap();
    Some(Metadata::parse(&mut cur, header.metadata_count).unwrap())
}

fn load(name: &str) -> Option<Tokenizer> {
    Some(Tokenizer::from_metadata(&metadata(name)?).unwrap())
}

#[test]
fn prompt_tokens_match_the_reference() {
    let models = [
        ("Llama-160M-Chat-v1.Q8_0.gguf", LLAMA160M),
        ("tinyllama-1.1b-chat-v1.0.Q8_0.gguf", TINYLLAMA),
    ];
    let mut seen = 0;
    for (name, want) in models {
        let Some(tok) = load(name) else { continue };
        assert_eq!(tok.vocab_size(), 32000, "{name}");
        assert_eq!((tok.bos, tok.eos), (1, 2), "{name}");
        for (prompt, want) in PROMPTS.iter().zip(want) {
            assert_eq!(&tok.encode(prompt, true), want, "{name}: {prompt:?}");
            seen += 1;
        }
    }
    eprintln!("{seen} prompts checked");
}

#[test]
fn the_reference_ids_decode_back_to_the_prompt() {
    let Some(tok) = load("Llama-160M-Chat-v1.Q8_0.gguf") else {
        return;
    };
    for (prompt, ids) in PROMPTS.iter().zip(LLAMA160M) {
        // BOS is a control token and disappears; the dummy prefix does not.
        assert_eq!(tok.decode(ids), format!(" {prompt}"));
    }
}

#[test]
fn bos_is_the_only_token_an_empty_prompt_makes() {
    let Some(tok) = load("Llama-160M-Chat-v1.Q8_0.gguf") else {
        return;
    };
    assert_eq!(tok.encode("", true), vec![1]);
    assert_eq!(tok.encode("", false), vec![]);
    assert_eq!(tok.encode("The capital", false), vec![450, 7483]);
}

/// SmolLM2 carries `tokenizer.ggml.merges` and no scores, which this algorithm
/// cannot use. It has to say which key it wanted rather than panic on the
/// missing array.
#[test]
fn a_gpt2_vocabulary_is_rejected_by_name() {
    let Some(meta) = metadata("SmolLM2-135M-Instruct-Q8_0.gguf") else {
        return;
    };
    assert!(meta.get("tokenizer.ggml.merges").is_some());
    let err = Tokenizer::from_metadata(&meta).err().unwrap();
    assert!(matches!(err, Error::MissingKey("tokenizer.ggml.scores")));
    assert_eq!(
        err.to_string(),
        "metadata key tokenizer.ggml.scores is missing"
    );
}
