//! SentencePiece BPE over the vocabulary stored in the GGUF metadata.
//!
//! This is the `llama` scheme: a flat token list with a score each, merged
//! greedily by score. GPT-2 style `merges` vocabularies are a different
//! algorithm and are rejected at load, since they carry no scores.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::gguf::{Error, Metadata, Result, Value};

const TOKENS: &str = "tokenizer.ggml.tokens";
const SCORES: &str = "tokenizer.ggml.scores";
const TYPES: &str = "tokenizer.ggml.token_type";

const CONTROL: u32 = 3;

pub struct Tokenizer {
    tokens: Vec<String>,
    ids: HashMap<String, u32>,
    scores: Vec<f32>,
    kinds: Vec<u32>,
    pub bos: u32,
    pub eos: u32,
    unk: u32,
}

impl Tokenizer {
    pub fn from_metadata(meta: &Metadata) -> Result<Self> {
        let tokens: Vec<String> = array(meta, TOKENS)?
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        let scores: Vec<f32> = array(meta, SCORES)?
            .iter()
            .filter_map(Value::as_f32)
            .collect();
        let kinds: Vec<u32> = array(meta, TYPES)?
            .iter()
            .filter_map(Value::as_u32)
            .collect();
        if scores.len() != tokens.len() || kinds.len() != tokens.len() {
            return Err(Error::VocabMismatch {
                tokens: tokens.len(),
                scores: scores.len().min(kinds.len()),
            });
        }

        // Later entries win, matching the id a llama.cpp loader keeps for a
        // duplicated piece. Duplicates are rare but SmolLM-style vocabularies
        // have them.
        let ids = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();

        Ok(Self {
            tokens,
            ids,
            scores,
            kinds,
            bos: id_key(meta, "tokenizer.ggml.bos_token_id")?,
            eos: id_key(meta, "tokenizer.ggml.eos_token_id")?,
            unk: meta.u32("tokenizer.ggml.unknown_token_id").unwrap_or(0),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }
}

fn array<'a>(meta: &'a Metadata, key: &'static str) -> Result<&'a [Value]> {
    meta.get(key)
        .and_then(Value::as_array)
        .ok_or(Error::MissingKey(key))
}

fn id_key(meta: &Metadata, key: &'static str) -> Result<u32> {
    meta.u32(key).ok_or(Error::MissingKey(key))
}

/// One element of the working sequence, as a byte range into the normalised
/// text plus the neighbours it can still merge with. A merge writes the joined
/// length into the left symbol and sets the right one to zero, so `len == 0`
/// marks a symbol that no longer exists.
struct Sym {
    start: usize,
    len: usize,
    prev: i32,
    next: i32,
}

/// A merge llama.cpp's spm tokenizer would consider. `Ord` puts the highest
/// score first and breaks ties toward the left, which is the order its
/// priority queue pops in.
struct Bigram {
    score: f32,
    left: usize,
    len: usize,
}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .partial_cmp(&other.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Bigram {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Bigram {}
