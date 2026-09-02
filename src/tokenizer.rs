//! SentencePiece BPE over the vocabulary in the GGUF metadata: a flat token
//! list with a score each, merged greedily by score. A GPT-2 style `merges`
//! vocabulary is a different algorithm and gets rejected at load.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::gguf::{Error, Metadata, Result, Value};

const TOKENS: &str = "tokenizer.ggml.tokens";
const SCORES: &str = "tokenizer.ggml.scores";
const TYPES: &str = "tokenizer.ggml.token_type";

const CONTROL: u32 = 3;
const BYTE: u32 = 6;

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

        // A duplicated piece keeps its last id, which is what llama.cpp's own
        // loop leaves behind.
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

    /// Losing the BOS that llama.cpp prepends shifts every position by one and
    /// degrades the output with no visible error, so `add_bos` is not defaulted.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            out.push(self.bos);
        }
        if text.is_empty() {
            return out;
        }

        // U+2581 is the word-boundary marker, and SentencePiece encodes text as
        // if it began with one: the dummy prefix.
        let text = format!("\u{2581}{}", text.replace(' ', "\u{2581}"));

        let mut syms: Vec<Sym> = text
            .char_indices()
            .enumerate()
            .map(|(i, (start, c))| Sym {
                start,
                len: c.len_utf8(),
                prev: i as i32 - 1,
                next: i as i32 + 1,
            })
            .collect();
        syms.last_mut().unwrap().next = -1;

        let mut queue = BinaryHeap::new();
        for i in 1..syms.len() {
            self.offer(&text, &syms, i - 1, i, &mut queue);
        }

        while let Some(Bigram { left: at, len, .. }) = queue.pop() {
            let at = at.0;
            let left = &syms[at];
            let right = match usize::try_from(left.next) {
                Ok(r) => &syms[r],
                Err(_) => continue,
            };
            // The queue keeps entries that a later merge invalidated. Both ends
            // still being their original length is what makes this one live.
            if left.len == 0 || left.len + right.len != len {
                continue;
            }

            let (dead, next) = (left.next as usize, right.next);
            syms[at].len = len;
            syms[at].next = next;
            syms[dead].len = 0;
            if let Ok(n) = usize::try_from(next) {
                syms[n].prev = at as i32;
                self.offer(&text, &syms, at, n, &mut queue);
            }
            if let Ok(p) = usize::try_from(syms[at].prev) {
                self.offer(&text, &syms, p, at, &mut queue);
            }
        }

        // Symbol 0 is never the right half of a merge, so it stays the head.
        let mut at = 0i32;
        while let Ok(i) = usize::try_from(at) {
            let s = &syms[i];
            self.push_piece(&text[s.start..s.start + s.len], &mut out);
            at = s.next;
        }
        out
    }

    fn offer(
        &self,
        text: &str,
        syms: &[Sym],
        left: usize,
        right: usize,
        q: &mut BinaryHeap<Bigram>,
    ) {
        let len = syms[left].len + syms[right].len;
        let joined = &text[syms[left].start..syms[left].start + len];
        if let Some(&id) = self.ids.get(joined) {
            q.push(Bigram {
                key: score_key(self.scores[id as usize]),
                left: Reverse(left),
                len,
            });
        }
    }

    /// Appends one token's text: `▁` becomes a space, a `<0xHH>` token becomes
    /// that byte, and a control token contributes nothing. It appends bytes
    /// rather than chars because 0x80..=0xFF as a char would re-encode to two.
    pub fn push_bytes(&self, id: u32, out: &mut Vec<u8>) {
        let kind = self.kinds.get(id as usize).copied().unwrap_or(1);
        let Some(text) = self.token(id) else { return };
        if kind == CONTROL {
            return;
        }
        if kind == BYTE {
            if let Some(byte) = byte_token(text) {
                out.push(byte);
                return;
            }
        }
        out.extend_from_slice(text.replace('\u{2581}', " ").as_bytes());
    }

    /// The dummy prefix is left in, so a prompt decodes with a leading space.
    /// That is also how llama.cpp prints a continuation, which is what the
    /// decode loop needs.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            self.push_bytes(id, &mut bytes);
        }
        // A generation can stop mid-character, so a bad tail is expected here.
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// An unmatched piece becomes one `<0xHH>` token per byte. It is always a
    /// single character, since a merge is only ever offered when it is in vocab.
    fn push_piece(&self, piece: &str, out: &mut Vec<u32>) {
        if let Some(&id) = self.ids.get(piece) {
            out.push(id);
            return;
        }
        for byte in piece.bytes() {
            let key = format!("<0x{byte:02X}>");
            out.push(self.ids.get(&key).copied().unwrap_or(self.unk));
        }
    }
}

fn array<'a>(meta: &'a Metadata, key: &'static str) -> Result<&'a [Value]> {
    meta.get(key)
        .and_then(Value::as_array)
        .ok_or(Error::MissingKey(key))
}

fn byte_token(text: &str) -> Option<u8> {
    let hex = text.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(hex, 16).ok()
}

fn id_key(meta: &Metadata, key: &'static str) -> Result<u32> {
    meta.u32(key).ok_or(Error::MissingKey(key))
}

/// A byte range into the normalised text plus its surviving neighbours. A merge
/// grows the left symbol and zeroes the right, so `len == 0` means gone.
struct Sym {
    start: usize,
    len: usize,
    prev: i32,
    next: i32,
}

/// Popped highest score first, ties toward the left, which is the order
/// llama.cpp's spm priority queue uses.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Bigram {
    key: u32,
    left: Reverse<usize>,
    len: usize,
}

/// An f32's bits reordered into a u32 that sorts the same way: invert a
/// negative, set the sign bit on a positive. Scores are -inf but never NaN.
fn score_key(score: f32) -> u32 {
    let bits = score.to_bits();
    if score < 0.0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}
