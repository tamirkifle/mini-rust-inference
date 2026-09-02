//! Header counts read from the three files in `models/`, checked against what
//! llama.cpp reports for them. Skipped when the models are not present — they
//! are a gitignored symlink into another checkout.

use inferrs::gguf::{Cursor, Header, Mapping};

// tensor count, metadata count. From `llm <model> --tensors` and from
// tools/, not from this crate.
const EXPECTED: &[(&str, u64, u64)] = &[
    ("Llama-160M-Chat-v1.Q8_0.gguf", 111, 38),
    ("SmolLM2-135M-Instruct-Q8_0.gguf", 272, 37),
    ("tinyllama-1.1b-chat-v1.0.Q8_0.gguf", 201, 23),
];

#[test]
fn header_counts_match_llama_cpp() {
    let mut seen = 0;
    for &(name, tensors, metadata) in EXPECTED {
        let path = format!("models/{name}");
        if !std::path::Path::new(&path).exists() {
            continue;
        }
        let map = Mapping::open(&path).unwrap();
        let header = Header::parse(&mut Cursor::new(&map)).unwrap();
        assert_eq!(header.version, 3, "{name}");
        assert_eq!(
            (header.tensor_count, header.metadata_count),
            (tensors, metadata),
            "{name}"
        );
        seen += 1;
    }
    eprintln!("checked {seen} of {} models", EXPECTED.len());
}
