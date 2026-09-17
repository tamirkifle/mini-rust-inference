//! Two Q8_0 conversions of Llama-160M carry the same 111 tensors under the same
//! filename and agree on no offset or metadata count. Byte length tells them
//! apart, which is all a fixture pinned to one of them needs.

// Each test binary gets its own copy and uses one helper, not both.
#![allow(dead_code)]

const RECORDED: &[(&str, u64)] = &[
    ("Llama-160M-Chat-v1.Q8_0.gguf", 173_356_480),
    ("SmolLM2-135M-Instruct-Q8_0.gguf", 144_811_360),
    ("tinyllama-1.1b-chat-v1.0.Q8_0.gguf", 1_170_781_568),
];

/// CI has no `models/`, so a miss skips. `INFERRS_REQUIRE_MODELS=1` makes it
/// fail instead, which is what stops a broken symlink from looking like a pass.
fn skip(why: String) -> Option<String> {
    assert!(
        std::env::var_os("INFERRS_REQUIRE_MODELS").is_none(),
        "{why}"
    );
    eprintln!("{why}; skipping");
    None
}

pub fn present(name: &str) -> Option<String> {
    let path = format!("models/{name}");
    if std::path::Path::new(&path).exists() {
        return Some(path);
    }
    skip(format!("no {path}"))
}

pub fn recorded(name: &str) -> Option<String> {
    let want = RECORDED
        .iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("{name} has no recorded length"))
        .1;
    let path = present(name)?;
    let meta = std::fs::metadata(&path).unwrap();
    if meta.len() != want {
        return skip(format!(
            "{path} is {} bytes, not the {want} the fixtures were recorded from",
            meta.len()
        ));
    }
    Some(path)
}
