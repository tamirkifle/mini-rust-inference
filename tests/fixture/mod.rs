//! Two Q8_0 conversions of Llama-160M carry the same 111 tensors under the same
//! filename and agree on no offset or metadata count. Byte length tells them
//! apart, which is all a fixture pinned to one of them needs.

const RECORDED: &[(&str, u64)] = &[
    ("Llama-160M-Chat-v1.Q8_0.gguf", 173_356_480),
    ("SmolLM2-135M-Instruct-Q8_0.gguf", 144_811_360),
    ("tinyllama-1.1b-chat-v1.0.Q8_0.gguf", 1_170_781_568),
];

/// Skipping is the default because CI has no `models/`. `INFERRS_REQUIRE_MODELS=1`
/// turns every skip into a failure, so that a broken symlink or a swapped
/// conversion stops being indistinguishable from a pass.
fn skip(why: String) -> Option<String> {
    assert!(
        std::env::var_os("INFERRS_REQUIRE_MODELS").is_none(),
        "{why}"
    );
    eprintln!("{why}; skipping");
    None
}

pub fn recorded(name: &str) -> Option<String> {
    let want = RECORDED
        .iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("{name} has no recorded length"))
        .1;
    let path = format!("models/{name}");
    let Ok(meta) = std::fs::metadata(&path) else {
        return skip(format!("no {path}"));
    };
    if meta.len() != want {
        return skip(format!(
            "{path} is {} bytes, not the {want} the fixtures were recorded from",
            meta.len()
        ));
    }
    Some(path)
}
