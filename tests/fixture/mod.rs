//! Which file a fixture was recorded from, not just which model.
//!
//! A GGUF filename names a model and a quantization, and that is not enough to
//! pin an offset table. The Q8_0 of Llama-160M in `afrideva/Llama-160M-Chat-v1-GGUF`
//! carries the same 111 tensors at the same shapes as the copy these fixtures
//! came from, with 22 metadata keys instead of 38, a data section that starts
//! 972000 bytes further in, and a tenth of its quantized bytes different. Byte
//! length separates them for the cost of a `stat`.

const RECORDED: &[(&str, u64)] = &[
    ("Llama-160M-Chat-v1.Q8_0.gguf", 173_356_480),
    ("SmolLM2-135M-Instruct-Q8_0.gguf", 144_811_360),
    ("tinyllama-1.1b-chat-v1.0.Q8_0.gguf", 1_170_781_568),
];

/// `models/<name>` when it is the file the fixtures were taken from, `None`
/// with the reason on stderr otherwise. `cargo test` swallows that unless the
/// test fails, so run with `--nocapture` to see which of the two it was.
pub fn recorded(name: &str) -> Option<String> {
    let want = RECORDED
        .iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("{name} has no recorded length"))
        .1;
    let path = format!("models/{name}");
    let Ok(meta) = std::fs::metadata(&path) else {
        eprintln!("no {path}; skipping");
        return None;
    };
    if meta.len() != want {
        eprintln!(
            "{path} is {} bytes, not the {want} the fixtures were recorded from; skipping",
            meta.len()
        );
        return None;
    }
    Some(path)
}
