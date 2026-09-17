//! What each subcommand does when the reader hangs up. Needs `models/`.

mod fixture;

use std::process::{Command, Stdio};

const MODEL: &str = "Llama-160M-Chat-v1.Q8_0.gguf";

/// A pipe whose read end is already gone. Real `head` may take the whole
/// listing into its 16 KiB buffer before the writer notices; this fails on the
/// first write, always.
fn hung_up() -> Stdio {
    let mut reader = Command::new("true").stdin(Stdio::piped()).spawn().unwrap();
    let write_end = reader.stdin.take().unwrap();
    reader.wait().unwrap();
    Stdio::from(write_end)
}

fn into_closed_pipe(args: &[&str]) -> (Option<i32>, String) {
    let child = Command::new(env!("CARGO_BIN_EXE_inferrs"))
        .args(args)
        .stdout(hung_up())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let out = child.wait_with_output().unwrap();
    (out.status.code(), String::from_utf8(out.stderr).unwrap())
}

#[test]
fn a_reader_that_hangs_up_is_not_a_failure() {
    let Some(model) = fixture::present(MODEL) else {
        return;
    };
    let model = model.as_str();
    let runs: &[&[&str]] = &[
        &[model, "--tensors"],
        &["generate", model, "--prompt", "Hello", "-n", "1"],
        &["bench", model, "--contexts", "8", "-n", "1"],
    ];
    for args in runs {
        let (code, err) = into_closed_pipe(args);
        assert_eq!(code, Some(0), "{args:?}: {err}");
        assert!(!err.contains("panicked"), "{args:?}: {err}");
    }
}
