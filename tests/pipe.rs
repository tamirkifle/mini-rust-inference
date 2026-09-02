//! What every subcommand does when the reader hangs up. Skipped when `models/`
//! is absent.

use std::process::{Command, Stdio};

const MODEL: &str = "models/Llama-160M-Chat-v1.Q8_0.gguf";

/// A pipe whose read end is already gone. `head` closing after three lines is
/// the real case, but its 16 KiB buffer can swallow a whole `--tensors` listing
/// before the writer notices, and a test that only sometimes reaches the code
/// it covers is not a test. Here the first write fails, always.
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

/// `println!` raised `failed printing to stdout: Broken pipe` here and left
/// exit 101 behind, which is what `inferrs <model> --tensors | head` did to the
/// first person who ran it.
#[test]
fn a_reader_that_hangs_up_is_not_a_failure() {
    if !std::path::Path::new(MODEL).exists() {
        eprintln!("no {MODEL}; skipping");
        return;
    }
    let runs: &[&[&str]] = &[
        &[MODEL, "--tensors"],
        &["generate", MODEL, "--prompt", "Hello", "-n", "1"],
        &["bench", MODEL, "--contexts", "8", "-n", "1"],
    ];
    for args in runs {
        let (code, err) = into_closed_pipe(args);
        assert_eq!(code, Some(0), "{args:?}: {err}");
        assert!(!err.contains("panicked"), "{args:?}: {err}");
    }
}
