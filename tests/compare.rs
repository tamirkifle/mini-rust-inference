//! What `inferrs compare` does when `--ref` is wrong. The comparison itself
//! needs llama.cpp and a model file, so it lives in the README, not here.

use std::process::Command;

fn stderr_of(args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_inferrs"))
        .args(args)
        .output()
        .unwrap();
    (out.status.success(), String::from_utf8(out.stderr).unwrap())
}

/// The reference is probed before the model is mapped, so a wrong `--ref`
/// reports in milliseconds rather than after a gigabyte of page faults.
#[test]
fn a_reference_that_is_not_there_is_one_line() {
    let (ok, err) = stderr_of(&["compare", "models/anything.gguf", "--ref", "/no/such/bin"]);
    assert!(!ok);
    assert_eq!(err.lines().count(), 1, "{err}");
    assert!(err.contains("--ref /no/such/bin"), "{err}");
}

#[test]
fn a_missing_ref_flag_names_the_flag_rather_than_printing_usage() {
    let (ok, err) = stderr_of(&["compare", "models/anything.gguf"]);
    assert!(!ok);
    assert_eq!(err.lines().count(), 1, "{err}");
    assert!(err.contains("--ref"), "{err}");
}
