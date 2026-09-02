//! `inferrs <model> --tensors` against the numbers llama.cpp reports for the
//! three files in `models/`. Skipped when they are absent; models/ is a
//! gitignored symlink.

use std::process::Command;

const EXPECTED: &[(&str, &str, &str, &str, &str)] = &[
    (
        "Llama-160M-Chat-v1.Q8_0.gguf",
        "111",
        "162.42M",
        "172.62 MB",
        "12",
    ),
    (
        "SmolLM2-135M-Instruct-Q8_0.gguf",
        "272",
        "134.52M",
        "143.03 MB",
        "30",
    ),
    (
        "tinyllama-1.1b-chat-v1.0.Q8_0.gguf",
        "201",
        "1.10B",
        "1.17 GB",
        "22",
    ),
];

fn run(name: &str) -> Option<String> {
    let path = format!("models/{name}");
    if !std::path::Path::new(&path).exists() {
        return None;
    }
    let out = Command::new(env!("CARGO_BIN_EXE_inferrs"))
        .args([&path, "--tensors"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{name}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(String::from_utf8(out.stdout).unwrap())
}

fn field<'a>(out: &'a str, key: &str) -> &'a str {
    let line = out
        .lines()
        .find(|l| l.trim_start().starts_with(key))
        .expect(key);
    line.split_once(": ").unwrap().1
}

#[test]
fn summary_matches_llama_cpp() {
    let mut seen = 0;
    for &(name, tensors, params, size, layers) in EXPECTED {
        let Some(out) = run(name) else { continue };
        assert_eq!(field(&out, "Tensors:"), tensors, "{name}");
        assert_eq!(field(&out, "Parameters:"), params, "{name}");
        assert_eq!(field(&out, "Size:"), size, "{name}");
        assert_eq!(field(&out, "Layers:"), layers, "{name}");
        seen += 1;
    }
    eprintln!("checked {seen} of {} models", EXPECTED.len());
}

#[test]
fn table_lists_every_tensor_once_in_order() {
    for &(name, tensors, ..) in EXPECTED {
        let Some(out) = run(name) else { continue };
        // Everything after the dashed rule is one tensor per line.
        let rule = out.find("\n---").expect("rule");
        let rows: Vec<&str> = out[rule + 1..].lines().skip(1).collect();
        let names: Vec<&str> = rows
            .iter()
            .map(|r| r.split_whitespace().next().unwrap())
            .collect();
        assert_eq!(names.len().to_string(), tensors, "{name}");
        assert!(
            names.windows(2).all(|w| w[0] < w[1]),
            "{name} is not sorted or has a duplicate"
        );
    }
}
