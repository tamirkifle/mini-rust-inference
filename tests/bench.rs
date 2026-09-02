//! `inferrs bench` through the binary. Skipped when `models/` is absent.

use std::process::Command;

const MODEL: &str = "Llama-160M-Chat-v1.Q8_0.gguf";

fn model() -> Option<String> {
    let p = format!("models/{MODEL}");
    std::path::Path::new(&p).exists().then_some(p)
}

fn run(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_inferrs"))
        .args(args)
        .output()
        .unwrap();
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success(), "exit {:?}: {err}", out.status.code());
    String::from_utf8(out.stdout).unwrap()
}

/// One row of the table. `spread` doubles the column count, so the decode pair
/// is found by halving the row rather than at a fixed index.
struct Row {
    prompt: usize,
    prefill: f64,
    context: usize,
    decode: f64,
}

/// The rows between the header and the blank line before `peak rss`.
fn table(report: &str) -> Vec<&str> {
    report
        .lines()
        .skip_while(|l| !l.trim_start().starts_with("prompt"))
        .skip(1)
        .take_while(|l| !l.trim().is_empty())
        .collect()
}

fn rows(report: &str) -> Vec<Row> {
    table(report)
        .iter()
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            let half = f.len() / 2;
            Row {
                prompt: f[0].parse().unwrap(),
                prefill: f[1].parse().unwrap(),
                context: f[half].parse().unwrap(),
                decode: f[half + 1].parse().unwrap(),
            }
        })
        .collect()
}

/// Every throughput figure has to arrive with the context it was taken at, and
/// the prompt has to actually reach the length that was asked for: a sweep that
/// silently measured 32 tokens three times would still print three rows.
#[test]
fn the_report_has_a_machine_a_sweep_and_an_rss() {
    let Some(model) = model() else { return };
    // A debug build decodes single digits per second, so the shape is checked
    // at 8 and 32 tokens. `--repeat 3` at 768 is the curated run, not this.
    let report = run(&["bench", &model, "--contexts", "8,32", "-n", "3"]);

    for want in ["machine", "  cores", "  memory", "  os", "peak rss"] {
        assert!(report.contains(want), "no {want:?} in:\n{report}");
    }
    assert!(report.contains(MODEL), "the model is not named:\n{report}");
    assert!(
        !report.contains("spread"),
        "one pass has no spread:\n{report}"
    );

    let rows = rows(&report);
    assert_eq!(rows.len(), 2, "{report}");
    for (row, target) in rows.iter().zip([8, 32]) {
        assert!(
            (target..target + 4).contains(&row.prompt),
            "asked for {target} tokens, prefilled {}:\n{report}",
            row.prompt
        );
        assert_eq!(row.context, row.prompt + 2, "{report}");
        assert!(row.prefill > 0.0 && row.decode > 0.0, "{report}");
    }

    let rss: f64 = report
        .rsplit("peak rss")
        .next()
        .and_then(|s| s.split_whitespace().next())
        .unwrap()
        .parse()
        .unwrap();
    assert!(rss > 50.0, "peak rss reads {rss} MB:\n{report}");
}

#[test]
fn repeat_adds_a_spread_column_per_rate() {
    let Some(model) = model() else { return };
    let report = run(&[
        "bench",
        &model,
        "--contexts",
        "8",
        "-n",
        "2",
        "--repeat",
        "2",
    ]);
    // Twice in the header, once in the caption that says what it means.
    assert_eq!(report.matches("spread").count(), 3, "{report}");
    let cells = table(&report)[0].split_whitespace().count();
    assert_eq!(cells, 6, "{report}");
    let rows = rows(&report);
    assert!(rows[0].prefill > 0.0 && rows[0].decode > 0.0, "{report}");
}

/// The first command a visitor runs is the worst place for a backtrace.
#[test]
fn a_bad_model_path_is_one_line_and_no_panic() {
    let out = Command::new(env!("CARGO_BIN_EXE_inferrs"))
        .args(["bench", "models/not-a-model.gguf"])
        .env("RUST_BACKTRACE", "1")
        .output()
        .unwrap();
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(!out.status.success());
    assert!(out.stdout.is_empty(), "printed a report anyway");
    assert_eq!(err.lines().count(), 1, "{err}");
    assert!(
        err.starts_with("inferrs: models/not-a-model.gguf: "),
        "{err}"
    );
    assert!(!err.contains("panicked"), "{err}");
}
