//! Logits for one prompt against `mini-rust-inference`, a predecessor engine
//! that was checked against llama.cpp token by token. Skipped when `models/`
//! is absent.
//!
//! The pinned values came off that engine's f32 path, so they carry no
//! quantization error. Ours do: the Q8_0 kernel quantizes activations, and the
//! whole-vocab max absolute error against those f32 values measured 0.315 on
//! Llama-160M and 0.205 on TinyLlama. Its own Q8_0 path sat the same 1.0e-2
//! relative L2 from its f32 path, which is what makes the bound below read as
//! quantization noise rather than a kernel gap. Nothing in this repo can
//! reproduce the table: that would take the other engine or llama.cpp.

use inferrs::gguf::{Cursor, Header, Mapping, Metadata, TensorTable};
use inferrs::model::Model;
use inferrs::tokenizer::Tokenizer;

const PROMPT: &str = "The capital of France is";
const TOLERANCE: f32 = 0.5;

/// File, expected argmax, and reference logits for a handful of token ids.
type Case = (&'static str, u32, &'static [(usize, f32)]);

const EXPECTED: &[Case] = &[
    (
        "Llama-160M-Chat-v1.Q8_0.gguf",
        3681,
        &[
            (3681, 14.0639),
            (2177, 12.9784),
            (20103, 11.8982),
            (6780, 11.3330),
            (29626, 11.0729),
        ],
    ),
    (
        "tinyllama-1.1b-chat-v1.0.Q8_0.gguf",
        3681,
        &[
            (3681, 13.3507),
            (5982, 12.2130),
            (29901, 10.2914),
            (29973, 10.2450),
            (278, 10.1881),
        ],
    ),
];

#[test]
fn logits_track_the_old_engine() {
    let mut seen = 0;
    for &(name, argmax, want) in EXPECTED {
        let path = format!("models/{name}");
        if !std::path::Path::new(&path).exists() {
            continue;
        }
        let map = Mapping::open(&path).unwrap();
        let mut cur = Cursor::new(&map);
        let header = Header::parse(&mut cur).unwrap();
        let meta = Metadata::parse(&mut cur, header.metadata_count).unwrap();
        let table = TensorTable::parse(&mut cur, header.tensor_count, &meta).unwrap();
        let tokenizer = Tokenizer::from_metadata(&meta).unwrap();
        let mut model = Model::load(&meta, &table, &map, 512).unwrap();

        let ids = tokenizer.encode(PROMPT, true);
        let logits = model.forward(&ids, 0);
        let best = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(best as u32, argmax, "{name}: argmax");

        let worst = want
            .iter()
            .map(|&(id, r)| (logits[id] - r).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < TOLERANCE, "{name}: top logits off by {worst}");
        eprintln!("{name}: worst top-5 logit error {worst:.4}");
        seen += 1;
    }
    eprintln!("checked {seen} of {} models", EXPECTED.len());
}

/// One line per step: the step's token id, then one field per vocabulary
/// entry. Anything reading a dump splits on that.
#[test]
fn dump_logits_writes_one_line_per_step() {
    let (name, argmax, _) = EXPECTED[0];
    let model = format!("models/{name}");
    if !std::path::Path::new(&model).exists() {
        return;
    }
    let out = std::env::temp_dir().join("inferrs-dump-logits.txt");
    let status = std::process::Command::new(env!("CARGO_BIN_EXE_inferrs"))
        .args(["generate", &model, "--prompt", PROMPT, "-n", "2"])
        .arg("--dump-logits")
        .arg(&out)
        .status()
        .unwrap();
    assert!(status.success());

    let dumped = std::fs::read_to_string(&out).unwrap();
    let lines: Vec<&str> = dumped.lines().collect();
    assert_eq!(lines.len(), 2, "one line per decoded token");
    for line in &lines {
        let fields: Vec<&str> = line.split(' ').collect();
        assert_eq!(fields.len(), 32_001, "token id plus one logit per token");
        assert!(fields[1..].iter().all(|f| f.parse::<f32>().is_ok()));
    }
    assert_eq!(lines[0].split(' ').next().unwrap(), argmax.to_string());
}
