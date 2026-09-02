//! The forward pass over the three files in `models/`. Skipped when they are
//! absent, since `models/` is a gitignored symlink. Whether the logits are
//! *right* is a separate question these do not answer: they check that the
//! pass runs, stays finite, and puts prefill and decode in the same place.

use inferrs::gguf::{Cursor, Header, Mapping, Metadata, TensorTable};
use inferrs::model::Model;

const FILES: &[&str] = &[
    "Llama-160M-Chat-v1.Q8_0.gguf",
    "SmolLM2-135M-Instruct-Q8_0.gguf",
    "tinyllama-1.1b-chat-v1.0.Q8_0.gguf",
];

// "<s> Hello, my name is" under the Llama vocab. Inside SmolLM2's 49152 too,
// where it means something else; these tests only need the ids to be legal.
const PROMPT: [u32; 6] = [1, 15043, 29892, 590, 1024, 338];

fn open(name: &str) -> Option<Mapping> {
    let path = format!("models/{name}");
    std::path::Path::new(&path)
        .exists()
        .then(|| Mapping::open(&path).unwrap())
}

fn model(map: &[u8], max_seq: usize) -> Model<'_> {
    let mut cur = Cursor::new(map);
    let header = Header::parse(&mut cur).unwrap();
    let meta = Metadata::parse(&mut cur, header.metadata_count).unwrap();
    let table = TensorTable::parse(&mut cur, header.tensor_count, &meta).unwrap();
    Model::load(&meta, &table, map, max_seq).unwrap()
}

#[test]
fn every_model_produces_finite_logits() {
    let mut seen = 0;
    for name in FILES {
        let Some(map) = open(name) else { continue };
        let mut m = model(&map, 64);
        let vocab = m.config().vocab;
        let logits = m.forward(&PROMPT, 0);
        assert_eq!(logits.len(), vocab, "{name}");
        assert!(logits.iter().all(|v| v.is_finite()), "{name}: not finite");
        let (lo, hi) = logits
            .iter()
            .fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
        // A pass that lost the residual or double-normed still returns
        // finite numbers, so the range is a smoke signal and not a gate.
        assert!(hi - lo > 1.0, "{name}: logits span only {}", hi - lo);
        eprintln!("{name}: {} logits in {lo:.3}..{hi:.3}", logits.len());
        seen += 1;
    }
    eprintln!("checked {seen} of {} models", FILES.len());
}

/// One prompt in a single call against the same prompt fed one token at a
/// time. Everything that separates the two paths is the position argument:
/// rope angles and which cache rows a query is allowed to see.
#[test]
fn prefill_and_step_by_step_decode_agree() {
    let mut seen = 0;
    for name in FILES {
        let Some(map) = open(name) else { continue };
        let mut m = model(&map, 64);
        let once = m.forward(&PROMPT, 0).to_vec();

        let mut m = model(&map, 64);
        let mut stepped = Vec::new();
        for (t, id) in PROMPT.iter().enumerate() {
            stepped = m.forward(&[*id], t).to_vec();
        }
        let worst = once
            .iter()
            .zip(&stepped)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // Today this is exactly 0 on all three: both paths quantize the same
        // activation rows and reduce in the same order. The bound is there so
        // a later kernel that reorders arithmetic fails loudly, not silently.
        assert!(worst < 1e-3, "{name}: logits differ by {worst}");
        eprintln!("{name}: prefill vs decode worst {worst:e}");
        seen += 1;
    }
    eprintln!("checked {seen} of {} models", FILES.len());
}
