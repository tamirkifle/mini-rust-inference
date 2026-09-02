//! The forward pass over the three files in `models/`, skipped when they are
//! absent. Whether the logits are *right* is task 18's question, not these.

use inferrs::gguf::{Cursor, Header, Mapping, Metadata, TensorTable};
use inferrs::model::Model;

const FILES: &[&str] = &[
    "Llama-160M-Chat-v1.Q8_0.gguf",
    "SmolLM2-135M-Instruct-Q8_0.gguf",
    "tinyllama-1.1b-chat-v1.0.Q8_0.gguf",
];

// "<s> Hello, my name is" under the Llama vocab, and legal under SmolLM2's.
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
        assert!(hi - lo > 1.0, "{name}: logits span only {}", hi - lo);
        eprintln!("{name}: {} logits in {lo:.3}..{hi:.3}", logits.len());
        seen += 1;
    }
    eprintln!("checked {seen} of {} models", FILES.len());
}

/// The only thing separating the two paths is `pos`: rope angles, and which
/// cache rows a query may see.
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
        // Exactly 0 on all three today: same activation quantization, same
        // reduction order. The bound is for a kernel that reorders one.
        assert!(worst < 1e-3, "{name}: logits differ by {worst}");
        eprintln!("{name}: prefill vs decode worst {worst:e}");
        seen += 1;
    }
    eprintln!("checked {seen} of {} models", FILES.len());
}
