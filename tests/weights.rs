//! Binding the three files in `models/`. Skipped when they are absent, since
//! `models/` is a gitignored symlink.

mod fixture;

use inferrs::gguf::{dequantize, Cursor, Error, Header, Mapping, Metadata, TensorTable};
use inferrs::model::Weights;
use inferrs::ops::ActRow;

struct Want {
    file: &'static str,
    layers: usize,
    embed: usize,
    ffn: usize,
    heads: (usize, usize),
    context: usize,
    vocab: usize,
    eps: f32,
    rope: f32,
    tied: bool,
}

// Read off `llama-cli -v` on each file. SmolLM2 is the one with no
// output.weight, and Llama-160M the one that ships 1e-6 rather than 1e-5.
#[rustfmt::skip]
const MODELS: &[Want] = &[
    Want { file: "Llama-160M-Chat-v1.Q8_0.gguf", layers: 12, embed: 768, ffn: 3072,
           heads: (12, 12), context: 2048, vocab: 32000, eps: 1e-6, rope: 10_000.0, tied: false },
    Want { file: "SmolLM2-135M-Instruct-Q8_0.gguf", layers: 30, embed: 576, ffn: 1536,
           heads: (9, 3), context: 8192, vocab: 49152, eps: 1e-5, rope: 100_000.0, tied: true },
    Want { file: "tinyllama-1.1b-chat-v1.0.Q8_0.gguf", layers: 22, embed: 2048,
           ffn: 5632, heads: (32, 4), context: 2048, vocab: 32000, eps: 1e-5, rope: 10_000.0,
           tied: false },
];

/// `Weights::bind` looks every tensor up by name and checks its shape, so the
/// count identity is what closes the gate: 9 per layer plus the two globals and
/// the head, with nothing in the file left unclaimed.
#[test]
fn every_tensor_a_llama_needs_is_bound() {
    let mut seen = 0;
    for m in MODELS {
        let Some(map) = open(m.file) else { continue };
        let (meta, table) = container(&map);
        let w = Weights::bind(&meta, &table, &map).unwrap();
        let c = &w.config;
        assert_eq!(
            (c.n_layers, c.embed, c.ffn, c.context, c.vocab),
            (m.layers, m.embed, m.ffn, m.context, m.vocab),
            "{}",
            m.file
        );
        assert_eq!((c.heads.n_heads, c.heads.n_kv_heads), m.heads, "{}", m.file);
        assert_eq!(c.heads.head_dim, m.embed / m.heads.0, "{}", m.file);
        assert_eq!((c.rms_eps, c.rope_base), (m.eps, m.rope), "{}", m.file);
        assert_eq!(w.layers.len(), m.layers, "{}", m.file);
        assert_eq!(
            table.len(),
            9 * m.layers + 2 + usize::from(!m.tied),
            "{}",
            m.file
        );
        assert_eq!(
            std::ptr::eq(w.lm_head(), &w.token_embd),
            m.tied,
            "{}",
            m.file
        );
        seen += 1;
    }
    eprintln!("bound {seen} of {} models", MODELS.len());
}

/// SmolLM2 omits `output.weight`. The tie has to be a borrow of the embedding
/// table and not a second copy of it, which on TinyLlama would be 262 MB.
#[test]
fn a_file_without_an_output_weight_reuses_the_embedding() {
    let Some(map) = open(MODELS[1].file) else {
        return;
    };
    let (meta, table) = container(&map);
    assert!(table.get("output.weight").is_none());
    let w = Weights::bind(&meta, &table, &map).unwrap();
    let head = w.lm_head();
    assert!(std::ptr::eq(head, &w.token_embd));
    assert_eq!((head.k_in, head.n_out), (576, 49152));
}

/// Llama-160M's tensors against a config that claims a wider model. The bind
/// has to stop at the first tensor and say which one, not build a view that
/// reads a neighbour's bytes.
#[test]
fn a_shape_that_disagrees_with_the_config_names_the_tensor() {
    let Some(map) = open(MODELS[0].file) else {
        return;
    };
    let (_, table) = container(&map);
    let meta = synth("llama", 12, 1024, 16);
    match Weights::bind(&meta, &table, &map) {
        Err(Error::Shape { tensor, want, got }) => {
            assert_eq!(tensor, "blk.0.attn_norm.weight");
            assert_eq!((want, got), (vec![1024], vec![768]));
        }
        other => panic!("expected a shape error, got {other:?}", other = other.err()),
    }
}

#[test]
fn a_layer_the_file_does_not_have_names_the_tensor() {
    let Some(map) = open(MODELS[0].file) else {
        return;
    };
    let (_, table) = container(&map);
    match Weights::bind(&synth("llama", 13, 768, 12), &table, &map) {
        Err(Error::MissingTensor(name)) => assert_eq!(name, "blk.12.attn_norm.weight"),
        other => panic!(
            "expected a missing tensor, got {other:?}",
            other = other.err()
        ),
    }
}

/// A qwen2 file uses these same tensor names and would bind without complaint.
#[test]
fn another_architecture_is_refused_before_any_tensor_is_read() {
    let Some(map) = open(MODELS[0].file) else {
        return;
    };
    let (_, table) = container(&map);
    match Weights::bind(&synth("qwen2", 12, 768, 12), &table, &map) {
        Err(Error::NotLlama(arch)) => assert_eq!(arch, "qwen2"),
        other => panic!(
            "expected an architecture error, got {other:?}",
            other = other.err()
        ),
    }
}

/// One Q8_0 row is 34 bytes per 32 elements, so a row stride computed from the
/// element count lands mid-block from row 1 onward.
#[test]
fn an_embedding_row_decodes_where_the_whole_tensor_says_it_is() {
    let Some(map) = open(MODELS[0].file) else {
        return;
    };
    let (meta, table) = container(&map);
    let w = Weights::bind(&meta, &table, &map).unwrap();
    let full = dequantize(table.get("blk.0.attn_q.weight").unwrap(), &map).unwrap();
    let k = w.config.embed;
    let mut row = vec![f32::NAN; k];
    for r in [0, 1, 17, 767] {
        w.layers[0].wq.row_into(r, &mut row);
        assert_eq!(row, full[r * k..(r + 1) * k], "row {r}");
    }
}

/// `e_3 @ Wt` is column 3 of the transpose, which is element 3 of every row.
/// Reading the weight as `[k_in, n_out]` instead returns row 3 and passes on a
/// square matrix only if the matrix is symmetric, which none of these are.
#[test]
fn a_one_hot_activation_picks_out_a_weight_column() {
    let Some(map) = open(MODELS[0].file) else {
        return;
    };
    let (meta, table) = container(&map);
    let w = Weights::bind(&meta, &table, &map).unwrap();
    let full = dequantize(table.get("blk.0.attn_q.weight").unwrap(), &map).unwrap();
    let (k, n) = (w.layers[0].wq.k_in, w.layers[0].wq.n_out);
    let mut a = vec![0.0; k];
    a[3] = 1.0;
    let mut out = vec![f32::NAN; n];
    w.layers[0]
        .wq
        .forward(&a, &mut out, 1, &mut ActRow::default());
    for i in 0..n {
        let want = full[i * k + 3];
        assert!(
            (out[i] - want).abs() < 1e-6,
            "row {i}: {} vs {want}",
            out[i]
        );
    }
}

fn open(file: &str) -> Option<Mapping> {
    fixture::present(file).map(|path| Mapping::open(&path).unwrap())
}

fn container(map: &[u8]) -> (Metadata, TensorTable) {
    let mut cur = Cursor::new(map);
    let header = Header::parse(&mut cur).unwrap();
    let meta = Metadata::parse(&mut cur, header.metadata_count).unwrap();
    let table = TensorTable::parse(&mut cur, header.tensor_count, &meta).unwrap();
    (meta, table)
}

/// A metadata block with only the keys `Config` requires, so a real tensor
/// table can be bound against dimensions the file does not have.
fn synth(arch: &str, layers: u32, embed: u32, heads: u32) -> Metadata {
    let mut buf = Vec::new();
    let mut kv = |key: &str, ty: u32, val: &[u8]| {
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key.as_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(val);
    };
    let mut arch_val = (arch.len() as u64).to_le_bytes().to_vec();
    arch_val.extend_from_slice(arch.as_bytes());
    kv("general.architecture", 8, &arch_val);
    for (key, v) in [
        ("llama.block_count", layers),
        ("llama.embedding_length", embed),
        ("llama.attention.head_count", heads),
        ("llama.feed_forward_length", 3072),
        ("llama.context_length", 2048),
        ("llama.vocab_size", 32000),
    ] {
        kv(key, 4, &v.to_le_bytes());
    }
    Metadata::parse(&mut Cursor::new(&buf), 7).unwrap()
}
