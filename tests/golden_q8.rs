//! Q8_0 decode against `tools/gguf_q8_golden.py`, which reads the container
//! itself from the ggml spec and shares no code with this crate. A round-trip
//! through a Rust encoder would only prove the encoder and decoder agree.

mod json;

use inferrs::gguf::{
    dequantize, dequantize_into, Cursor, DType, Header, Mapping, Metadata, TensorTable,
};
use json::Golden;

const GOLDENS: &[(&str, &str)] = &[
    ("llama160m-blk0-attn_q", "Llama-160M-Chat-v1.Q8_0.gguf"),
    ("llama160m-blk0-ffn_down", "Llama-160M-Chat-v1.Q8_0.gguf"),
    (
        "tinyllama-blk0-attn_v",
        "tinyllama-1.1b-chat-v1.0.Q8_0.gguf",
    ),
];

/// Both sides compute `qs[i] * d` where `qs[i]` fits in 8 bits and `d` in 11, so
/// the product is exact in f32 and the comparison can be too. A tolerance here
/// would hide a scale read off by one block.
#[test]
fn a_block_decodes_the_way_the_reference_reads_it() {
    for (name, _) in GOLDENS {
        let g = Golden::load(name);
        for row in g.rows() {
            let sec = g.section(&row.to_string());
            let raw = json::bytes(sec, "raw34");
            let mut got = [0.0f32; 32];
            dequantize_into(DType::Q8_0, &raw, &mut got);

            let want = json::nums(sec, "first16");
            for (i, w) in want.iter().enumerate() {
                assert_eq!(f64::from(got[i]), *w, "{name} row {row} elem {i}");
            }
            // The other half of the block: quants past 16 never appear in
            // first16, and a sign error on them would survive the check above.
            let d = json::num(sec, "blk0_d");
            for (i, q) in json::nums(sec, "blk0_q").iter().enumerate() {
                assert_eq!(f64::from(got[i]), q * d, "{name} row {row} quant {i}");
            }
        }
    }
}

#[test]
fn whole_rows_match_the_reference_decode() {
    let mut seen = 0;
    for (name, model) in GOLDENS {
        let Some((g, deq, k_in)) = load(name, model) else {
            continue;
        };
        for row in g.rows() {
            let sec = g.section(&row.to_string());
            let vals = &deq[row * k_in..(row + 1) * k_in];
            for (i, w) in json::nums(sec, "first16").iter().enumerate() {
                assert_eq!(f64::from(vals[i]), *w, "{name} row {row} head {i}");
            }
            let tail = &vals[k_in - 16..];
            for (i, w) in json::nums(sec, "last16").iter().enumerate() {
                assert_eq!(f64::from(tail[i]), *w, "{name} row {row} tail {i}");
            }
            // Sums catch the middle of the row, which the two windows miss.
            // Accumulated in f64 on this side too, so the only spread left is
            // numpy's pairwise summation order.
            let sum: f64 = vals.iter().map(|&v| f64::from(v)).sum();
            let sumsq: f64 = vals.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            close(sum, json::num(sec, "sum"), &format!("{name} row {row} sum"));
            close(
                sumsq,
                json::num(sec, "sumsq"),
                &format!("{name} row {row} sumsq"),
            );
        }
        seen += 1;
    }
    eprintln!("checked {seen} of {} tensors", GOLDENS.len());
}

/// Every row, not just the five the golden samples: the reference multiplies the
/// whole dequantized tensor by `sin(j*0.01)` and reports the result's norm.
#[test]
fn the_full_tensor_matches_the_reference_matmul() {
    for (name, model) in GOLDENS {
        let Some((g, deq, k_in)) = load(name, model) else {
            continue;
        };
        let sec = g.section("matmul");
        // sin in f64 and then rounded to f32, which is what the tool's
        // `np.sin(...).astype(np.float32)` does. Doing the multiply in f32
        // instead moves the result by 2e-6 relative, past the tolerance below.
        let a: Vec<f64> = (0..k_in)
            .map(|j| f64::from(((j as f64 * 0.01).sin()) as f32))
            .collect();
        let ref_: Vec<f64> = deq
            .chunks_exact(k_in)
            .map(|row| row.iter().zip(&a).map(|(&w, x)| f64::from(w) * x).sum())
            .collect();

        for (n, w) in json::nums(sec, "first8").iter().enumerate() {
            close(ref_[n], *w, &format!("{name} matmul out {n}"));
        }
        let l2 = ref_.iter().map(|x| x * x).sum::<f64>().sqrt();
        let absmax = ref_.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        close(l2, json::num(sec, "l2"), &format!("{name} matmul l2"));
        close(
            absmax,
            json::num(sec, "absmax"),
            &format!("{name} matmul absmax"),
        );
    }
}

/// Returns the golden, the dequantized tensor, and its row width. `None` when
/// the model is missing; `models/` is a gitignored symlink.
fn load(name: &str, model: &str) -> Option<(Golden, Vec<f32>, usize)> {
    let path = format!("models/{model}");
    if !std::path::Path::new(&path).exists() {
        return None;
    }
    let g = Golden::load(name);
    let meta = g.section("meta");
    let map = Mapping::open(&path).unwrap();
    let mut cur = Cursor::new(&map);
    let header = Header::parse(&mut cur).unwrap();
    let kv = Metadata::parse(&mut cur, header.metadata_count).unwrap();
    let table = TensorTable::parse(&mut cur, header.tensor_count, &kv).unwrap();

    let info = table.get(&json::text(meta, "tensor")).unwrap();
    // The tool resolves the data section on its own, so this is a second opinion
    // on the alignment rounding rather than a restatement of ours.
    assert_eq!(info.offset as f64, json::num(meta, "abs_offset"), "{name}");
    let k_in = json::num(meta, "k_in") as usize;
    assert_eq!(info.dims[0] as usize, k_in, "{name}");
    Some((g, dequantize(info, &map).unwrap(), k_in))
}

fn close(got: f64, want: f64, what: &str) {
    let tol = 1e-6 * want.abs().max(1.0);
    assert!(
        (got - want).abs() <= tol,
        "{what}: got {got}, want {want}, off by {}",
        got - want
    );
}
