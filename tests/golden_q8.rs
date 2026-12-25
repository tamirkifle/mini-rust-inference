//! Q8_0 decode against `tools/gguf_q8_golden.py`, which reads the container
//! from the ggml spec and shares no code with this crate. A round-trip through
//! a Rust encoder would only prove the encoder and decoder agree.

mod fixture;
mod json;

use inferrs::gguf::{
    dequantize, dequantize_into, tensor_bytes, Cursor, DType, Header, Mapping, Metadata,
    TensorTable,
};
use inferrs::ops::{matmul, Exec, Weight};
use json::Golden;

const GOLDENS: &[(&str, &str)] = &[
    ("llama160m-blk0-attn_q", "Llama-160M-Chat-v1.Q8_0.gguf"),
    ("llama160m-blk0-ffn_down", "Llama-160M-Chat-v1.Q8_0.gguf"),
    (
        "tinyllama-blk0-attn_v",
        "tinyllama-1.1b-chat-v1.0.Q8_0.gguf",
    ),
];

/// `qs[i]` fits in 8 bits and `d` in 11, so `qs[i] * d` is exact in f32 and the
/// comparison can be exact too.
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
        let Some((g, deq, _, k_in)) = load(name, model) else {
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
            // The two windows miss the middle of the row; the sums cover it.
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

/// Every row, not just the five the golden samples.
#[test]
fn the_full_tensor_matches_the_reference_matmul() {
    for (name, model) in GOLDENS {
        let Some((g, deq, _, k_in)) = load(name, model) else {
            continue;
        };
        let sec = g.section("matmul");
        // sin in f64 then rounded to f32, matching the tool's
        // `np.sin(...).astype(np.float32)`. Doing the whole thing in f32 moves
        // the result 2e-6 relative, past the tolerance below.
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

/// The task's own gate: multiply the mapped Q8_0 bytes directly and compare
/// against dequantizing the same bytes and multiplying in f64. The two disagree
/// by design, since the direct path quantizes the activation to 8 bits. What
/// is asserted is the size of that disagreement, not equality.
#[test]
fn the_direct_kernel_tracks_the_dequantized_product() {
    for (name, model) in GOLDENS {
        let Some((g, deq, raw, k_in)) = load(name, model) else {
            continue;
        };
        let n_out = deq.len() / k_in;
        let a: Vec<f32> = (0..k_in).map(|j| (j as f64 * 0.01).sin() as f32).collect();
        let mut got = vec![f32::NAN; n_out];
        assert_eq!(got.len(), n_out);
        matmul(
            &mut Exec::new(4, 0),
            &a,
            1,
            k_in,
            [(Weight::Q8(&raw), &mut got)],
        );

        // Same reference the golden JSON checks in the test above, so a wrong
        // one would have to be wrong in both this file and the Python tool.
        let want: Vec<f64> = deq
            .chunks_exact(k_in)
            .map(|row| {
                row.iter()
                    .zip(&a)
                    .map(|(&w, &x)| f64::from(w) * f64::from(x))
                    .sum()
            })
            .collect();
        for (n, w) in json::nums(g.section("matmul"), "first8").iter().enumerate() {
            close(want[n], *w, &format!("{name} reference out {n}"));
        }

        let mag = want.iter().map(|v| v * v).sum::<f64>().sqrt();
        let err = got
            .iter()
            .zip(&want)
            .map(|(&x, &y)| (f64::from(x) - y).powi(2))
            .sum::<f64>()
            .sqrt();
        eprintln!(
            "{name}: relative L2 {:.3e} over {n_out} channels",
            err / mag
        );
        assert!(err / mag < 5e-3, "{name}: relative L2 {}", err / mag);
    }
}

/// `None` when the model file is absent or is a different conversion of the
/// same model; `models/` is a gitignored symlink.
fn load(name: &str, model: &str) -> Option<(Golden, Vec<f32>, Vec<u8>, usize)> {
    let path = fixture::recorded(model)?;
    let g = Golden::load(name);
    let meta = g.section("meta");
    let map = Mapping::open(&path).unwrap();
    let mut cur = Cursor::new(&map);
    let header = Header::parse(&mut cur).unwrap();
    let kv = Metadata::parse(&mut cur, header.metadata_count).unwrap();
    let table = TensorTable::parse(&mut cur, header.tensor_count, &kv).unwrap();

    let info = table.get(&json::text(meta, "tensor")).unwrap();
    // The tool resolves the data section itself, so this checks the crate's
    // alignment rounding against a second opinion.
    assert_eq!(info.offset as f64, json::num(meta, "abs_offset"), "{name}");
    let k_in = json::num(meta, "k_in") as usize;
    assert_eq!(info.dims[0] as usize, k_in, "{name}");
    let raw = tensor_bytes(info, &map).unwrap().to_vec();
    Some((g, dequantize(info, &map).unwrap(), raw, k_in))
}

fn close(got: f64, want: f64, what: &str) {
    let tol = 1e-6 * want.abs().max(1.0);
    assert!(
        (got - want).abs() <= tol,
        "{what}: got {got}, want {want}, off by {}",
        got - want
    );
}
