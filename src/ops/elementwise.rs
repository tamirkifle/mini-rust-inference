//! Per-row kernels: normalisation, the attention softmax, and the FFN
//! non-linearity. All of them work in place on contiguous rows.

/// `weight * x / sqrt(mean(x^2) + eps)`, over one row.
///
/// `eps` is the model's `llama.attention.layer_norm_rms_epsilon`, not a
/// constant. It is 1e-5 in the three files here and 1e-6 in Llama-3.
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    assert_eq!(x.len(), weight.len());
    assert_eq!(x.len(), out.len());
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = (mean_sq + eps).sqrt().recip();
    for ((o, &xi), &wi) in out.iter_mut().zip(x).zip(weight) {
        *o = wi * xi * scale;
    }
}

/// Softmax in place over one row of attention scores.
///
/// Subtracting the row max is not a refinement. Scores reach the hundreds once
/// the context is long, `exp(800)` is `inf` in f32, and `inf / inf` is NaN.
pub fn softmax(row: &mut [f32]) {
    if row.is_empty() {
        return;
    }
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in row.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = sum.recip();
    for v in row.iter_mut() {
        *v *= inv;
    }
}

/// `x * sigmoid(x)`, spelled as a divide so both tails behave: at large
/// negative x the denominator overflows to inf and the result saturates at
/// -0.0, where the `exp(x) / (1 + exp(x))` spelling gives NaN at large
/// positive x instead.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `silu(gate) * up`, elementwise, written back over `gate`.
pub fn swiglu(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    for (g, &u) in gate.iter_mut().zip(up) {
        *g = silu(*g) * u;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Every expected array below was computed in f64 by a short Python script
    // from the formula, not by running this crate.
    const X: [f32; 6] = [0.5, -1.25, 3.0, 0.75, -0.5, 2.25];
    const W: [f32; 6] = [1.0, 0.5, 2.0, -1.5, 0.25, 1.75];

    fn close(got: &[f32], want: &[f32]) {
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= 1e-6, "element {i}: got {g}, want {w}");
        }
    }

    #[test]
    fn rmsnorm_matches_the_formula_and_moves_with_eps() {
        let mut out = [0.0; 6];
        rmsnorm(&mut out, &X, &W, 1e-5);
        close(
            &out,
            &[
                0.299_812_14,
                -0.374_765_17,
                3.597_745_6,
                -0.674_577_3,
                -0.074_953_03,
                2.361_020_6,
            ],
        );
        rmsnorm(&mut out, &X, &W, 1e-1);
        close(
            &out,
            &[
                0.294_563_9,
                -0.368_204_88,
                3.534_766_9,
                -0.662_768_8,
                -0.073_640_98,
                2.319_690_8,
            ],
        );
    }

    #[test]
    fn softmax_matches_the_formula() {
        let mut row = [1.0, 2.0, 3.0, 4.0];
        softmax(&mut row);
        close(
            &row,
            &[0.032_058_603, 0.087_144_32, 0.236_882_82, 0.643_914_26],
        );
        assert!((row.iter().sum::<f32>() - 1.0).abs() <= 1e-6);
    }

    #[test]
    fn softmax_of_a_logit_of_800_would_be_nan_without_the_max_subtraction() {
        let logits = [800.0f32, 799.0, 802.0, 795.0];
        let naive: f32 = logits.iter().map(|v| v.exp()).sum();
        assert!(
            naive.is_infinite(),
            "exp(800) must overflow for this to test anything"
        );
        assert!((logits[0].exp() / naive).is_nan());

        let mut row = logits;
        softmax(&mut row);
        close(
            &row,
            &[0.114_107_4, 0.041_977_767, 0.843_145_98, 0.000_768_849_6],
        );
    }

    #[test]
    fn silu_matches_the_formula() {
        let xs = [-4.0f32, -1.0, -0.5, 0.0, 0.5, 1.0, 4.0];
        let got: Vec<f32> = xs.iter().map(|&v| silu(v)).collect();
        close(
            &got,
            &[
                -0.071_944_84,
                -0.268_941_42,
                -0.188_770_33,
                0.0,
                0.311_229_67,
                0.731_058_58,
                3.928_055_2,
            ],
        );
    }

    #[test]
    fn silu_saturates_at_both_tails_instead_of_overflowing() {
        assert_eq!(silu(100.0), 100.0);
        assert_eq!(silu(-100.0), 0.0);
        assert!(silu(f32::MAX).is_finite() && silu(-f32::MAX) == 0.0);
    }

    #[test]
    fn swiglu_matches_the_formula() {
        let mut gate = [1.5f32, -2.0, 0.25, 3.0];
        swiglu(&mut gate, &[2.0, 0.5, -1.0, 0.125]);
        close(
            &gate,
            &[2.452_723_4, -0.119_202_92, -0.140_544_13, 0.357_215_3],
        );
    }
}
