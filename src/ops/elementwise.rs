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
