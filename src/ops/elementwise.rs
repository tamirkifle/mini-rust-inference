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
