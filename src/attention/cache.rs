use crate::attention::{attend, Heads};

/// Append-only K and V rows for every layer, preallocated for the whole run.
pub struct KvCache {
    k: Vec<f32>,
    v: Vec<f32>,
    heads: Heads,
    n_layers: usize,
    max_seq: usize,
}

impl KvCache {
    pub fn new(n_layers: usize, max_seq: usize, heads: Heads) -> Self {
        // layers * max_seq * n_kv_heads * head_dim floats, and again for V.
        // TinyLlama at 2048 context is 22 * 2048 * 4 * 64 * 4 B * 2 = 92 MiB.
        // It is allocated once because a Vec that grew mid-generation would
        // copy all of that, on some token nobody can predict.
        let floats = n_layers * max_seq * heads.kv_dim();
        Self {
            k: vec![0.0; floats],
            v: vec![0.0; floats],
            heads,
            n_layers,
            max_seq,
        }
    }

    /// Write the K/V rows for positions `pos..` of `layer`, then borrow back
    /// every row that layer holds, `[pos + n, n_kv_heads * head_dim]`.
    pub fn append(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> (&[f32], &[f32]) {
        let kv_dim = self.heads.kv_dim();
        assert!(layer < self.n_layers, "layer {layer} of {}", self.n_layers);
        assert_eq!(k.len(), v.len(), "k and v cover the same positions");
        let n = k.len() / kv_dim;
        assert!(
            pos + n <= self.max_seq,
            "position {} is past the {}-token cache",
            pos + n - 1,
            self.max_seq
        );
        // A layer's plane is `max_seq * kv_dim` whether or not it is full, so
        // its rows stay contiguous and the prefix needs no copy to be read.
        let base = layer * self.max_seq * kv_dim;
        let end = base + (pos + n) * kv_dim;
        self.k[base + pos * kv_dim..end].copy_from_slice(k);
        self.v[base + pos * kv_dim..end].copy_from_slice(v);
        (&self.k[base..end], &self.v[base..end])
    }

    /// One layer's attention: cache this step's rows, attend over all of them.
    /// `q` and `out` are `[n, n_heads * head_dim]` for the same `n` rows.
    pub fn attend(
        &mut self,
        layer: usize,
        pos: usize,
        out: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
    ) {
        let heads = self.heads;
        let (k_ctx, v_ctx) = self.append(layer, pos, k, v);
        attend(out, q, k_ctx, v_ctx, heads, pos);
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn heads(&self) -> Heads {
        self.heads
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    fn heads(n_heads: usize, n_kv_heads: usize) -> Heads {
        Heads {
            n_heads,
            n_kv_heads,
            head_dim: 8,
        }
    }

    /// The gate for this module. Wrong row or layer arithmetic in the cache
    /// still produces plausible numbers; it shows up as text that degrades a
    /// couple of hundred tokens in, which no smaller test would catch.
    #[test]
    fn cached_decode_matches_recomputing_the_prefix_each_step() {
        let h = heads(32, 4);
        let (dim, kv) = (h.dim(), h.kv_dim());
        let steps = 16;
        let mut cache = KvCache::new(3, steps, h);
        let qkv: Vec<_> = (0..3)
            .map(|layer| {
                let seed = 1 + 10 * layer as u32;
                (
                    noise(steps * dim, seed),
                    noise(steps * kv, seed + 3),
                    noise(steps * kv, seed + 5),
                )
            })
            .collect();
        // Layer inner, position outer: that is the order the forward pass
        // writes in, and the order that catches two layers sharing a plane.
        for t in 0..steps {
            for (layer, (q, k, v)) in qkv.iter().enumerate() {
                let mut cached = vec![f32::NAN; dim];
                cache.attend(
                    layer,
                    t,
                    &mut cached,
                    &q[t * dim..][..dim],
                    &k[t * kv..][..kv],
                    &v[t * kv..][..kv],
                );
                // No cache: attend over positions 0..=t from scratch and keep
                // the row for t, which is what the cache claims to shortcut.
                let mut scratch = vec![0.0f32; (t + 1) * dim];
                attend(
                    &mut scratch,
                    &q[..(t + 1) * dim],
                    &k[..(t + 1) * kv],
                    &v[..(t + 1) * kv],
                    h,
                    0,
                );
                assert_eq!(
                    cached.as_slice(),
                    &scratch[t * dim..],
                    "layer {layer} position {t}"
                );
            }
        }
    }
}
