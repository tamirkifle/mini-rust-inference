use crate::attention::{attend, Heads};
use crate::ops::{narrow, Exec};

/// Append-only K and V for every layer, in half precision, preallocated for
/// the whole run.
pub struct KvCache {
    k: Vec<u16>,
    v: Vec<u16>,
    heads: Heads,
    n_layers: usize,
    max_seq: usize,
}

impl KvCache {
    pub fn new(n_layers: usize, max_seq: usize, heads: Heads) -> Self {
        // layers * max_seq * n_kv_heads * head_dim halves, and again for V:
        // TinyLlama at 2048 context is 22 * 2048 * 4 * 64 * 2 B * 2 = 46 MB,
        // taken once so no token pays for a realloc that copies all of it.
        let floats = n_layers * max_seq * heads.kv_dim();
        Self {
            k: vec![0; floats],
            v: vec![0; floats],
            heads,
            n_layers,
            max_seq,
        }
    }

    /// Write the K/V rows for positions `pos..` of `layer`.
    pub fn append(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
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
        let hd = self.heads.head_dim;
        for head in 0..self.heads.n_kv_heads {
            // One head's rows sit next to each other, `max_seq` of them, so
            // attention reads forward through memory. By row, each step would
            // skip the other heads, 3 KB on Llama-160M, and that is too far
            // apart for the hardware to fetch ahead.
            let base = layer * self.max_seq * kv_dim + head * self.max_seq * hd;
            for t in 0..n {
                let (from, to) = (t * kv_dim + head * hd, base + (pos + t) * hd);
                narrow(&mut self.k[to..][..hd], &k[from..][..hd]);
                narrow(&mut self.v[to..][..hd], &v[from..][..hd]);
            }
        }
    }

    /// K and V of one layer, `[n_kv_heads, max_seq, head_dim]`. Rows that are
    /// not written yet are in there too, and `attend` stops before them.
    fn planes(&self, layer: usize) -> (&[u16], &[u16]) {
        let len = self.max_seq * self.heads.kv_dim();
        (&self.k[layer * len..][..len], &self.v[layer * len..][..len])
    }

    /// One layer's attention: cache this step's rows, attend over all of them.
    /// `q` and `out` are `[n, n_heads * head_dim]` for the same `n` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &mut self,
        ex: &mut Exec,
        layer: usize,
        pos: usize,
        out: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
    ) {
        let heads = self.heads;
        self.append(layer, pos, k, v);
        let (k, v) = self.planes(layer);
        attend(ex, out, q, k, v, heads, pos);
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::by_head;
    use crate::testutil::noise;

    fn heads(n_heads: usize, n_kv_heads: usize) -> Heads {
        Heads {
            n_heads,
            n_kv_heads,
            head_dim: 8,
        }
    }

    /// The gate for this module. Wrong row or layer arithmetic still produces
    /// plausible numbers, and surfaces as text that degrades 200 tokens in.
    #[test]
    fn cached_decode_matches_recomputing_the_prefix_each_step() {
        let h = heads(32, 4);
        let (dim, kv) = (h.dim(), h.kv_dim());
        let steps = 16;
        let mut cache = KvCache::new(3, steps, h);
        let mut ex = Exec::new(3, steps);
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
                    &mut ex,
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
                    &mut ex,
                    &mut scratch,
                    &q[..(t + 1) * dim],
                    &by_head(&k[..(t + 1) * kv], h),
                    &by_head(&v[..(t + 1) * kv], h),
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

    /// Prefill writes many positions at once and decode writes one. The two
    /// paths share `append`, so the only thing that separates them is `pos`.
    #[test]
    fn a_prefill_plus_decode_steps_equal_one_long_prefill() {
        let h = heads(12, 12);
        let (dim, kv) = (h.dim(), h.kv_dim());
        let (prompt, total) = (5, 16);
        let q = noise(total * dim, 71);
        let k = noise(total * kv, 73);
        let v = noise(total * kv, 79);

        let mut one_shot = vec![0.0f32; total * dim];
        let mut ex = Exec::new(3, total);
        let (kh, vh) = (by_head(&k, h), by_head(&v, h));
        attend(&mut ex, &mut one_shot, &q, &kh, &vh, h, 0);

        let mut cache = KvCache::new(1, total, h);
        let mut got = vec![f32::NAN; total * dim];
        cache.attend(
            &mut ex,
            0,
            0,
            &mut got[..prompt * dim],
            &q[..prompt * dim],
            &k[..prompt * kv],
            &v[..prompt * kv],
        );
        for t in prompt..total {
            let (qs, ks) = (&q[t * dim..][..dim], &k[t * kv..][..kv]);
            let mut row = vec![f32::NAN; dim];
            cache.attend(&mut ex, 0, t, &mut row, qs, ks, &v[t * kv..][..kv]);
            got[t * dim..][..dim].copy_from_slice(&row);
        }
        assert_eq!(got, one_shot);
    }

    #[test]
    fn layers_do_not_write_over_each_other() {
        const ONE: u16 = 0x3c00;
        const NINE: u16 = 0x4880;
        let h = heads(4, 2);
        let kv = h.kv_dim();
        let mut cache = KvCache::new(3, 4, h);
        for layer in 0..3 {
            let rows = vec![layer as f32 + 1.0; 2 * kv];
            cache.append(layer, 0, &rows, &rows);
        }
        let tail = vec![9.0; kv];
        cache.append(0, 2, &tail, &tail);
        let (k, v) = cache.planes(0);
        for head in k.chunks_exact(4 * h.head_dim) {
            let (old, new) = head[..3 * h.head_dim].split_at(2 * h.head_dim);
            assert!(old.iter().all(|&x| x == ONE), "layer 0 row clobbered");
            assert!(new.iter().all(|&x| x == NINE));
        }
        assert_eq!(k, v);
    }

    /// Filling the cache to `max_seq` must not move it. A `push`-based cache
    /// passes every other test here and fails this one.
    #[test]
    fn filling_the_cache_never_moves_it() {
        let h = heads(4, 2);
        let kv = h.kv_dim();
        let mut cache = KvCache::new(2, 32, h);
        let row = vec![0.5; kv];
        let first = cache.planes(1).0.as_ptr();
        for t in 0..32 {
            cache.append(1, t, &row, &row);
            assert_eq!(cache.planes(1).0.as_ptr(), first);
        }
    }

    #[test]
    #[should_panic(expected = "past the 8-token cache")]
    fn writing_past_max_seq_panics() {
        let h = heads(4, 2);
        let row = vec![0.0; h.kv_dim()];
        KvCache::new(1, 8, h).append(0, 8, &row, &row);
    }
}
