use super::Config;
use crate::gguf::{
    dequantize, dequantize_into, tensor_bytes, DType, Error, Metadata, Result, TensorInfo,
    TensorTable, Q8_BYTES, Q8_ELEMS,
};
use crate::ops::{matmul, Exec, Weight};

/// One projection, held the way the file holds it: `ne[0]` is the input width,
/// so `[2048, 5632]` on disk is 5632 outputs of 2048 inputs each and every
/// multiply against it is an NT.
pub struct Linear<'a> {
    pub k_in: usize,
    pub n_out: usize,
    data: Data<'a>,
}

enum Data<'a> {
    /// Blocks borrowed from the mapping. `--weights f32` dequantizes them at
    /// load instead, and that is the whole difference between TinyLlama peaking
    /// at 1069 MiB here and at 5331 MiB there, both on a 512-token cache.
    Q8(&'a [u8]),
    F32(Vec<f32>),
}

impl<'a> Linear<'a> {
    fn bind(table: &TensorTable, map: &'a [u8], name: &str, ne: [usize; 2]) -> Result<Self> {
        let info = shaped(table, name, &[ne[0] as u64, ne[1] as u64])?;
        let data = match info.dtype {
            DType::Q8_0 => Data::Q8(tensor_bytes(info, map)?),
            DType::F32 | DType::F16 => Data::F32(dequantize(info, map)?),
        };
        Ok(Self {
            k_in: ne[0],
            n_out: ne[1],
            data,
        })
    }

    /// `out[m, n_out] = a[m, k_in] @ Wᵀ`.
    pub fn forward(&self, ex: &mut Exec, a: &[f32], out: &mut [f32], m: usize) {
        Self::forward_each(ex, a, m, [(self, out)]);
    }

    /// Several projections of the same rows in one fork-join.
    pub fn forward_each<const N: usize>(
        ex: &mut Exec,
        a: &[f32],
        m: usize,
        outs: [(&Self, &mut [f32]); N],
    ) {
        let k = outs[0].0.k_in;
        matmul(
            ex,
            a,
            m,
            k,
            outs.map(|(w, out)| {
                assert_eq!(
                    (w.k_in, out.len()),
                    (k, m * w.n_out),
                    "not the same product"
                );
                (w.weight(), out)
            }),
        );
    }

    fn weight(&self) -> Weight<'_> {
        match &self.data {
            Data::Q8(w) => Weight::Q8(w),
            Data::F32(w) => Weight::F32(w),
        }
    }

    /// Four bytes per weight instead of one, so TinyLlama goes from a 1.1 GB
    /// mapping to 4.4 GB of heap. It buys a run whose weights lost no bits,
    /// which is the only baseline the Q8_0 kernel can be measured against.
    pub fn dequantize(&mut self) {
        if let Data::Q8(blocks) = self.data {
            let mut out = vec![0.0; self.k_in * self.n_out];
            dequantize_into(DType::Q8_0, blocks, &mut out);
            self.data = Data::F32(out);
        }
    }

    /// Output row `r` into `dst`, which for `token_embd` is the embedding of
    /// token `r`. One row of Q8_0 is `k_in / 32` whole blocks, so it decodes
    /// without touching its neighbours.
    pub fn row_into(&self, r: usize, dst: &mut [f32]) {
        match &self.data {
            Data::Q8(w) => {
                let span = self.k_in / Q8_ELEMS * Q8_BYTES;
                dequantize_into(DType::Q8_0, &w[r * span..(r + 1) * span], dst);
            }
            Data::F32(w) => dst.copy_from_slice(&w[r * self.k_in..(r + 1) * self.k_in]),
        }
    }
}

pub struct Layer<'a> {
    pub attn_norm: Vec<f32>,
    pub wq: Linear<'a>,
    pub wk: Linear<'a>,
    pub wv: Linear<'a>,
    pub wo: Linear<'a>,
    pub ffn_norm: Vec<f32>,
    pub gate: Linear<'a>,
    pub up: Linear<'a>,
    pub down: Linear<'a>,
}

pub struct Weights<'a> {
    pub config: Config,
    pub token_embd: Linear<'a>,
    pub layers: Vec<Layer<'a>>,
    pub out_norm: Vec<f32>,
    lm_head: Option<Linear<'a>>,
}

impl<'a> Weights<'a> {
    pub fn bind(meta: &Metadata, table: &TensorTable, map: &'a [u8]) -> Result<Self> {
        let config = Config::from_metadata(meta)?;
        let (embed, ffn, vocab) = (config.embed, config.ffn, config.vocab);
        let (q_dim, kv_dim) = (config.heads.dim(), config.heads.kv_dim());

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let of = |part: &str| format!("blk.{i}.{part}.weight");
            let lin = |part: &str, ne| Linear::bind(table, map, &of(part), ne);
            layers.push(Layer {
                attn_norm: norm(table, map, &of("attn_norm"), embed)?,
                wq: lin("attn_q", [embed, q_dim])?,
                wk: lin("attn_k", [embed, kv_dim])?,
                wv: lin("attn_v", [embed, kv_dim])?,
                wo: lin("attn_output", [q_dim, embed])?,
                ffn_norm: norm(table, map, &of("ffn_norm"), embed)?,
                gate: lin("ffn_gate", [embed, ffn])?,
                up: lin("ffn_up", [embed, ffn])?,
                down: lin("ffn_down", [ffn, embed])?,
            });
        }

        // A converter drops output.weight when the unembedding is the embedding
        // table read the other way. Both are [vocab, embed] on disk, so the tie
        // costs nothing here; missing it would cost 262 MB on TinyLlama.
        let lm_head = match table.get("output.weight") {
            Some(_) => Some(Linear::bind(table, map, "output.weight", [embed, vocab])?),
            None => None,
        };
        Ok(Self {
            token_embd: Linear::bind(table, map, "token_embd.weight", [embed, vocab])?,
            out_norm: norm(table, map, "output_norm.weight", embed)?,
            config,
            layers,
            lm_head,
        })
    }

    /// `--weights f32`, applied after binding: the mapping is already open and
    /// the blocks cost nothing to hold, so there is no reason to branch inside
    /// `bind`. Norm weights are f32 in every file and skipped.
    pub fn dequantize(&mut self) {
        self.token_embd.dequantize();
        for l in &mut self.layers {
            for w in [
                &mut l.wq,
                &mut l.wk,
                &mut l.wv,
                &mut l.wo,
                &mut l.gate,
                &mut l.up,
                &mut l.down,
            ] {
                w.dequantize();
            }
        }
        if let Some(head) = &mut self.lm_head {
            head.dequantize();
        }
    }

    pub fn lm_head(&self) -> &Linear<'a> {
        self.lm_head.as_ref().unwrap_or(&self.token_embd)
    }
}

fn shaped<'t>(table: &'t TensorTable, name: &str, want: &[u64]) -> Result<&'t TensorInfo> {
    let info = table
        .get(name)
        .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
    if info.dims != want {
        return Err(Error::Shape {
            tensor: name.to_string(),
            want: want.to_vec(),
            got: info.dims.clone(),
        });
    }
    Ok(info)
}

fn norm(table: &TensorTable, map: &[u8], name: &str, len: usize) -> Result<Vec<f32>> {
    dequantize(shaped(table, name, &[len as u64])?, map)
}

#[cfg(test)]
impl<'a> Linear<'a> {
    /// A weight from a Vec in the file's own `[n_out, k_in]` order, for tests
    /// that build a model without a GGUF behind it.
    pub(crate) fn from_f32(k_in: usize, n_out: usize, w: Vec<f32>) -> Self {
        assert_eq!(w.len(), k_in * n_out);
        Self {
            k_in,
            n_out,
            data: Data::F32(w),
        }
    }
}

#[cfg(test)]
impl<'a> Weights<'a> {
    pub(crate) fn tied(
        config: Config,
        token_embd: Linear<'a>,
        layers: Vec<Layer<'a>>,
        out_norm: Vec<f32>,
    ) -> Self {
        Self {
            config,
            token_embd,
            layers,
            out_norm,
            lm_head: None,
        }
    }
}
