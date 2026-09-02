use crate::attention::Heads;
use crate::gguf::{Error, Metadata, Result};

/// Everything the forward pass needs to know that is not a weight.
#[derive(Debug, Clone)]
pub struct Config {
    pub n_layers: usize,
    pub embed: usize,
    pub ffn: usize,
    pub context: usize,
    pub vocab: usize,
    pub heads: Heads,
    pub rms_eps: f32,
    pub rope_base: f32,
}

impl Config {
    pub fn from_metadata(meta: &Metadata) -> Result<Self> {
        match meta.str("general.architecture") {
            Some("llama") => {}
            Some(other) => return Err(Error::NotLlama(other.to_string())),
            None => return Err(Error::MissingKey("general.architecture")),
        }
        let n_heads = req(meta, "llama.attention.head_count")?;
        let embed = req(meta, "llama.embedding_length")?;
        if n_heads == 0 || embed % n_heads != 0 {
            return Err(Error::BadConfig(
                "llama.embedding_length is not a multiple of llama.attention.head_count",
            ));
        }
        let n_kv_heads = opt(meta, "llama.attention.head_count_kv").unwrap_or(n_heads);
        if n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
            return Err(Error::BadConfig(
                "llama.attention.head_count is not a multiple of head_count_kv",
            ));
        }
        // TinyLlama's converter wrote no vocab_size, so fall back to the token
        // list. Both agree with token_embd's ne[1] where both exist, and
        // `Weights::bind` checks that.
        let vocab = opt(meta, "llama.vocab_size")
            .or_else(|| {
                meta.get("tokenizer.ggml.tokens")
                    .and_then(|v| v.as_array())
                    .map(<[_]>::len)
            })
            .ok_or(Error::MissingKey("llama.vocab_size"))?;

        Ok(Self {
            n_layers: req(meta, "llama.block_count")?,
            embed,
            ffn: req(meta, "llama.feed_forward_length")?,
            context: req(meta, "llama.context_length")?,
            vocab,
            heads: Heads {
                n_heads,
                n_kv_heads,
                head_dim: embed / n_heads,
            },
            // Llama-160M ships 1e-6 and the other two 1e-5. The default is what
            // llama.cpp assumes when the key is absent.
            rms_eps: meta
                .f32("llama.attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-5),
            rope_base: meta.f32("llama.rope.freq_base").unwrap_or(10_000.0),
        })
    }
}

fn opt(meta: &Metadata, key: &str) -> Option<usize> {
    meta.u32(key).map(|v| v as usize)
}

fn req(meta: &Metadata, key: &'static str) -> Result<usize> {
    opt(meta, key).ok_or(Error::MissingKey(key))
}
