//! The language model's shape, from `config.json`. Anything the engine does
//! not implement is an error.

use serde_json::Value;

use crate::Result;

/// Columns of one scale and offset of the INT4 weights.
pub const GROUP: usize = 256;

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub hidden: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub context: usize,
    /// Positions a sliding layer sees, the query's own included.
    pub window: usize,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub qk_scale: f32,
    pub output_multiplier: f32,
    pub logit_cap: f32,
    /// Per layer: the rotary base of a sliding layer, `None` for a global one,
    /// which has no positions.
    pub layers: Vec<Option<f64>>,
}

pub(crate) fn field<'a>(v: &'a Value, key: &str) -> Result<&'a Value> {
    v.get(key).ok_or_else(|| format!("config.json: no {key}"))
}

pub(crate) fn count(v: &Value, key: &str) -> Result<usize> {
    let n = field(v, key)?.as_u64().filter(|n| (1..=i32::MAX as u64).contains(n));
    n.map(|n| n as usize).ok_or_else(|| format!("config.json: {key} is not a positive integer"))
}

pub(crate) fn real(v: &Value, key: &str) -> Result<f32> {
    let x = field(v, key)?.as_f64().map(|x| x as f32).filter(|x| x.is_finite() && *x > 0.0);
    x.ok_or_else(|| format!("config.json: {key} is not a positive number"))
}

pub(crate) fn expect(v: &Value, key: &str, want: impl Into<Value>) -> Result<()> {
    let (got, want) = (field(v, key)?, want.into());
    if *got == want { Ok(()) } else { Err(format!("config.json: {key} is {got}, not {want}")) }
}

impl Config {
    pub fn parse(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(text).map_err(|e| format!("config.json: {e}"))?;
        expect(&root, "model_type", "muse_glimmer")?;
        let quant = field(&root, "quantization_config")?;
        expect(quant, "quant_method", "fractional_q4")?;
        expect(quant, "format", "packed")?;
        expect(quant, "bits", 4)?;
        expect(quant, "group_size", GROUP)?;
        let t = field(&root, "text_config")?;
        expect(t, "hidden_activation", "silu")?;
        expect(t, "attention_bias", false)?;
        expect(t, "tie_word_embeddings", false)?;
        let (kinds, bases) = (field(t, "layer_types")?, field(t, "layer_rope_theta")?);
        let (Some(kinds), Some(bases)) = (kinds.as_array(), bases.as_array()) else {
            return Err("config.json: layer_types and layer_rope_theta must be lists".into());
        };
        let layers = count(t, "num_hidden_layers")?;
        if kinds.len() != layers || bases.len() != layers {
            return Err("config.json: a layer has no type or no rotary base".into());
        }
        let layer = |(kind, base): (&Value, &Value)| match (kind.as_str(), base.as_f64()) {
            (Some("sliding_attention"), Some(base)) if base > 0.0 => Ok(Some(base)),
            (Some("full_attention"), Some(0.0)) => Ok(None),
            _ => Err(format!("config.json: unsupported layer {kind} with rotary base {base}")),
        };
        let c = Self {
            hidden: count(t, "hidden_size")?,
            ffn: count(t, "intermediate_size")?,
            heads: count(t, "num_attention_heads")?,
            kv_heads: count(t, "num_key_value_heads")?,
            head_dim: count(t, "head_dim")?,
            vocab: count(t, "vocab_size")?,
            context: count(t, "max_position_embeddings")?,
            window: count(t, "sliding_window")?,
            rms_eps: real(t, "rms_norm_eps")?,
            post_norm_eps: real(t, "post_norm_eps")?,
            qk_scale: real(t, "qk_scale_factor")?,
            output_multiplier: real(t, "output_multiplier")?,
            logit_cap: real(t, "final_logit_softcapping")?,
            layers: kinds.iter().zip(bases).map(layer).collect::<Result<_>>()?,
        };
        // What the kernels are written for.
        let wide = |n: usize| n.is_multiple_of(2 * GROUP);
        if c.head_dim != 128
            || c.heads != 16 * c.kv_heads
            || !wide(c.hidden)
            || c.hidden > 8192
            || !wide(c.ffn)
        {
            return Err("config.json: the kernels do not support this shape".into());
        }
        Ok(c)
    }

    /// Width of a token's queries, and of its keys or values.
    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) fn sample() -> Value {
        json!({
            "model_type": "muse_glimmer",
            "quantization_config": {
                "quant_method": "fractional_q4", "format": "packed", "bits": 4, "group_size": 256
            },
            "text_config": {
                "hidden_activation": "silu", "attention_bias": false, "tie_word_embeddings": false,
                "num_hidden_layers": 2, "hidden_size": 6656, "intermediate_size": 19968,
                "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
                "vocab_size": 202048, "max_position_embeddings": 1048576, "sliding_window": 2048,
                "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
                "output_multiplier": 0.196, "final_logit_softcapping": 20.0,
                "layer_types": ["sliding_attention", "full_attention"],
                "layer_rope_theta": [500000.0, 0]
            }
        })
    }

    #[test]
    fn reads_the_shape() {
        let c = Config::parse(&sample().to_string()).unwrap();
        assert_eq!(c.layers, [Some(500_000.0), None]);
        assert_eq!((c.q_dim(), c.kv_dim(), c.window), (4096, 256, 2048));
    }

    #[test]
    fn refuses_what_it_does_not_implement() {
        let refused = [
            ("hidden_size", json!(6657)),
            ("num_key_value_heads", json!(4)),
            ("attention_bias", json!(true)),
            ("rms_norm_eps", json!(0)),
            ("layer_types", json!(["sliding_attention"])),
            ("layer_rope_theta", json!([0, 0])),
        ];
        for (key, value) in refused {
            let mut v = sample();
            v["text_config"][key] = value;
            assert!(Config::parse(&v.to_string()).is_err(), "{key}");
        }
        let mut v = sample();
        v["quantization_config"]["bits"] = json!(8);
        assert!(Config::parse(&v.to_string()).is_err());
    }
}
