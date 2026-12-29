pub mod exl3;
pub mod gguf;
pub mod ple;
pub mod repack;
pub mod safetensors;
pub mod strata;

use crate::formats::exl3::load_exl3_metadata;
use crate::formats::gguf::GgufFile;
use crate::formats::repack::{UmaWeightMatrix, stream_file_region_into_uma};
use crate::formats::safetensors::discover_safetensors;
use crate::ir::{CompiledPlan, ModelConfig};
use crate::mem::uma::UmaSlab;
use crate::recipe::RecipeBook;
use crate::traits::{QuantFormat, UnifiedBuffer};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormatKind {
    Gguf,
    SafeTensors,
    Exl3,
    Nvfp4,
}

pub struct LoadedModel {
    pub plan: CompiledPlan,
    pub format_kind: ModelFormatKind,
    pub slab: Arc<UmaSlab>,
    pub matrices: HashMap<String, Arc<UmaWeightMatrix>>,
    pub fused_qkv_layers: Vec<usize>,
    pub fused_gate_up_layers: Vec<usize>,
    pub file_bytes_total: u64,
}

impl LoadedModel {
    pub fn ram_to_file_ratio(&self) -> f64 {
        if self.file_bytes_total == 0 {
            1.0
        } else {
            self.slab.len() as f64 / self.file_bytes_total as f64
        }
    }
}

pub fn load_model(path: &Path, book: &RecipeBook, fp8_uz: bool) -> Result<LoadedModel, String> {
    if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("gguf") {
        let gguf = GgufFile::open(path)?;
        let cfg = gguf.infer_model_config();
        let plan = CompiledPlan::compile(cfg, book);
        let mut total_bytes = 0usize;
        let mut entries: Vec<_> = gguf.tensors.values().cloned().collect();
        entries.sort_by_key(|a| a.data_offset);
        for t in &entries {
            total_bytes = total_bytes
                .checked_next_multiple_of(256)
                .and_then(|at| at.checked_add(t.byte_len))
                .ok_or("model tensor sizes overflow")?;
        }
        let slab = Arc::new(UmaSlab::alloc_anon(total_bytes.max(4096))?);
        let mut matrices = HashMap::with_capacity(entries.len());
        let mut cur = 0usize;
        for t in entries {
            cur = cur.div_ceil(256) * 256;
            stream_file_region_into_uma(path, t.data_offset, t.byte_len, &slab, cur)?;
            let cols = *t.dims.first().unwrap_or(&1);
            let rows = if t.dims.len() >= 2 {
                t.dims[1..].iter().product()
            } else {
                1
            };
            let m = Arc::new(UmaWeightMatrix {
                name: t.name.clone(),
                rows,
                cols,
                format: t.ggml_type.to_quant_format(),
                ggml_type: Some(t.ggml_type),
                dtype: None,
                slab: slab.clone(),
                offset: cur,
                byte_len: t.byte_len,
            });
            matrices.insert(t.name, m);
            cur += t.byte_len;
        }
        let file_bytes_total = std::fs::metadata(path).map(|m| m.len()).unwrap_or(total_bytes as u64);
        return Ok(LoadedModel {
            plan,
            format_kind: ModelFormatKind::Gguf,
            slab,
            matrices,
            fused_qkv_layers: Vec::new(),
            fused_gate_up_layers: Vec::new(),
            file_bytes_total,
        });
    }

    let cfg_path = path.join("config.json");
    let cfg = if cfg_path.exists() {
        let raw = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
        ModelConfig::from_hf_json(&raw)?
    } else {
        ModelConfig::default()
    };

    let qcfg_path = path.join("quantization_config.json");
    let is_exl3 = qcfg_path.exists() && load_exl3_metadata(path).map(|p| !p.groups.is_empty()).unwrap_or(false);
    let mut cfg = cfg;
    if is_exl3 {
        cfg.quant_format = QuantFormat::EXL3;
    }
    let plan = CompiledPlan::compile(cfg, book);

    let st_entries = discover_safetensors(path, fp8_uz)?;
    let mut ordered: Vec<_> = st_entries.into_values().collect();
    ordered.sort_by(|a, b| a.name.cmp(&b.name));

    let mut total_bytes = 0usize;
    let mut file_bytes_total = 0u64;
    for t in &ordered {
        total_bytes = total_bytes
                .checked_next_multiple_of(256)
                .and_then(|at| at.checked_add(t.byte_len))
                .ok_or("model tensor sizes overflow")?;
        file_bytes_total += t.byte_len as u64;
    }

    let slab = Arc::new(UmaSlab::alloc_anon(total_bytes.max(4096))?);
    let mut matrices = HashMap::with_capacity(ordered.len());
    let mut cur = 0usize;
    for t in ordered {
        cur = cur.div_ceil(256) * 256;
        stream_file_region_into_uma(&t.shard_path, t.file_offset, t.byte_len, &slab, cur)?;
        let rows = *t.shape.first().unwrap_or(&1);
        let cols = if t.shape.len() >= 2 {
            t.shape[1..].iter().product()
        } else {
            1
        };
        let fmt = if is_exl3 && t.name.ends_with(".trellis") {
            QuantFormat::EXL3
        } else {
            match t.dtype {
                crate::traits::DType::F32 => QuantFormat::F32,
                crate::traits::DType::F16 => QuantFormat::F16,
                crate::traits::DType::BF16 => QuantFormat::BF16,
                crate::traits::DType::FP8E4M3FN => QuantFormat::FP8E4M3FN,
                crate::traits::DType::FP8E4M3FNUZ => QuantFormat::FP8E4M3FNUZ,
                _ => QuantFormat::BF16,
            }
        };
        matrices.insert(
            t.name.clone(),
            Arc::new(UmaWeightMatrix {
                name: t.name,
                rows,
                cols,
                format: fmt,
                ggml_type: None,
                dtype: Some(t.dtype),
                slab: slab.clone(),
                offset: cur,
                byte_len: t.byte_len,
            }),
        );
        cur += t.byte_len;
    }

    Ok(LoadedModel {
        plan,
        format_kind: if is_exl3 { ModelFormatKind::Exl3 } else { ModelFormatKind::SafeTensors },
        slab,
        matrices,
        fused_qkv_layers: Vec::new(),
        fused_gate_up_layers: Vec::new(),
        file_bytes_total,
    })
}
