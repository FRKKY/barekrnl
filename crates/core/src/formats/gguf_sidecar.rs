//! GGUF -> safetensors sidecar for the small Qwen4 (`qwen4exp`) tensors.
//!
//! The Qwen4 loader (`barekrnl_amd::qwen4_model`) reads norms, routers, hyper-connection mixers,
//! embeddings and the engram projections from safetensors by their Hugging Face names. A GGUF body
//! stores the same tensors under llama.cpp names, some fused and some quantised (Q8_0). This module
//! rewrites them once into a sidecar safetensors file so the loader runs unchanged; the large
//! linears (attention, experts, lm_head) stay in the GGUF and are referenced natively through the
//! `gguf_big.json` index (Hugging Face prefix -> file, offset, shape, GGML type). The three large
//! delta-net linears are the exception: llama.cpp orders their value heads differently, so their
//! Q8_0 rows / column blocks are byte-permuted once into `gguf_perm.bin`.
//!
//! Known precision ceiling: Q8_0 tensors are dequantised and stored as F16/BF16, so a value
//! `scale * int8` is rounded to the target mantissa. `verify` reports the size of every deviation.

use crate::formats::exl3::{Exl3Codebook, exl3_matvec_cpu, load_exl3_group_fast, read_safetensor_bytes};
use crate::formats::gguf::{GgmlType, GgufFile, dequantize_row_to_f32};
use crate::formats::safetensors::load_safetensors_shard;
use crate::traits::DType;
use half::{bf16, f16};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::Path;

pub const SIDECAR_NAME: &str = "gguf_small.safetensors";
pub const BIG_INDEX: &str = "gguf_big.json";
pub const PERM_NAME: &str = "gguf_perm.bin";

/// One large linear kept in its GGML encoding. `shape` is `[out, in]`, or `[experts, out, in]`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct BigEntry {
    pub file: String,
    pub offset: u64,
    pub byte_len: usize,
    pub shape: Vec<usize>,
    pub ggml: u32,
}
const LM: &str = "model.language_model";

#[derive(Clone, Copy)]
enum Out {
    F16,
    Bf16,
}

struct Builder {
    header: serde_json::Map<String, serde_json::Value>,
    data: Vec<u8>,
}

impl Builder {
    fn push(&mut self, name: String, shape: &[usize], vals: &[f32], out: Out) -> Result<(), String> {
        let n: usize = shape.iter().product();
        if n != vals.len() {
            return Err(format!("{name}: shape {shape:?} != {} values", vals.len()));
        }
        let start = self.data.len();
        self.data.reserve(n * 2);
        for &v in vals {
            let bits = match out {
                Out::F16 => f16::from_f32(v).to_bits(),
                Out::Bf16 => bf16::from_f32(v).to_bits(),
            };
            self.data.extend_from_slice(&bits.to_le_bytes());
        }
        let dtype = match out {
            Out::F16 => "F16",
            Out::Bf16 => "BF16",
        };
        let prev = self.header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, self.data.len()]}),
        );
        if prev.is_some() {
            return Err(format!("duplicate sidecar tensor {name}"));
        }
        Ok(())
    }
}

/// Read one GGUF tensor fully dequantised to f32. `dims` are GGUF order (`dims[0]` = innermost = in).
fn read_f32(f: &File, g: &GgufFile, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
    let info = g.tensors.get(name).ok_or_else(|| format!("GGUF missing tensor {name}"))?;
    let n: usize = info.dims.iter().product();
    let mut raw = vec![0u8; info.byte_len];
    f.read_exact_at(&mut raw, info.data_offset)
        .map_err(|e| format!("read {name}: {e}"))?;
    let mut out = vec![0f32; n];
    dequantize_row_to_f32(info.ggml_type, &raw, &mut out).map_err(|e| format!("{name}: {e}"))?;
    Ok((out, info.dims.clone()))
}

/// A 2-D GGUF tensor as (values, out_rows, in_cols); a 1-D tensor is one row.
fn read_mat(f: &File, g: &GgufFile, name: &str) -> Result<(Vec<f32>, usize, usize), String> {
    let (v, dims) = read_f32(f, g, name)?;
    match dims.as_slice() {
        [cols] => Ok((v, 1, *cols)),
        [cols, rows] => Ok((v, *rows, *cols)),
        other => Err(format!("{name}: expected 1-D or 2-D, got {other:?}")),
    }
}

/// llama.cpp stores RMS-norm gains as `1 + w`; the Hugging Face checkpoint stores `w`.
fn read_norm(f: &File, g: &GgufFile, name: &str) -> Result<(Vec<f32>, usize), String> {
    let (mut v, _, n) = read_mat(f, g, name)?;
    v.iter_mut().for_each(|x| *x -= 1.0);
    Ok((v, n))
}

/// llama.cpp groups the delta-net value heads `[even heads | odd heads]` (its key heads are tiled);
/// Hugging Face interleaves them (keys are repeat-interleaved). Returns `rows` in Hugging Face order.
// ponytail: assumes value heads = 2 x key heads, the only ratio Qwen4 ships; generalise if a config differs.
fn heads_to_hf<T: Copy + Default>(v: &[T], heads: usize) -> Vec<T> {
    let chunk = v.len() / heads;
    let mut out = vec![T::default(); v.len()];
    for j in 0..heads {
        let dst = if j < heads / 2 { 2 * j } else { 2 * (j - heads / 2) + 1 };
        out[dst * chunk..(dst + 1) * chunk].copy_from_slice(&v[j * chunk..(j + 1) * chunk]);
    }
    out
}

/// Raw bytes of a 2-D Q8_0 tensor as (bytes, out_rows, in_cols, bytes_per_row).
fn q8_raw(f: &File, g: &GgufFile, name: &str) -> Result<(Vec<u8>, usize, usize, usize), String> {
    let t = g.tensors.get(name).ok_or_else(|| format!("GGUF missing tensor {name}"))?;
    let [cols, rows] = t.dims[..] else { return Err(format!("{name}: expected 2-D, got {:?}", t.dims)) };
    let rb = cols / 32 * 34;
    if t.ggml_type != GgmlType::Q8_0 || !cols.is_multiple_of(32) || t.byte_len != rows * rb {
        return Err(format!("{name}: head permutation needs Q8_0 with 32-aligned rows, got {:?} {:?} {} B", t.ggml_type, t.dims, t.byte_len));
    }
    let mut raw = vec![0u8; t.byte_len];
    f.read_exact_at(&mut raw, t.data_offset).map_err(|e| format!("read {name}: {e}"))?;
    Ok((raw, rows, cols, rb))
}

/// Index every large linear under its Hugging Face prefix and write the head-permuted delta-net copies.
fn write_big(g: &GgufFile, f: &File, gguf_name: &str, out_dir: &Path, mut idx: BTreeMap<String, BigEntry>) -> Result<usize, String> {
    let layers = md_usize(g, "qwen4exp.block_count")?;
    let mut perm: Vec<u8> = Vec::new();
    let direct = |idx: &mut BTreeMap<String, BigEntry>, hf: String, gn: String| -> Result<(), String> {
        let t = g.tensors.get(&gn).ok_or_else(|| format!("GGUF missing tensor {gn}"))?;
        let shape = t.dims.iter().rev().copied().collect();
        idx.insert(hf, BigEntry { file: gguf_name.into(), offset: t.data_offset, byte_len: t.byte_len, shape, ggml: t.ggml_type as u32 });
        Ok(())
    };
    let mut permuted = |idx: &mut BTreeMap<String, BigEntry>, hf: String, bytes: &[u8], shape: [usize; 2]| {
        idx.insert(hf, BigEntry { file: PERM_NAME.into(), offset: perm.len() as u64, byte_len: bytes.len(), shape: shape.to_vec(), ggml: GgmlType::Q8_0 as u32 });
        perm.extend_from_slice(bytes);
    };
    for l in 0..layers {
        let gp = format!("blk.{l}");
        let sp = layer_prefix(g, layers, l)?;
        if let Some(a) = g.tensors.get(&format!("{gp}.ssm_a")) {
            let heads = a.dims[0];
            // Fused rows = [q | k | v | z]; value and z rows are per value head, q/k rows are not permuted.
            let (raw, rows, cols, rb) = q8_raw(f, g, &format!("{gp}.attn_qkv_gate.weight"))?;
            let (out_raw, out_rows, vd, out_rb) = q8_raw(f, g, &format!("{gp}.ssm_out.weight"))?;
            if rows <= 2 * vd || !heads.is_multiple_of(2) || !vd.is_multiple_of(heads * 32) {
                return Err(format!("{gp}: unexpected delta-net dims rows={rows} value_dim={vd} heads={heads}"));
            }
            let qk = rows - 2 * vd;
            let mut qkv = raw[..qk * rb].to_vec();
            qkv.extend(heads_to_hf(&raw[qk * rb..(qk + vd) * rb], heads));
            permuted(&mut idx, format!("{sp}.linear_attn.in_proj_qkv"), &qkv, [qk + vd, cols]);
            permuted(&mut idx, format!("{sp}.linear_attn.in_proj_z"), &heads_to_hf(&raw[(qk + vd) * rb..], heads), [vd, cols]);
            let out: Vec<u8> = out_raw.chunks_exact(out_rb).flat_map(|row| heads_to_hf(row, heads)).collect();
            permuted(&mut idx, format!("{sp}.linear_attn.out_proj"), &out, [out_rows, vd]);
        } else {
            for (gn, sn) in [("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj")] {
                direct(&mut idx, format!("{sp}.self_attn.{sn}"), format!("{gp}.{gn}.weight"))?;
            }
        }
        for proj in ["gate", "up", "down"] {
            direct(&mut idx, format!("{sp}.mlp.shared_expert.{proj}_proj"), format!("{gp}.ffn_{proj}_shexp.weight"))?;
            direct(&mut idx, format!("{sp}.mlp.experts.{proj}_proj"), format!("{gp}.ffn_{proj}_exps.weight"))?;
        }
    }
    direct(&mut idx, "lm_head".into(), "output.weight".into())?;
    let eh = format!("blk.{}.nextn.eh_proj.weight", layers - 1);
    if g.tensors.contains_key(&eh) {
        // eh_proj = [fc_embedding | fc_hidden] along the input axis; a Q8_0 row splits on a block boundary.
        let (raw, rows, cols, rb) = q8_raw(f, g, &eh)?;
        if !cols.is_multiple_of(64) {
            return Err(format!("{eh}: {cols} input columns do not split into two Q8_0 halves"));
        }
        for (name, half) in [("mtp.fc_embedding", 0), ("mtp.fc_hidden", 1)] {
            let bytes: Vec<u8> = raw.chunks_exact(rb).flat_map(|r| &r[half * rb / 2..(half + 1) * rb / 2]).copied().collect();
            permuted(&mut idx, name.into(), &bytes, [rows, cols / 2]);
        }
    }

    let tmp = out_dir.join(format!("{PERM_NAME}.tmp"));
    let mut w = File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
    w.write_all(&perm).and_then(|_| w.sync_all()).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, out_dir.join(PERM_NAME)).map_err(|e| format!("rename {PERM_NAME}: {e}"))?;
    std::fs::write(out_dir.join(BIG_INDEX), serde_json::to_vec(&idx).map_err(|e| e.to_string())?)
        .map_err(|e| format!("write {BIG_INDEX}: {e}"))?;
    Ok(idx.len())
}

/// Blocks after the trunk are the MTP head (`qwen4exp.nextn_predict_layers`, at most one); the
/// runner loads that block from `mtp.layers.0` rather than as a 41st trunk layer.
fn layer_prefix(g: &GgufFile, layers: usize, l: usize) -> Result<String, String> {
    let nextn = g.metadata.get("qwen4exp.nextn_predict_layers").and_then(|v| v.as_usize()).unwrap_or(0);
    if nextn > 1 {
        return Err(format!("{nextn} MTP blocks; the runner supports one"));
    }
    Ok(if l + nextn >= layers { "mtp.layers.0".into() } else { format!("{LM}.layers.{l}") })
}

fn md_usize(g: &GgufFile, key: &str) -> Result<usize, String> {
    g.metadata.get(key).and_then(|v| v.as_usize()).ok_or_else(|| format!("GGUF missing metadata {key}"))
}

/// Hyper-connection mixer: `<gp>_norm`, `<gp>_down[_inject]`, `<gp>_up` -> `<sp>.{hc_norm,input_mix_weight_down,block_inject_weight,input_mix_weight_up}`.
fn push_hc(b: &mut Builder, f: &File, g: &GgufFile, gp: &str, sp: &str, low_rank: usize, fused_inject: bool) -> Result<(), String> {
    let (norm, d) = read_norm(f, g, &format!("{gp}_norm.weight"))?;
    b.push(format!("{sp}.hc_norm.weight"), &[d], &norm, Out::F16)?;
    let down_name = if fused_inject { format!("{gp}_down_inject.weight") } else { format!("{gp}_down.weight") };
    let (dn, rows, cols) = read_mat(f, g, &down_name)?;
    if rows < low_rank || (!fused_inject && rows != low_rank) {
        return Err(format!("{down_name}: {rows} rows, low_rank {low_rank}"));
    }
    b.push(format!("{sp}.input_mix_weight_down.weight"), &[low_rank, cols], &dn[..low_rank * cols], Out::F16)?;
    if fused_inject {
        b.push(format!("{sp}.block_inject_weight.weight"), &[rows - low_rank, cols], &dn[low_rank * cols..], Out::F16)?;
    }
    let (up, urows, ucols) = read_mat(f, g, &format!("{gp}_up.weight"))?;
    b.push(format!("{sp}.input_mix_weight_up.weight"), &[urows, ucols], &up, Out::F16)
}

/// Write `<out_dir>/gguf_small.safetensors` + `model.safetensors.index.json` from the GGUF body.
/// Returns (small tensors written to the safetensors sidecar, large linears indexed).
pub fn write_sidecar(gguf_path: &Path, out_dir: &Path) -> Result<(usize, usize), String> {
    let g = GgufFile::open(gguf_path)?;
    let f = File::open(gguf_path).map_err(|e| format!("open {}: {e}", gguf_path.display()))?;
    let layers = md_usize(&g, "qwen4exp.block_count")?;
    let low_rank = md_usize(&g, "qwen4exp.hyper_connection.low_rank")?;
    let mut b = Builder { header: serde_json::Map::new(), data: Vec::new() };

    let (embd, vocab, d) = read_mat(&f, &g, "token_embd.weight")?;
    b.push(format!("{LM}.embed_tokens.weight"), &[vocab, d], &embd, Out::Bf16)?;
    drop(embd);
    push_hc(&mut b, &f, &g, "output_hc", &format!("{LM}.hyper_connection_mixer"), low_rank, false)?;

    for l in 0..layers {
        let gp = format!("blk.{l}");
        let sp = layer_prefix(&g, layers, l)?;
        push_hc(&mut b, &f, &g, &format!("{gp}.hc_attn"), &format!("{sp}.attn_hyper_connection"), low_rank, true)?;
        push_hc(&mut b, &f, &g, &format!("{gp}.hc_ffn"), &format!("{sp}.mlp_hyper_connection"), low_rank, true)?;

        let (router, experts, rd) = read_mat(&f, &g, &format!("{gp}.ffn_gate_inp.weight"))?;
        b.push(format!("{sp}.mlp.gate.weight"), &[experts, rd], &router, Out::F16)?;
        let (shg, _, sd) = read_mat(&f, &g, &format!("{gp}.ffn_gate_inp_shexp.weight"))?;
        b.push(format!("{sp}.mlp.shared_expert_gate.weight"), &[1, sd], &shg, Out::F16)?;

        if g.tensors.contains_key(&format!("{gp}.ssm_a")) {
            // Gated delta net. `ssm_beta_alpha` rows = [beta (in_proj_b) | alpha (in_proj_a)].
            let (ba, rows, cols) = read_mat(&f, &g, &format!("{gp}.ssm_beta_alpha.weight"))?;
            let h = rows / 2;
            b.push(format!("{sp}.linear_attn.in_proj_b.weight"), &[h, cols], &heads_to_hf(&ba[..h * cols], h), Out::F16)?;
            b.push(format!("{sp}.linear_attn.in_proj_a.weight"), &[h, cols], &heads_to_hf(&ba[h * cols..], h), Out::F16)?;
            let (a, _, an) = read_mat(&f, &g, &format!("{gp}.ssm_a"))?;
            // llama.cpp stores a = -exp(A_log); the runner wants A_log.
            let a_log: Vec<f32> = a.iter().map(|&v| if v < 0.0 { (-v).max(1e-30).ln() } else { v }).collect();
            b.push(format!("{sp}.linear_attn.A_log"), &[an], &heads_to_hf(&a_log, an), Out::Bf16)?;
            let (dt, _, dn) = read_mat(&f, &g, &format!("{gp}.ssm_dt.bias"))?;
            b.push(format!("{sp}.linear_attn.dt_bias"), &[dn], &heads_to_hf(&dt, dn), Out::Bf16)?;
            let (mut cv, ch, k) = read_mat(&f, &g, &format!("{gp}.ssm_conv1d.weight"))?;
            // Channels are [q | k | v]; q + k = v, and only the value half is head-permuted.
            let v0 = ch / 2 * k;
            let v_hf = heads_to_hf(&cv[v0..], h);
            cv[v0..].copy_from_slice(&v_hf);
            b.push(format!("{sp}.linear_attn.conv1d.weight"), &[ch, 1, k], &cv, Out::Bf16)?;
            let (nm, _, nn) = read_mat(&f, &g, &format!("{gp}.ssm_norm.weight"))?;
            b.push(format!("{sp}.linear_attn.norm.weight"), &[nn], &nm, Out::Bf16)?;
        } else {
            for (gn, sn) in [
                ("attn_q_norm", "self_attn.q_norm"),
                ("attn_k_norm", "self_attn.k_norm"),
                ("indexer.q_norm", "self_attn.indexer.q_layernorm"),
                ("indexer.k_norm", "self_attn.indexer.k_layernorm"),
            ] {
                let (v, n) = read_norm(&f, &g, &format!("{gp}.{gn}.weight"))?;
                b.push(format!("{sp}.{sn}.weight"), &[n], &v, Out::Bf16)?;
            }
            // Indexer q (4 heads) and k projections fused as the runner's single index_qk matrix.
            let (mut q, qr, qc) = read_mat(&f, &g, &format!("{gp}.indexer.q_proj.weight"))?;
            let (k, kr, kc) = read_mat(&f, &g, &format!("{gp}.indexer.k_proj.weight"))?;
            if qc != kc {
                return Err(format!("{gp}: indexer q/k input dims differ ({qc} vs {kc})"));
            }
            q.extend_from_slice(&k);
            b.push(format!("{sp}.self_attn.indexer.index_qk_proj.weight"), &[qr + kr, qc], &q, Out::Bf16)?;
        }

        if g.tensors.contains_key(&format!("{gp}.ple_key.weight")) {
            let (cv, ch, k) = read_mat(&f, &g, &format!("{gp}.ple_conv1d.weight"))?;
            b.push(format!("{sp}.ple.conv1d.weight"), &[ch, 1, k], &cv, Out::F16)?;
            for (gn, sn) in [("ple_key", "ple.key_proj"), ("ple_value", "ple.value_proj")] {
                let (v, r, c) = read_mat(&f, &g, &format!("{gp}.{gn}.weight"))?;
                b.push(format!("{sp}.{sn}.weight"), &[r, c], &v, Out::F16)?;
            }
            for (gn, sn) in [("ple_norm_conv", "ple.norm_conv"), ("ple_norm_key", "ple.norm_key"), ("ple_norm_query", "ple.norm_query")] {
                let (v, n) = read_norm(&f, &g, &format!("{gp}.{gn}.weight"))?;
                b.push(format!("{sp}.{sn}.weight"), &[n], &v, Out::Bf16)?;
            }
        }
    }

    let nx = format!("blk.{}.nextn", layers - 1);
    if g.tensors.contains_key(&format!("{nx}.eh_proj.weight")) {
        let (e, en) = read_norm(&f, &g, &format!("{nx}.enorm.weight"))?;
        b.push("mtp.pre_fc_norm_embedding.weight".into(), &[en], &e, Out::Bf16)?;
        let (h, hn) = read_norm(&f, &g, &format!("{nx}.hnorm.weight"))?;
        b.push("mtp.pre_fc_norm_hidden.weight".into(), &[hn], &h, Out::F16)?;
        push_hc(&mut b, &f, &g, &format!("{nx}.hc_head"), "mtp.hyper_connection_mixer", low_rank, false)?;
    }

    let mut hdr = serde_json::to_vec(&b.header).map_err(|e| e.to_string())?;
    while !hdr.len().is_multiple_of(8) {
        hdr.push(b' ');
    }
    let path = out_dir.join(SIDECAR_NAME);
    let tmp = out_dir.join(format!("{SIDECAR_NAME}.tmp"));
    let mut w = File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
    w.write_all(&(hdr.len() as u64).to_le_bytes())
        .and_then(|_| w.write_all(&hdr))
        .and_then(|_| w.write_all(&b.data))
        .and_then(|_| w.sync_all())
        .map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &path).map_err(|e| format!("rename {}: {e}", path.display()))?;

    let weight_map: BTreeMap<&str, &str> = b.header.keys().map(|k| (k.as_str(), SIDECAR_NAME)).collect();
    let idx = serde_json::json!({"metadata": {"format": "gguf-sidecar"}, "weight_map": weight_map});
    std::fs::write(out_dir.join("model.safetensors.index.json"), serde_json::to_vec(&idx).map_err(|e| e.to_string())?)
        .map_err(|e| format!("write index: {e}"))?;

    // The indexer projection is already float in the sidecar: reference it there as BF16.
    let mut big = BTreeMap::new();
    for (k, v) in &b.header {
        if let Some(prefix) = k.strip_suffix(".self_attn.indexer.index_qk_proj.weight") {
            let e: (Vec<usize>, [usize; 2]) = serde_json::from_value(serde_json::json!([v["shape"], v["data_offsets"]])).map_err(|e| e.to_string())?;
            big.insert(
                format!("{prefix}.self_attn.indexer.index_qk_proj"),
                BigEntry { file: SIDECAR_NAME.into(), offset: (8 + hdr.len() + e.1[0]) as u64, byte_len: e.1[1] - e.1[0], shape: e.0, ggml: GgmlType::BF16 as u32 },
            );
        }
    }
    let gguf_name = gguf_path.file_name().and_then(|n| n.to_str()).ok_or("GGUF path has no file name")?;
    if out_dir.join(gguf_name).canonicalize().ok() != gguf_path.canonicalize().ok() {
        return Err(format!("{} must be reachable as {}/{gguf_name} (the index stores it by name)", gguf_path.display(), out_dir.display()));
    }
    let n_big = write_big(&g, &f, gguf_name, out_dir, big)?;
    Ok((b.header.len(), n_big))
}

/// Checks every indexed large linear against the EXL3 quantisation of the same checkpoint in `ref_dir`:
/// `W x` from the GGML bytes versus the bit-exact EXL3 CPU oracle, for one fixed `x`. Both are lossy
/// quantisations of one float matrix, so a correct mapping gives a cosine near 1 and a wrong row order,
/// head order or tensor pairing gives a cosine near 0. Experts: first and last expert only.
pub fn verify_big(dir: &Path, ref_dir: &Path) -> Result<Vec<String>, String> {
    let idx: BTreeMap<String, BigEntry> =
        serde_json::from_slice(&std::fs::read(dir.join(BIG_INDEX)).map_err(|e| format!("read {BIG_INDEX}: {e}"))?).map_err(|e| e.to_string())?;
    // class -> (count, min cosine, worst prefix, missing in reference)
    let mut stats: BTreeMap<String, (usize, f64, String, usize)> = BTreeMap::new();
    for (prefix, e) in &idx {
        let ty = GgmlType::from_u32(e.ggml)?;
        let (experts, out_dim, in_dim) = match e.shape[..] {
            [o, i] => (1, o, i),
            [n, o, i] => (n, o, i),
            _ => return Err(format!("{prefix}: bad shape {:?}", e.shape)),
        };
        let class: String =
            prefix.split('.').map(|p| if p.chars().all(|c| c.is_ascii_digit()) { "N" } else { p }).collect::<Vec<_>>().join(".");
        let st = stats.entry(format!("{class} {ty:?}")).or_insert((0, 1.0, String::new(), 0));
        let stride = e.byte_len / experts;
        let f = File::open(dir.join(&e.file)).map_err(|x| format!("open {}: {x}", e.file))?;
        for ex in if experts == 1 { vec![0] } else { vec![0, experts - 1] } {
            let ref_prefix = match prefix.rsplit_once('.') {
                Some((a, proj)) if experts > 1 => format!("{a}.{ex}.{proj}"),
                _ => prefix.clone(),
            };
            let Ok(grp) = load_exl3_group_fast(ref_dir, Some(&ref_prefix)) else {
                st.3 += 1;
                continue;
            };
            let sh = &grp.trellis_packed.shape;
            if sh.len() != 3 || sh[0] * 16 != in_dim || sh[1] * 16 != out_dim {
                return Err(format!("{ref_prefix}: GGUF [{out_dim}, {in_dim}] vs EXL3 trellis {sh:?}"));
            }
            let cb = Exl3Codebook::from_markers(
                grp.mul1.as_ref().map(read_safetensor_bytes).transpose()?.as_deref(),
                grp.mcg.as_ref().map(read_safetensor_bytes).transpose()?.as_deref(),
            )?;
            let x: Vec<f32> = (0..in_dim).map(|i| (((i * 31 % 97) as f32) - 48.0) * 0.015625).collect();
            let mut y_ref = vec![0f32; out_dim];
            exl3_matvec_cpu(
                &read_safetensor_bytes(&grp.trellis_packed)?,
                grp.suh.as_ref().map(read_safetensor_bytes).transpose()?.as_deref(),
                grp.svh.as_ref().map(read_safetensor_bytes).transpose()?.as_deref(),
                in_dim,
                out_dim,
                sh[2] / 8,
                cb,
                &x,
                &mut y_ref,
            )?;
            let mut raw = vec![0u8; stride];
            f.read_exact_at(&mut raw, e.offset + (ex * stride) as u64).map_err(|x| format!("read {prefix}: {x}"))?;
            let mut w = vec![0f32; out_dim * in_dim];
            dequantize_row_to_f32(ty, &raw, &mut w).map_err(|x| format!("{prefix}: {x}"))?;
            let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
            for (row, &r) in w.chunks_exact(in_dim).zip(&y_ref) {
                let y: f64 = row.iter().zip(&x).map(|(&a, &b)| a as f64 * b as f64).sum();
                dot += y * r as f64;
                na += y * y;
                nb += r as f64 * r as f64;
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
            st.0 += 1;
            if cos < st.1 {
                st.1 = cos;
                st.2 = ref_prefix;
            }
        }
    }
    Ok(stats
        .into_iter()
        .map(|(k, (n, cos, worst, miss))| format!("big {k}: n={n} min_cos={cos:.6} worst={worst} missing_in_ref={miss}"))
        .collect())
}

fn entry_f32(f: &File, off: u64, len: usize, dtype: DType) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; len];
    f.read_exact_at(&mut raw, off).map_err(|e| e.to_string())?;
    Ok(match dtype {
        DType::F16 => raw.as_chunks::<2>().0.iter().map(|&c| f16::from_le_bytes(c).to_f32()).collect(),
        DType::BF16 => raw.as_chunks::<2>().0.iter().map(|&c| bf16::from_le_bytes(c).to_f32()).collect(),
        DType::F32 => raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
        other => return Err(format!("unsupported dtype {other:?}")),
    })
}

/// One line per tensor class (layer index folded): worst cosine, worst max-abs diff, mean signed diff.
/// Compares the sidecar against the same-named float tensors of a reference safetensors model directory.
pub fn verify_sidecar(sidecar_dir: &Path, ref_dir: &Path) -> Result<Vec<String>, String> {
    let side = load_safetensors_shard(&sidecar_dir.join(SIDECAR_NAME), false)?;
    let mut reference = std::collections::HashMap::new();
    let mut shards: Vec<_> = std::fs::read_dir(ref_dir)
        .map_err(|e| format!("read_dir {}: {e}", ref_dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("model-") && n.ends_with(".safetensors")))
        .collect();
    shards.sort();
    for sp in &shards {
        for e in load_safetensors_shard(sp, false)? {
            reference.insert(e.name.clone(), e);
        }
    }
    if reference.is_empty() {
        return Err(format!("no model-*.safetensors under {}", ref_dir.display()));
    }
    let sf = File::open(sidecar_dir.join(SIDECAR_NAME)).map_err(|e| e.to_string())?;
    // class -> (count, min cosine, max abs diff, sum mean diff, missing)
    let mut stats: BTreeMap<String, (usize, f64, f64, f64, usize)> = BTreeMap::new();
    for e in &side {
        let class: String = e
            .name
            .split('.')
            .map(|p| if p.chars().all(|c| c.is_ascii_digit()) { "N" } else { p })
            .collect::<Vec<_>>()
            .join(".");
        let st = stats.entry(class).or_insert((0, 1.0, 0.0, 0.0, 0));
        let Some(r) = reference.get(&e.name) else {
            st.4 += 1;
            continue;
        };
        if r.shape.iter().product::<usize>() != e.shape.iter().product::<usize>() {
            return Err(format!("{}: shape {:?} vs reference {:?}", e.name, e.shape, r.shape));
        }
        let a = entry_f32(&sf, e.file_offset, e.byte_len, e.dtype)?;
        let rf = File::open(&r.shard_path).map_err(|e| e.to_string())?;
        let bv = entry_f32(&rf, r.file_offset, r.byte_len, r.dtype).map_err(|x| format!("{}: {x}", e.name))?;
        let (mut dot, mut na, mut nb, mut mx, mut sum) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for (&x, &y) in a.iter().zip(&bv) {
            let (x, y) = (x as f64, y as f64);
            dot += x * y;
            na += x * x;
            nb += y * y;
            mx = mx.max((x - y).abs());
            sum += x - y;
        }
        st.0 += 1;
        st.1 = st.1.min(dot / (na.sqrt() * nb.sqrt()).max(1e-30));
        st.2 = st.2.max(mx);
        st.3 += sum / a.len() as f64;
    }
    Ok(stats
        .into_iter()
        .map(|(k, (n, cos, mx, sum, miss))| {
            format!("{k}: n={n} min_cos={cos:.6} max_abs_diff={mx:.5} mean_diff={:.5} missing_in_ref={miss}", sum / n.max(1) as f64)
        })
        .collect())
}
