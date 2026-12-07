//! Native GPU Qwen4 Vision + Video tower (`qwen4_moe_vision`) and 3D M-RoPE helpers.

use crate::gpu_runner::{HipDevBuf, HipRuntime};
use crate::hip_ffi::{HIP_MEMCPY_HOST_TO_DEVICE, HipStream};
use crate::qwen4_model::{
    Qwen4PreprocessorConfig, Qwen4TextConfig, Qwen4VisionConfig, convert_bf16_to_f16_bytes,
    convert_f32_to_f16_bytes,
};
use base64::Engine as _;
use barekrnl_core::formats::exl3::Exl3Codebook;
use barekrnl_core::formats::safetensors::{SafeTensorEntry, load_safetensors_shard};
use barekrnl_core::traits::DType;
use half::{bf16, f16};
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, ImageFormat};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::raw::c_void;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const MAX_ASPECT_RATIO: f64 = 200.0;
const MAX_IMAGE_BYTES: usize = 64 * 1024 * 1024;
const MAX_IMAGE_TOKENS_DEFAULT: usize = 262_144;
const VISION_ROPE_THETA: f64 = 10_000.0;
const VISION_LN_EPS: f32 = 1e-6;
const VISION_LRU_CAP: usize = 16;

#[derive(Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

struct VitDenseLinear {
    w_f16: HipDevBuf,
    bias_f16: HipDevBuf,
    in_dim: usize,
    out_dim: usize,
}

struct VitBlock {
    norm1_w_f16: HipDevBuf,
    norm1_b_f16: HipDevBuf,
    norm2_w_f16: HipDevBuf,
    norm2_b_f16: HipDevBuf,
    q_proj: VitDenseLinear,
    k_proj: VitDenseLinear,
    v_proj: VitDenseLinear,
    out_proj: VitDenseLinear,
    fc1: VitDenseLinear,
    fc2: VitDenseLinear,
}

#[derive(Clone, Debug)]
pub struct EncodedVisual {
    pub embeds_f32: Vec<f32>,
    pub grid_thw: (usize, usize, usize),
    pub digest: [u8; 32],
}

impl EncodedVisual {
    pub fn merged_tokens(&self, merge_size: usize) -> usize {
        let m2 = merge_size * merge_size;
        (self.grid_thw.0 * self.grid_thw.1 * self.grid_thw.2) / m2.max(1)
    }
}

pub struct Qwen4VisionTower {
    pub cfg: Qwen4VisionConfig,
    pub preproc: Qwen4PreprocessorConfig,
    rt: Arc<HipRuntime>,
    vit_stream: HipStream,
    patch_proj_w_f16: HipDevBuf,
    patch_proj_b_f16: HipDevBuf,
    pos_embed_f32: Vec<f32>,
    pos_side: usize,
    blocks: Vec<VitBlock>,
    merger_norm_w_f16: HipDevBuf,
    merger_norm_b_f16: HipDevBuf,
    merger_fc1: VitDenseLinear,
    merger_fc2: VitDenseLinear,
    gpu_lock: Mutex<()>,
    lru_cache: Mutex<VecDeque<([u8; 32], Arc<EncodedVisual>)>>,
}

unsafe impl Send for Qwen4VisionTower {}
unsafe impl Sync for Qwen4VisionTower {}

impl Drop for Qwen4VisionTower {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.rt.api.hip_stream_synchronize)(self.vit_stream);
            let _ = (self.rt.api.hip_stream_destroy)(self.vit_stream);
        }
    }
}

impl Qwen4VisionTower {
    pub fn load(dir: &Path, rt: Arc<HipRuntime>, text_cfg: &Qwen4TextConfig) -> Result<Option<Self>, String> {
        let Some(vis_cfg) = text_cfg.vision_config.clone() else {
            return Ok(None);
        };
        let t0 = Instant::now();
        let mut entries: HashMap<String, SafeTensorEntry> = HashMap::new();
        let mut shard_files: Vec<PathBuf> = Vec::new();

        let vision_k6 = dir.join("vision_k6.safetensors");
        if vision_k6.exists() {
            shard_files.push(vision_k6);
        }
        let idx_path = dir.join("model.safetensors.index.json");
        if idx_path.exists() {
            let idx_raw = std::fs::read_to_string(&idx_path)
                .map_err(|e| format!("read {}: {e}", idx_path.display()))?;
            let idx: IndexJson = serde_json::from_str(&idx_raw)
                .map_err(|e| format!("parse {}: {e}", idx_path.display()))?;
            let mut names: Vec<String> = idx
                .weight_map
                .iter()
                .filter_map(|(k, v)| {
                    if k.starts_with("model.visual.") || k.starts_with("visual.") {
                        Some(v.clone())
                    } else {
                        None
                    }
                })
                .collect();
            names.sort();
            names.dedup();
            for n in names {
                let p = dir.join(n);
                if !shard_files.contains(&p) {
                    shard_files.push(p);
                }
            }
        } else {
            let single = dir.join("model.safetensors");
            if single.exists() {
                shard_files.push(single);
            }
        }
        if shard_files.is_empty() {
            return Err("vision_config present but no safetensors shards found for model.visual.*".into());
        }

        for sp in &shard_files {
            for mut e in load_safetensors_shard(sp, false)? {
                let norm_name = if let Some(rest) = e.name.strip_prefix("model.visual.") {
                    format!("visual.{rest}")
                } else {
                    e.name.clone()
                };
                if norm_name.starts_with("visual.") {
                    e.name = norm_name;
                    // `vision_k6.safetensors` is inserted first so later main shards should not overwrite EXL3 entries.
                    entries.entry(e.name.clone()).or_insert(e);
                }
            }
        }
        if !entries.contains_key("visual.pos_embed.weight") {
            // Check remaining shards in case `index.json` omitted `pos_embed.weight` from visual filter.
            if let Ok(rd) = std::fs::read_dir(dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().is_some_and(|x| x == "safetensors") && !shard_files.contains(&p) {
                        for mut e in load_safetensors_shard(&p, false)? {
                            if let Some(rest) = e.name.strip_prefix("model.visual.") {
                                e.name = format!("visual.{rest}");
                            }
                            if e.name.starts_with("visual.") {
                                entries.entry(e.name.clone()).or_insert(e);
                            }
                        }
                    }
                }
            }
        }

        let open_files: RefCell<HashMap<PathBuf, File>> = RefCell::new(HashMap::new());
        let read_tensor_bytes = |name: &str| -> Result<(SafeTensorEntry, Vec<u8>), String> {
            let e = entries
                .get(name)
                .ok_or_else(|| format!("missing vision tensor {name}"))?
                .clone();
            let mut files_mut = open_files.borrow_mut();
            let f = match files_mut.get_mut(&e.shard_path) {
                Some(f) => f,
                None => {
                    let opened = File::open(&e.shard_path)
                        .map_err(|err| format!("open {}: {err}", e.shard_path.display()))?;
                    files_mut.entry(e.shard_path.clone()).or_insert(opened)
                }
            };
            f.seek(SeekFrom::Start(e.file_offset))
                .map_err(|err| format!("seek {name}: {err}"))?;
            let mut buf = vec![0u8; e.byte_len];
            f.read_exact(&mut buf)
                .map_err(|err| format!("read {name}: {err}"))?;
            Ok((e, buf))
        };

        let upload_f16 = |rt: &HipRuntime, e: &SafeTensorEntry, raw: &[u8]| -> Result<HipDevBuf, String> {
            let bytes = match e.dtype {
                DType::F16 => raw.to_vec(),
                DType::BF16 => {
                    let mut out = vec![0u8; raw.len()];
                    convert_bf16_to_f16_bytes(raw, &mut out);
                    out
                }
                DType::F32 => {
                    let mut out = vec![0u8; raw.len() / 2];
                    convert_f32_to_f16_bytes(raw, &mut out);
                    out
                }
                other => return Err(format!("unsupported float dtype {:?} for {}", other, e.name)),
            };
            let buf = HipDevBuf::alloc(rt.api.clone(), bytes.len().max(256))?;
            buf.upload(&bytes)?;
            Ok(buf)
        };

        // Patch embedding + learned positional embedding table.
        let (pe_w_e, pe_w_b) = read_tensor_bytes("visual.patch_embed.proj.weight")?;
        let (pe_b_e, pe_b_b) = read_tensor_bytes("visual.patch_embed.proj.bias")?;
        let patch_proj_w_f16 = upload_f16(&rt, &pe_w_e, &pe_w_b)?;
        let patch_proj_b_f16 = upload_f16(&rt, &pe_b_e, &pe_b_b)?;

        let (pos_e, pos_b) = read_tensor_bytes("visual.pos_embed.weight")?;
        let pos_embed_f32 = tensor_bytes_to_f32(&pos_e, &pos_b)?;
        let pos_side = (vis_cfg.num_position_embeddings as f64).sqrt().round() as usize;
        if pos_side * pos_side != vis_cfg.num_position_embeddings {
            return Err(format!(
                "num_position_embeddings={} is not square",
                vis_cfg.num_position_embeddings
            ));
        }

        let mut vit_stream: HipStream = std::ptr::null_mut();
        rt.api.check(
            unsafe { (rt.api.hip_stream_create)(&mut vit_stream) },
            "hipStreamCreate(vit_stream)",
        )?;
        // Reusable scratch buffers for 1-shot EXL3 dequantization into persistent F16 matrices.
        let max_tr_bytes = entries
            .values()
            .filter(|e| e.name.ends_with(".trellis"))
            .map(|e| e.byte_len)
            .max()
            .unwrap_or(256);
        let max_vec_bytes = 64usize * 1024;
        let raw_tr_tmp = HipDevBuf::alloc(rt.api.clone(), max_tr_bytes.max(256))?;
        let repack_tr_tmp = HipDevBuf::alloc(rt.api.clone(), max_tr_bytes.max(256))?;
        let suh_tmp = HipDevBuf::alloc(rt.api.clone(), max_vec_bytes)?;
        let svh_tmp = HipDevBuf::alloc(rt.api.clone(), max_vec_bytes)?;

        let dequant_exl3_linear = |prefix: &str,
                                   bias_slice_f16: Option<(usize, usize, &SafeTensorEntry, &[u8])>,
                                   w_slice_f16: Option<(usize, usize, usize, &SafeTensorEntry, &[u8])>|
         -> Result<VitDenseLinear, String> {
            let tr_name = format!("{prefix}.trellis");
            if let Some(_tr_e) = entries.get(&tr_name) {
                let (tr_e, tr_raw) = read_tensor_bytes(&tr_name)?;
                let (suh_e, suh_raw) = read_tensor_bytes(&format!("{prefix}.suh"))?;
                let (svh_e, svh_raw) = read_tensor_bytes(&format!("{prefix}.svh"))?;
                let (b_e, b_raw) = read_tensor_bytes(&format!("{prefix}.bias"))?;
                if tr_e.shape.len() != 3 || !tr_e.shape[2].is_multiple_of(8) {
                    return Err(format!("bad EXL3 vision trellis shape {tr_name}: {:?}", tr_e.shape));
                }
                let in_dim = tr_e.shape[0] * 16;
                let out_dim = tr_e.shape[1] * 16;
                let k2 = tr_e.shape[2] / 8;
                let m1 = entries
                    .get(&format!("{prefix}.mul1"))
                    .map(|_| read_tensor_bytes(&format!("{prefix}.mul1")).map(|x| x.1))
                    .transpose()?;
                let mcg = entries
                    .get(&format!("{prefix}.mcg"))
                    .map(|_| read_tensor_bytes(&format!("{prefix}.mcg")).map(|x| x.1))
                    .transpose()?;
                let cb = Exl3Codebook::from_markers(m1.as_deref(), mcg.as_deref())?;

                if suh_e.dtype != DType::F16 || svh_e.dtype != DType::F16 {
                    return Err(format!("expected F16 suh/svh on {prefix}"));
                }

                let w_f16 = HipDevBuf::alloc(rt.api.clone(), (out_dim * in_dim * 2).max(256))?;
                raw_tr_tmp.upload(&tr_raw)?;
                suh_tmp.upload(&suh_raw)?;
                svh_tmp.upload(&svh_raw)?;

                let st: HipStream = vit_stream;
                rt.launch_exl3_repack_tile(
                    raw_tr_tmp.ptr,
                    repack_tr_tmp.ptr,
                    (in_dim / 16) as u32,
                    (out_dim / 16) as u32,
                    k2 as u32,
                    0,
                    1,
                    st,
                )?;
                let mut trp = repack_tr_tmp.ptr;
                let mut sup = suh_tmp.ptr;
                let mut svp = svh_tmp.ptr;
                let mut rk0 = 0u64;
                let mut dst = w_f16.ptr;
                let (mut rks, mut bb, mut idi, mut odi, mut k2i, mut cbi, mut modi, mut ski) = (
                    0i32,
                    1i32,
                    in_dim as i32,
                    out_dim as i32,
                    k2 as i32,
                    cb as i32,
                    0i32,
                    1i32,
                );
                let (mut z0, mut exp_str, mut row_off) = (0usize, 0usize, 0usize);
                let mut args = [
                    &mut trp as *mut _ as *mut c_void,
                    &mut sup as *mut _ as *mut c_void,
                    &mut svp as *mut _ as *mut c_void,
                    &mut rk0 as *mut _ as *mut c_void,
                    &mut dst as *mut _ as *mut c_void,
                    &mut rks as *mut _ as *mut c_void,
                    &mut bb as *mut _ as *mut c_void,
                    &mut idi as *mut _ as *mut c_void,
                    &mut odi as *mut _ as *mut c_void,
                    &mut k2i as *mut _ as *mut c_void,
                    &mut cbi as *mut _ as *mut c_void,
                    &mut modi as *mut _ as *mut c_void,
                    &mut ski as *mut _ as *mut c_void,
                    &mut z0 as *mut _ as *mut c_void,
                    &mut z0 as *mut _ as *mut c_void,
                    &mut z0 as *mut _ as *mut c_void,
                    &mut exp_str as *mut _ as *mut c_void,
                    &mut row_off as *mut _ as *mut c_void,
                ];
                if in_dim % 128 != 0 || out_dim % 128 != 0 {
                    return Err(format!(
                        "EXL3 vision linear {prefix} shape [{out_dim}, {in_dim}] not divisible by 128"
                    ));
                }
                rt.launch_kernel(
                    "exl3_dequant_wht_experts_f16_k",
                    ((out_dim / 128) as u32, (in_dim / 128) as u32, 1),
                    (256, 1, 1),
                    0,
                    st,
                    &mut args,
                )?;
                rt.api.check(
                    unsafe { (rt.api.hip_stream_synchronize)(st) },
                    "hipStreamSynchronize(vit_stream load)",
                )?;
                let bias_f16 = upload_f16(&rt, &b_e, &b_raw)?;
                return Ok(VitDenseLinear {
                    w_f16,
                    bias_f16,
                    in_dim,
                    out_dim,
                });
            }

            // Fallback: dense BF16/F16 `.weight` or sliced `qkv`.
            let (out_dim, in_dim, w_f16) = if let Some((row_start, out_d, in_d, we, wr)) = w_slice_f16 {
                let row_bytes = in_d * dtype_elem_bytes(we.dtype)?;
                let sl = &wr[row_start * row_bytes..(row_start + out_d) * row_bytes];
                let mut sub_e = we.clone();
                sub_e.shape = vec![out_d, in_d];
                (out_d, in_d, upload_f16(&rt, &sub_e, sl)?)
            } else {
                let (we, wr) = read_tensor_bytes(&format!("{prefix}.weight"))?;
                if we.shape.len() != 2 {
                    return Err(format!("expected 2D vision weight {prefix}.weight"));
                }
                (we.shape[0], we.shape[1], upload_f16(&rt, &we, &wr)?)
            };
            let bias_f16 = if let Some((b_start, b_len, be, br)) = bias_slice_f16 {
                let eb = dtype_elem_bytes(be.dtype)?;
                let sl = &br[b_start * eb..(b_start + b_len) * eb];
                upload_f16(&rt, be, sl)?
            } else {
                let (be, br) = read_tensor_bytes(&format!("{prefix}.bias"))?;
                upload_f16(&rt, &be, &br)?
            };
            Ok(VitDenseLinear {
                w_f16,
                bias_f16,
                in_dim,
                out_dim,
            })
        };

        let h_dim = vis_cfg.hidden_size;
        let mut blocks = Vec::with_capacity(vis_cfg.depth);
        for i in 0..vis_cfg.depth {
            let p = format!("visual.blocks.{i}");
            let (n1w_e, n1w_b) = read_tensor_bytes(&format!("{p}.norm1.weight"))?;
            let (n1b_e, n1b_b) = read_tensor_bytes(&format!("{p}.norm1.bias"))?;
            let (n2w_e, n2w_b) = read_tensor_bytes(&format!("{p}.norm2.weight"))?;
            let (n2b_e, n2b_b) = read_tensor_bytes(&format!("{p}.norm2.bias"))?;

            let has_split_q = entries.contains_key(&format!("{p}.attn.q_proj.trellis"))
                || entries.contains_key(&format!("{p}.attn.q_proj.weight"));
            let (q_proj, k_proj, v_proj) = if has_split_q {
                (
                    dequant_exl3_linear(&format!("{p}.attn.q_proj"), None, None)?,
                    dequant_exl3_linear(&format!("{p}.attn.k_proj"), None, None)?,
                    dequant_exl3_linear(&format!("{p}.attn.v_proj"), None, None)?,
                )
            } else {
                let (qkv_we, qkv_wb) = read_tensor_bytes(&format!("{p}.attn.qkv.weight"))?;
                let (qkv_be, qkv_bb) = read_tensor_bytes(&format!("{p}.attn.qkv.bias"))?;
                (
                    dequant_exl3_linear(
                        &format!("{p}.attn.q_proj"),
                        Some((0, h_dim, &qkv_be, &qkv_bb)),
                        Some((0, h_dim, h_dim, &qkv_we, &qkv_wb)),
                    )?,
                    dequant_exl3_linear(
                        &format!("{p}.attn.k_proj"),
                        Some((h_dim, h_dim, &qkv_be, &qkv_bb)),
                        Some((h_dim, h_dim, h_dim, &qkv_we, &qkv_wb)),
                    )?,
                    dequant_exl3_linear(
                        &format!("{p}.attn.v_proj"),
                        Some((2 * h_dim, h_dim, &qkv_be, &qkv_bb)),
                        Some((2 * h_dim, h_dim, h_dim, &qkv_we, &qkv_wb)),
                    )?,
                )
            };

            let out_proj = dequant_exl3_linear(&format!("{p}.attn.proj"), None, None)?;
            let fc1 = dequant_exl3_linear(&format!("{p}.mlp.linear_fc1"), None, None)?;
            let fc2 = dequant_exl3_linear(&format!("{p}.mlp.linear_fc2"), None, None)?;

            blocks.push(VitBlock {
                norm1_w_f16: upload_f16(&rt, &n1w_e, &n1w_b)?,
                norm1_b_f16: upload_f16(&rt, &n1b_e, &n1b_b)?,
                norm2_w_f16: upload_f16(&rt, &n2w_e, &n2w_b)?,
                norm2_b_f16: upload_f16(&rt, &n2b_e, &n2b_b)?,
                q_proj,
                k_proj,
                v_proj,
                out_proj,
                fc1,
                fc2,
            });
        }

        let (mnw_e, mnw_b) = read_tensor_bytes("visual.merger.norm.weight")?;
        let (mnb_e, mnb_b) = read_tensor_bytes("visual.merger.norm.bias")?;
        let merger_norm_w_f16 = upload_f16(&rt, &mnw_e, &mnw_b)?;
        let merger_norm_b_f16 = upload_f16(&rt, &mnb_e, &mnb_b)?;
        let merger_fc1 = dequant_exl3_linear("visual.merger.linear_fc1", None, None)?;
        let merger_fc2 = dequant_exl3_linear("visual.merger.linear_fc2", None, None)?;

        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "[barekrnl] loaded Qwen4 ViT tower ({} blocks, D={}, out={}, mlp_stride={}) in {dt_ms:.1}ms",
            blocks.len(),
            vis_cfg.hidden_size,
            vis_cfg.out_hidden_size,
            blocks.first().map_or(vis_cfg.intermediate_size, |b| b.fc1.out_dim),
        );

        Ok(Some(Self {
            cfg: vis_cfg,
            preproc: text_cfg.preproc_config.clone(),
            rt,
            vit_stream,
            patch_proj_w_f16,
            patch_proj_b_f16,
            pos_embed_f32,
            pos_side,
            blocks,
            merger_norm_w_f16,
            merger_norm_b_f16,
            merger_fc1,
            merger_fc2,
            gpu_lock: Mutex::new(()),
            lru_cache: Mutex::new(VecDeque::with_capacity(VISION_LRU_CAP)),
        }))
    }

    pub fn encode_image_url(&self, url: &str) -> Result<Arc<EncodedVisual>, String> {
        let img = decode_image_url(url, MAX_IMAGE_BYTES)?;
        self.encode_dynamic_image(&img)
    }

    pub fn encode_image_bytes(&self, bytes: &[u8]) -> Result<Arc<EncodedVisual>, String> {
        let img = decode_image_bytes(bytes)?;
        self.encode_dynamic_image(&img)
    }

    pub fn encode_dynamic_image(&self, img: &DynamicImage) -> Result<Arc<EncodedVisual>, String> {
        let (h, w, rgb) = resize_image_rgb(
            img,
            self.preproc.min_pixels,
            self.preproc.max_pixels,
            self.cfg.patch_size * self.cfg.spatial_merge_size,
        )?;
        let digest = compute_visual_digest(1, h as u32, w as u32, &rgb);
        if let Ok(mut guard) = self.lru_cache.lock()
            && let Some(pos) = guard.iter().position(|(d, _)| *d == digest)
        {
            let (_, cached) = guard.remove(pos).unwrap();
            guard.push_back((digest, cached.clone()));
            return Ok(cached);
        }
        let (patches_f16, grid_thw) = patchify_frames(
            &[rgb.as_slice()],
            h,
            w,
            self.cfg.patch_size,
            self.cfg.temporal_patch_size,
            self.cfg.spatial_merge_size,
            self.preproc.image_mean,
            self.preproc.image_std,
        )?;
        let embeds_f32 = self.run_vit_gpu(&patches_f16, grid_thw)?;
        let res = Arc::new(EncodedVisual {
            embeds_f32,
            grid_thw,
            digest,
        });
        if let Ok(mut guard) = self.lru_cache.lock() {
            if guard.len() >= VISION_LRU_CAP {
                guard.pop_front();
            }
            guard.push_back((digest, res.clone()));
        }
        Ok(res)
    }

    pub fn encode_video_urls(&self, urls: &[String]) -> Result<Arc<EncodedVisual>, String> {
        if urls.is_empty() {
            return Err("video frame list is empty".into());
        }
        let mut decoded = Vec::with_capacity(urls.len());
        for u in urls {
            decoded.push(decode_image_url(u, MAX_IMAGE_BYTES)?);
        }
        let unit = self.cfg.patch_size * self.cfg.spatial_merge_size;
        let per_frame_max = (self.preproc.max_pixels / urls.len().max(1)).max(self.preproc.min_pixels);
        let (h, w, first_rgb) = resize_image_rgb(&decoded[0], self.preproc.min_pixels, per_frame_max, unit)?;
        let mut rgbs: Vec<Vec<u8>> = Vec::with_capacity(decoded.len());
        rgbs.push(first_rgb);
        for d_img in decoded.iter().skip(1) {
            rgbs.push(resize_exact_rgb(d_img, h, w));
        }
        let mut hasher = Sha256::new();
        hasher.update((rgbs.len() as u32).to_le_bytes());
        hasher.update((h as u32).to_le_bytes());
        hasher.update((w as u32).to_le_bytes());
        for frame in &rgbs {
            hasher.update(frame);
        }
        let digest: [u8; 32] = hasher.finalize().into();

        if let Ok(mut guard) = self.lru_cache.lock()
            && let Some(pos) = guard.iter().position(|(d, _)| *d == digest)
        {
            let (_, cached) = guard.remove(pos).unwrap();
            guard.push_back((digest, cached.clone()));
            return Ok(cached);
        }
        let frame_refs: Vec<&[u8]> = rgbs.iter().map(|v| v.as_slice()).collect();
        let (patches_f16, grid_thw) = patchify_frames(
            &frame_refs,
            h,
            w,
            self.cfg.patch_size,
            self.cfg.temporal_patch_size,
            self.cfg.spatial_merge_size,
            self.preproc.image_mean,
            self.preproc.image_std,
        )?;
        let embeds_f32 = self.run_vit_gpu(&patches_f16, grid_thw)?;
        let res = Arc::new(EncodedVisual {
            embeds_f32,
            grid_thw,
            digest,
        });
        if let Ok(mut guard) = self.lru_cache.lock() {
            if guard.len() >= VISION_LRU_CAP {
                guard.pop_front();
            }
            guard.push_back((digest, res.clone()));
        }
        Ok(res)
    }

    fn run_vit_gpu(&self, patches_f16: &[u16], grid_thw: (usize, usize, usize)) -> Result<Vec<f32>, String> {
        let (t_grid, gh, gw) = grid_thw;
        let n_patches = t_grid * gh * gw;
        let merge = self.cfg.spatial_merge_size;
        let n_merged = n_patches / (merge * merge);
        let h_dim = self.cfg.hidden_size;
        let n_heads = self.cfg.num_heads;
        let hd = h_dim / n_heads;
        let mlp_stride = self.blocks[0].fc1.out_dim;
        let mlp_active = self.cfg.intermediate_size;
        let merger_in = h_dim * merge * merge;
        let merger_mid = self.merger_fc1.out_dim;
        let out_dim = self.cfg.out_hidden_size;
        let patch_dim = self.cfg.in_channels * self.cfg.temporal_patch_size * self.cfg.patch_size * self.cfg.patch_size;
        if patches_f16.len() != n_patches * patch_dim {
            return Err(format!(
                "patch buffer size mismatch: got {}, expected {}",
                patches_f16.len(),
                n_patches * patch_dim
            ));
        }

        let pos_interp = pos_embed_interp(
            &self.pos_embed_f32,
            self.pos_side,
            h_dim,
            t_grid,
            gh,
            gw,
            merge,
        );
        let (cos_f32, sin_f32) = vision_rope_2d(t_grid, gh, gw, merge, hd, VISION_ROPE_THETA);

        let _guard = self.gpu_lock.lock().map_err(|_| "vit gpu lock poisoned")?;
        let st = self.vit_stream;

        let patches_dev = HipDevBuf::alloc(self.rt.api.clone(), (n_patches * patch_dim * 2).max(256))?;
        let pos_dev = HipDevBuf::alloc(self.rt.api.clone(), (n_patches * h_dim * 4).max(256))?;
        let cos_dev = HipDevBuf::alloc(self.rt.api.clone(), (n_patches * hd * 4).max(256))?;
        let sin_dev = HipDevBuf::alloc(self.rt.api.clone(), (n_patches * hd * 4).max(256))?;
        let res_dev = HipDevBuf::alloc(self.rt.api.clone(), (n_patches * h_dim * 4).max(256))?;
        let x_f16 = HipDevBuf::alloc(self.rt.api.clone(), (n_patches * h_dim * 2).max(256))?;
        let q_f16 = HipDevBuf::alloc(self.rt.api.clone(), (n_patches * h_dim * 2).max(256))?;
        let k_f16 = HipDevBuf::alloc(self.rt.api.clone(), (n_patches * h_dim * 2).max(256))?;
        let v_f16 = HipDevBuf::alloc(self.rt.api.clone(), (n_patches * h_dim * 2).max(256))?;
        let q_rot_f32 = HipDevBuf::alloc(self.rt.api.clone(), (n_patches * h_dim * 4).max(256))?;
        let k_rot_f32 = HipDevBuf::alloc(self.rt.api.clone(), (n_patches * h_dim * 4).max(256))?;
        let v_rot_f32 = HipDevBuf::alloc(self.rt.api.clone(), (n_patches * h_dim * 4).max(256))?;
        let attn_f16 = HipDevBuf::alloc(self.rt.api.clone(), (n_patches * h_dim * 2).max(256))?;
        let fc1_buf_a = HipDevBuf::alloc(
            self.rt.api.clone(),
            ((n_patches * mlp_stride).max(n_merged * merger_mid) * 2).max(256),
        )?;
        let fc1_buf_b = HipDevBuf::alloc(
            self.rt.api.clone(),
            ((n_patches * mlp_stride).max(n_merged * merger_mid) * 2).max(256),
        )?;
        let out_f16 = HipDevBuf::alloc(self.rt.api.clone(), (n_merged * out_dim * 2).max(256))?;
        let out_f32 = HipDevBuf::alloc(self.rt.api.clone(), (n_merged * out_dim * 4).max(256))?;

        upload_slice_async(&self.rt, patches_dev.ptr, patches_f16, st)?;
        upload_slice_async(&self.rt, pos_dev.ptr, &pos_interp, st)?;
        upload_slice_async(&self.rt, cos_dev.ptr, &cos_f32, st)?;
        upload_slice_async(&self.rt, sin_dev.ptr, &sin_f32, st)?;

        // 1. patch_embed.proj: [N, patch_dim] @ [h_dim, patch_dim].T -> x_f16 [N, h_dim]
        self.rt.hipblaslt_gemm_f16(
            self.patch_proj_w_f16.ptr,
            patches_dev.ptr,
            x_f16.ptr,
            n_patches as i32,
            h_dim as i32,
            patch_dim as i32,
            1,
            0,
            0,
            0,
            false,
            1.0,
            0.0,
            st,
        )?;
        let (mut x_p, mut pb_p, mut pos_p, mut r_p, mut n_i, mut d_i) = (
            x_f16.ptr,
            self.patch_proj_b_f16.ptr,
            pos_dev.ptr,
            res_dev.ptr,
            n_patches as i32,
            h_dim as i32,
        );
        let mut ap_args = [
            &mut x_p as *mut _ as *mut c_void,
            &mut pb_p as *mut _ as *mut c_void,
            &mut pos_p as *mut _ as *mut c_void,
            &mut r_p as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "vit_add_bias_pos_f32",
            ((n_patches * h_dim).div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            st,
            &mut ap_args,
        )?;

        let mut eps = VISION_LN_EPS;
        let mut nh_i = n_heads as i32;
        let mut hd_i = hd as i32;
        let mut ms_i = mlp_stride as i32;
        let mut ma_i = mlp_active as i32;

        // 2. 27 ViT blocks
        for blk in &self.blocks {
            // norm1
            let (mut w1, mut b1, mut xf_p) = (blk.norm1_w_f16.ptr, blk.norm1_b_f16.ptr, x_f16.ptr);
            let mut ln1_args = [
                &mut r_p as *mut _ as *mut c_void,
                &mut w1 as *mut _ as *mut c_void,
                &mut b1 as *mut _ as *mut c_void,
                &mut xf_p as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "vit_layernorm_f32_to_f16",
                (n_patches as u32, 1, 1),
                (256, 1, 1),
                0,
                st,
                &mut ln1_args,
            )?;

            // Q, K, V projections
            for (lin, dst_ptr) in [
                (&blk.q_proj, q_f16.ptr),
                (&blk.k_proj, k_f16.ptr),
                (&blk.v_proj, v_f16.ptr),
            ] {
                self.rt.hipblaslt_gemm_f16(
                    lin.w_f16.ptr,
                    x_f16.ptr,
                    dst_ptr,
                    n_patches as i32,
                    lin.out_dim as i32,
                    lin.in_dim as i32,
                    1,
                    0,
                    0,
                    0,
                    false,
                    1.0,
                    0.0,
                    st,
                )?;
            }

            // Q/K/V biases + 2D RoPE
            let (
                mut qp_d,
                mut kp_d,
                mut vp_d,
                mut bq_d,
                mut bk_d,
                mut bv_d,
                mut c_d,
                mut s_d,
                mut qr_d,
                mut kr_d,
                mut vr_d,
            ) = (
                q_f16.ptr,
                k_f16.ptr,
                v_f16.ptr,
                blk.q_proj.bias_f16.ptr,
                blk.k_proj.bias_f16.ptr,
                blk.v_proj.bias_f16.ptr,
                cos_dev.ptr,
                sin_dev.ptr,
                q_rot_f32.ptr,
                k_rot_f32.ptr,
                v_rot_f32.ptr,
            );
            let mut r2_args = [
                &mut qp_d as *mut _ as *mut c_void,
                &mut kp_d as *mut _ as *mut c_void,
                &mut vp_d as *mut _ as *mut c_void,
                &mut bq_d as *mut _ as *mut c_void,
                &mut bk_d as *mut _ as *mut c_void,
                &mut bv_d as *mut _ as *mut c_void,
                &mut c_d as *mut _ as *mut c_void,
                &mut s_d as *mut _ as *mut c_void,
                &mut qr_d as *mut _ as *mut c_void,
                &mut kr_d as *mut _ as *mut c_void,
                &mut vr_d as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "vit_qk_bias_rope_2d_f32",
                (n_patches as u32, 1, 1),
                (256, 1, 1),
                0,
                st,
                &mut r2_args,
            )?;

            // Bidirectional self-attention per temporal slice (`frame_patches = gh * gw`).
            let mut ao_d = attn_f16.ptr;
            let mut fp_i = (gh * gw) as i32;
            let mut at_args = [
                &mut qr_d as *mut _ as *mut c_void,
                &mut kr_d as *mut _ as *mut c_void,
                &mut vr_d as *mut _ as *mut c_void,
                &mut ao_d as *mut _ as *mut c_void,
                &mut fp_i as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "vit_attn_bidirectional_f32",
                (n_heads as u32, (gh * gw).div_ceil(4) as u32, t_grid as u32),
                (128, 1, 1),
                0,
                st,
                &mut at_args,
            )?;

            // out_proj + bias + residual
            self.rt.hipblaslt_gemm_f16(
                blk.out_proj.w_f16.ptr,
                attn_f16.ptr,
                x_f16.ptr,
                n_patches as i32,
                blk.out_proj.out_dim as i32,
                blk.out_proj.in_dim as i32,
                1,
                0,
                0,
                0,
                false,
                1.0,
                0.0,
                st,
            )?;
            let mut bo_d = blk.out_proj.bias_f16.ptr;
            let mut res1_args = [
                &mut r_p as *mut _ as *mut c_void,
                &mut xf_p as *mut _ as *mut c_void,
                &mut bo_d as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "vit_add_bias_residual_f32",
                ((n_patches * h_dim).div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                st,
                &mut res1_args,
            )?;

            // norm2
            let (mut w2, mut b2) = (blk.norm2_w_f16.ptr, blk.norm2_b_f16.ptr);
            let mut ln2_args = [
                &mut r_p as *mut _ as *mut c_void,
                &mut w2 as *mut _ as *mut c_void,
                &mut b2 as *mut _ as *mut c_void,
                &mut xf_p as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "vit_layernorm_f32_to_f16",
                (n_patches as u32, 1, 1),
                (256, 1, 1),
                0,
                st,
                &mut ln2_args,
            )?;

            // mlp.linear_fc1 + gelu_tanh (zeroing cols >= intermediate_size)
            self.rt.hipblaslt_gemm_f16(
                blk.fc1.w_f16.ptr,
                x_f16.ptr,
                fc1_buf_a.ptr,
                n_patches as i32,
                blk.fc1.out_dim as i32,
                blk.fc1.in_dim as i32,
                1,
                0,
                0,
                0,
                false,
                1.0,
                0.0,
                st,
            )?;
            let (mut fa_p, mut bf1_p, mut fb_p) = (fc1_buf_a.ptr, blk.fc1.bias_f16.ptr, fc1_buf_b.ptr);
            let mut gt_args = [
                &mut fa_p as *mut _ as *mut c_void,
                &mut bf1_p as *mut _ as *mut c_void,
                &mut fb_p as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut ms_i as *mut _ as *mut c_void,
                &mut ma_i as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "vit_bias_gelu_tanh_f16",
                ((n_patches * mlp_stride).div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                st,
                &mut gt_args,
            )?;

            // mlp.linear_fc2 + bias + residual
            self.rt.hipblaslt_gemm_f16(
                blk.fc2.w_f16.ptr,
                fc1_buf_b.ptr,
                x_f16.ptr,
                n_patches as i32,
                blk.fc2.out_dim as i32,
                blk.fc2.in_dim as i32,
                1,
                0,
                0,
                0,
                false,
                1.0,
                0.0,
                st,
            )?;
            let mut bf2_p = blk.fc2.bias_f16.ptr;
            let mut res2_args = [
                &mut r_p as *mut _ as *mut c_void,
                &mut xf_p as *mut _ as *mut c_void,
                &mut bf2_p as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "vit_add_bias_residual_f32",
                ((n_patches * h_dim).div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                st,
                &mut res2_args,
            )?;
        }

        // 3. Merger: LayerNorm on [N_patches, h_dim] -> view as [N_merged, merger_in] -> fc1 + gelu_erf -> fc2 + bias
        let (mut mnw, mut mnb, mut xf_p) = (self.merger_norm_w_f16.ptr, self.merger_norm_b_f16.ptr, x_f16.ptr);
        let mut lnm_args = [
            &mut r_p as *mut _ as *mut c_void,
            &mut mnw as *mut _ as *mut c_void,
            &mut mnb as *mut _ as *mut c_void,
            &mut xf_p as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "vit_layernorm_f32_to_f16",
            (n_patches as u32, 1, 1),
            (256, 1, 1),
            0,
            st,
            &mut lnm_args,
        )?;
        if self.merger_fc1.in_dim != merger_in {
            return Err(format!(
                "merger.linear_fc1 in_dim {} != {}",
                self.merger_fc1.in_dim, merger_in
            ));
        }
        self.rt.hipblaslt_gemm_f16(
            self.merger_fc1.w_f16.ptr,
            x_f16.ptr,
            fc1_buf_a.ptr,
            n_merged as i32,
            self.merger_fc1.out_dim as i32,
            self.merger_fc1.in_dim as i32,
            1,
            0,
            0,
            0,
            false,
            1.0,
            0.0,
            st,
        )?;
        let (mut fa_p, mut mb1_p, mut fb_p, mut nm_i, mut mm_i) = (
            fc1_buf_a.ptr,
            self.merger_fc1.bias_f16.ptr,
            fc1_buf_b.ptr,
            n_merged as i32,
            merger_mid as i32,
        );
        let mut ge_args = [
            &mut fa_p as *mut _ as *mut c_void,
            &mut mb1_p as *mut _ as *mut c_void,
            &mut fb_p as *mut _ as *mut c_void,
            &mut nm_i as *mut _ as *mut c_void,
            &mut mm_i as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "vit_bias_gelu_erf_f16",
            ((n_merged * merger_mid).div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            st,
            &mut ge_args,
        )?;

        self.rt.hipblaslt_gemm_f16(
            self.merger_fc2.w_f16.ptr,
            fc1_buf_b.ptr,
            out_f16.ptr,
            n_merged as i32,
            out_dim as i32,
            self.merger_fc2.in_dim as i32,
            1,
            0,
            0,
            0,
            false,
            1.0,
            0.0,
            st,
        )?;
        let (mut o16_p, mut mb2_p, mut o32_p, mut od_i) = (
            out_f16.ptr,
            self.merger_fc2.bias_f16.ptr,
            out_f32.ptr,
            out_dim as i32,
        );
        let mut mf2_args = [
            &mut o16_p as *mut _ as *mut c_void,
            &mut mb2_p as *mut _ as *mut c_void,
            &mut o32_p as *mut _ as *mut c_void,
            &mut nm_i as *mut _ as *mut c_void,
            &mut od_i as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "vit_bias_f16_to_f32",
            ((n_merged * out_dim).div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            st,
            &mut mf2_args,
        )?;

        self.rt.api.check(
            unsafe { (self.rt.api.hip_stream_synchronize)(st) },
            "hipStreamSynchronize(vit_stream)",
        )?;
        let mut out_bytes = vec![0u8; n_merged * out_dim * 4];
        out_f32.download(&mut out_bytes)?;
        let embeds_f32: Vec<f32> = out_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok(embeds_f32)
    }
}

fn upload_slice_async<T>(rt: &HipRuntime, dst_ptr: u64, src: &[T], stream: HipStream) -> Result<(), String> {
    let bytes = std::mem::size_of_val(src);
    if bytes == 0 {
        return Ok(());
    }
    rt.api.check(
        unsafe {
            (rt.api.hip_memcpy_async)(
                dst_ptr as *mut c_void,
                src.as_ptr() as *const c_void,
                bytes,
                HIP_MEMCPY_HOST_TO_DEVICE,
                stream,
            )
        },
        "vit upload slice H2D",
    )
}

fn dtype_elem_bytes(dt: DType) -> Result<usize, String> {
    match dt {
        DType::F16 | DType::BF16 => Ok(2),
        DType::F32 => Ok(4),
        other => Err(format!("unsupported vision fallback dtype {other:?}")),
    }
}

fn tensor_bytes_to_f32(e: &SafeTensorEntry, raw: &[u8]) -> Result<Vec<f32>, String> {
    match e.dtype {
        DType::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect()),
        DType::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c).to_f32())
            .collect()),
        DType::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        other => Err(format!("unsupported pos_embed dtype {:?} for {}", other, e.name)),
    }
}

pub fn decode_image_url(url: &str, max_bytes: usize) -> Result<DynamicImage, String> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err("image_url.url must be a non-empty string".into());
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err("remote http(s) image URLs are disabled; send a base64 data:image/... URL".into());
    }
    let b64_payload = if trimmed.starts_with("data:") {
        let Some((head, payload)) = trimmed.split_once(',') else {
            return Err("malformed data: URL for image".into());
        };
        if !head.contains(";base64") {
            return Err("only base64 data: URLs are supported for images".into());
        }
        payload.trim()
    } else {
        trimmed
    };
    if (b64_payload.len() * 3) / 4 > max_bytes {
        return Err(format!("encoded image exceeds max_bytes={max_bytes}"));
    }
    let raw = base64::engine::general_purpose::STANDARD
        .decode(b64_payload.as_bytes())
        .or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(b64_payload.as_bytes()))
        .map_err(|_| "invalid base64 image payload".to_string())?;
    if raw.is_empty() {
        return Err("empty image payload".into());
    }
    if raw.len() > max_bytes {
        return Err(format!("decoded image bytes exceed max_bytes={max_bytes}"));
    }
    decode_image_bytes(&raw)
}

pub fn decode_image_bytes(raw: &[u8]) -> Result<DynamicImage, String> {
    let fmt = image::guess_format(raw).map_err(|_| "unable to guess image format".to_string())?;
    match fmt {
        ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP | ImageFormat::Gif | ImageFormat::Bmp => {}
        other => return Err(format!("unsupported image format {other:?}")),
    }
    image::load_from_memory_with_format(raw, fmt).map_err(|e| format!("image decode failed: {e}"))
}

fn flatten_on_white_rgb(img: &DynamicImage) -> Vec<u8> {
    match img {
        DynamicImage::ImageRgb8(rgb) => rgb.as_raw().clone(),
        DynamicImage::ImageRgba8(_)
        | DynamicImage::ImageLumaA8(_)
        | DynamicImage::ImageRgba16(_)
        | DynamicImage::ImageLumaA16(_) => {
            let rgba = img.to_rgba8();
            let mut out = Vec::with_capacity((rgba.width() * rgba.height() * 3) as usize);
            for p in rgba.pixels() {
                let a = p[3] as u32;
                let inv_a = 255 - a;
                let r = ((p[0] as u32 * a + 255 * inv_a) / 255) as u8;
                let g = ((p[1] as u32 * a + 255 * inv_a) / 255) as u8;
                let b = ((p[2] as u32 * a + 255 * inv_a) / 255) as u8;
                out.extend_from_slice(&[r, g, b]);
            }
            out
        }
        _ => img.to_rgb8().into_raw(),
    }
}

pub fn smart_resize(height: usize, width: usize, min_pixels: usize, max_pixels: usize, unit: usize) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 {
        return Err("image has zero dimension".into());
    }
    let aspect = (height.max(width) as f64) / (height.min(width) as f64);
    if aspect > MAX_ASPECT_RATIO {
        return Err(format!("image aspect ratio exceeds {MAX_ASPECT_RATIO}:1"));
    }
    let u = unit.max(1) as f64;
    let round_u = |v: usize| -> usize { ((v as f64 / u).round() as usize * unit).max(unit) };
    let mut h_bar = round_u(height);
    let mut w_bar = round_u(width);
    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = (((height as f64 / beta / u).floor() as usize) * unit).max(unit);
        w_bar = (((width as f64 / beta / u).floor() as usize) * unit).max(unit);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h_bar = (((height as f64 * beta / u).ceil() as usize) * unit).max(unit);
        w_bar = (((width as f64 * beta / u).ceil() as usize) * unit).max(unit);
    }
    Ok((h_bar, w_bar))
}

fn resize_image_rgb(img: &DynamicImage, min_pixels: usize, max_pixels: usize, unit: usize) -> Result<(usize, usize, Vec<u8>), String> {
    let (w0, h0) = img.dimensions();
    let (h, w) = smart_resize(h0 as usize, w0 as usize, min_pixels, max_pixels, unit)?;
    Ok((h, w, resize_exact_rgb(img, h, w)))
}

fn resize_exact_rgb(img: &DynamicImage, target_h: usize, target_w: usize) -> Vec<u8> {
    let (w0, h0) = img.dimensions();
    let flat = flatten_on_white_rgb(img);
    if w0 as usize == target_w && h0 as usize == target_h {
        return flat;
    }
    let src_buf = image::RgbImage::from_raw(w0, h0, flat).expect("flat rgb len matches w0*h0*3");
    let resized = image::imageops::resize(&src_buf, target_w as u32, target_h as u32, FilterType::CatmullRom);
    resized.into_raw()
}

pub fn compute_visual_digest(t_frames: u32, h: u32, w: u32, rgb: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    if t_frames > 1 {
        hasher.update(t_frames.to_le_bytes());
    }
    hasher.update(h.to_le_bytes());
    hasher.update(w.to_le_bytes());
    hasher.update(rgb);
    hasher.finalize().into()
}

pub fn patchify_frames(
    frames_rgb: &[&[u8]],
    h: usize,
    w: usize,
    patch: usize,
    temporal_patch: usize,
    merge: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<(Vec<u16>, (usize, usize, usize)), String> {
    let unit = patch * merge;
    if !h.is_multiple_of(unit) || !w.is_multiple_of(unit) {
        return Err(format!("resized image {h}x{w} is not divisible by unit={unit}"));
    }
    if frames_rgb.is_empty() || temporal_patch == 0 {
        return Err("empty frames or zero temporal_patch_size".into());
    }
    for (fi, f) in frames_rgb.iter().enumerate() {
        if f.len() != h * w * 3 {
            return Err(format!("frame {fi} len {} != {}", f.len(), h * w * 3));
        }
    }
    let gh = h / patch;
    let gw = w / patch;
    let bh_cnt = gh / merge;
    let bw_cnt = gw / merge;
    let t_grid = frames_rgb.len().div_ceil(temporal_patch);
    let patch_dim = 3 * temporal_patch * patch * patch;
    let total_patches = t_grid * gh * gw;
    let mut out = vec![0u16; total_patches * patch_dim];
    let inv255 = 1.0f32 / 255.0f32;

    let mut p_idx = 0usize;
    for tg in 0..t_grid {
        for bh in 0..bh_cnt {
            for bw in 0..bw_cnt {
                for in_r in 0..merge {
                    for in_c in 0..merge {
                        let py0 = (bh * merge + in_r) * patch;
                        let px0 = (bw * merge + in_c) * patch;
                        let dst = &mut out[p_idx * patch_dim..(p_idx + 1) * patch_dim];
                        let mut off = 0usize;
                        for ch in 0..3 {
                            let inv_std = 1.0f32 / std[ch];
                            let m = mean[ch];
                            for tp in 0..temporal_patch {
                                let frame_idx = (tg * temporal_patch + tp).min(frames_rgb.len() - 1);
                                let frame = frames_rgb[frame_idx];
                                for dy in 0..patch {
                                    let row_base = ((py0 + dy) * w + px0) * 3 + ch;
                                    for dx in 0..patch {
                                        let v = frame[row_base + dx * 3] as f32 * inv255;
                                        let norm = (v - m) * inv_std;
                                        dst[off] = f16::from_f32(norm).to_bits();
                                        off += 1;
                                    }
                                }
                            }
                        }
                        p_idx += 1;
                    }
                }
            }
        }
    }
    Ok((out, (t_grid, gh, gw)))
}

pub fn patch_rows_cols(gh: usize, gw: usize, merge: usize) -> Vec<(usize, usize)> {
    let bw_cnt = gw / merge;
    let m2 = merge * merge;
    let total = gh * gw;
    let mut rc = Vec::with_capacity(total);
    for i in 0..total {
        let in_col = i % merge;
        let in_row = (i / merge) % merge;
        let block_col = (i / m2) % bw_cnt;
        let block_row = i / (m2 * bw_cnt);
        rc.push((block_row * merge + in_row, block_col * merge + in_col));
    }
    rc
}

pub fn pos_embed_interp(
    pos_table_f32: &[f32],
    pos_side: usize,
    hidden_size: usize,
    t_grid: usize,
    gh: usize,
    gw: usize,
    merge: usize,
) -> Vec<f32> {
    let per_frame = gh * gw;
    let rc = patch_rows_cols(gh, gw, merge);
    let mut single = vec![0.0f32; per_frame * hidden_size];
    let h_scale = if gh > 1 {
        (pos_side - 1) as f32 / (gh - 1) as f32
    } else {
        0.0
    };
    let w_scale = if gw > 1 {
        (pos_side - 1) as f32 / (gw - 1) as f32
    } else {
        0.0
    };
    for (p, &(r, c)) in rc.iter().enumerate() {
        let r_src = (r as f32) * h_scale;
        let c_src = (c as f32) * w_scale;
        let r0 = (r_src.floor() as usize).min(pos_side - 1);
        let c0 = (c_src.floor() as usize).min(pos_side - 1);
        let r1 = (r0 + 1).min(pos_side - 1);
        let c1 = (c0 + 1).min(pos_side - 1);
        let rw1 = (1.0 - (r_src - r0 as f32)).max(0.0);
        let rw2 = if r0 == r1 { 0.0 } else { (1.0 - (r1 as f32 - r_src)).max(0.0) };
        let cw1 = (1.0 - (c_src - c0 as f32)).max(0.0);
        let cw2 = if c0 == c1 { 0.0 } else { (1.0 - (c1 as f32 - c_src)).max(0.0) };

        let idxs = [
            (r0 * pos_side + c0, rw1 * cw1),
            (r0 * pos_side + c1, rw1 * cw2),
            (r1 * pos_side + c0, rw2 * cw1),
            (r1 * pos_side + c1, rw2 * cw2),
        ];
        let dst = &mut single[p * hidden_size..(p + 1) * hidden_size];
        for &(tidx, wgt) in &idxs {
            if wgt == 0.0 {
                continue;
            }
            let src = &pos_table_f32[tidx * hidden_size..(tidx + 1) * hidden_size];
            for d in 0..hidden_size {
                dst[d] += src[d] * wgt;
            }
        }
    }
    let mut out = Vec::with_capacity(t_grid * per_frame * hidden_size);
    for _ in 0..t_grid {
        out.extend_from_slice(&single);
    }
    out
}

pub fn vision_rope_2d(
    t_grid: usize,
    gh: usize,
    gw: usize,
    merge: usize,
    head_dim: usize,
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let rc = patch_rows_cols(gh, gw, merge);
    let per_frame = rc.len();
    let half = head_dim / 2;
    let quarter = half / 2;
    let inv: Vec<f64> = (0..quarter)
        .map(|k| 1.0 / theta.powf((2 * k) as f64 / half as f64))
        .collect();
    let mut cos_single = vec![0.0f32; per_frame * head_dim];
    let mut sin_single = vec![0.0f32; per_frame * head_dim];
    for (p, &(r, c)) in rc.iter().enumerate() {
        let cs_off = p * head_dim;
        for k in 0..quarter {
            let ang_r = (r as f64) * inv[k];
            let ang_c = (c as f64) * inv[k];
            let (sr, cr) = (ang_r.sin() as f32, ang_r.cos() as f32);
            let (sc, cc) = (ang_c.sin() as f32, ang_c.cos() as f32);
            cos_single[cs_off + k] = cr;
            cos_single[cs_off + half + k] = cr;
            sin_single[cs_off + k] = sr;
            sin_single[cs_off + half + k] = sr;
            cos_single[cs_off + quarter + k] = cc;
            cos_single[cs_off + half + quarter + k] = cc;
            sin_single[cs_off + quarter + k] = sc;
            sin_single[cs_off + half + quarter + k] = sc;
        }
    }
    let mut cos_out = Vec::with_capacity(t_grid * per_frame * head_dim);
    let mut sin_out = Vec::with_capacity(t_grid * per_frame * head_dim);
    for _ in 0..t_grid {
        cos_out.extend_from_slice(&cos_single);
        sin_out.extend_from_slice(&sin_single);
    }
    (cos_out, sin_out)
}

#[derive(Clone, Debug)]
pub struct VisualGridRun {
    pub is_video: bool,
    pub grid_thw: (usize, usize, usize),
}

/// Build per-token 3D `[T, H, W]` M-RoPE positions and `rope_pos_delta` (`end_pos - tokens.len()`),
/// matching HF `Qwen4ExpModel::get_rope_index` / `vision_ref.py::mrope_positions`.
/// Returns `(pos3, rope_pos_delta, vis_token_positions)`.
pub fn build_mrope_positions(
    tokens: &[u32],
    visuals: &[VisualGridRun],
    image_token_id: u32,
    video_token_id: u32,
    merge_size: usize,
) -> Result<(Vec<[i32; 3]>, i32, Vec<usize>), String> {
    let mut pos3 = vec![[0i32; 3]; tokens.len()];
    let mut vis_positions = Vec::new();
    let mut pos: i32 = 0;
    let mut i = 0usize;
    let mut v_idx = 0usize;
    let mut v_frame_left = 0usize;
    let mut cur_video_t = 0usize;
    let mut cur_video_hh = 0usize;
    let mut cur_video_ww = 0usize;

    while i < tokens.len() {
        let tok = tokens[i];
        if tok != image_token_id && tok != video_token_id {
            pos3[i] = [pos, pos, pos];
            pos += 1;
            i += 1;
            continue;
        }
        if tok == image_token_id {
            while v_idx < visuals.len() && visuals[v_idx].is_video && v_frame_left == 0 {
                return Err("image token encountered while expecting video run".into());
            }
            if v_idx >= visuals.len() {
                return Err("more image token runs than encoded images".into());
            }
            let vis = &visuals[v_idx];
            if vis.is_video {
                return Err("expected image grid, found video grid".into());
            }
            let (t_grid, gh, gw) = vis.grid_thw;
            let hh = gh / merge_size;
            let ww = gw / merge_size;
            let n = t_grid * hh * ww;
            if i + n > tokens.len() || tokens[i..i + n].iter().any(|&t| t != image_token_id) {
                return Err(format!("image run requires {n} consecutive image_pad tokens at idx {i}"));
            }
            let mut k = 0usize;
            for tg in 0..t_grid {
                for r in 0..hh {
                    for c in 0..ww {
                        pos3[i + k] = [pos + tg as i32, pos + r as i32, pos + c as i32];
                        vis_positions.push(i + k);
                        k += 1;
                    }
                }
            }
            pos += (hh.max(ww).max(t_grid)) as i32;
            i += n;
            v_idx += 1;
        } else {
            // Contiguous run for one timestamped frame of a video (`hh * ww` tokens per frame).
            if v_frame_left == 0 {
                if v_idx >= visuals.len() {
                    return Err("more video token runs than encoded videos".into());
                }
                let vis = &visuals[v_idx];
                if !vis.is_video {
                    return Err("expected video grid, found image grid".into());
                }
                cur_video_t = 0;
                v_frame_left = vis.grid_thw.0;
                cur_video_hh = vis.grid_thw.1 / merge_size;
                cur_video_ww = vis.grid_thw.2 / merge_size;
                v_idx += 1;
            }
            let n = cur_video_hh * cur_video_ww;
            if i + n > tokens.len() || tokens[i..i + n].iter().any(|&t| t != video_token_id) {
                return Err(format!(
                    "video frame {cur_video_t} requires {n} consecutive video_pad tokens at idx {i}"
                ));
            }
            let mut k = 0usize;
            for r in 0..cur_video_hh {
                for c in 0..cur_video_ww {
                    pos3[i + k] = [pos, pos + r as i32, pos + c as i32];
                    vis_positions.push(i + k);
                    k += 1;
                }
            }
            pos += cur_video_hh.max(cur_video_ww) as i32;
            i += n;
            cur_video_t += 1;
            v_frame_left -= 1;
        }
    }
    if v_frame_left != 0 || v_idx != visuals.len() {
        return Err(format!(
            "unconsumed visual grids at end of prompt (v_idx={v_idx}/{}, v_frame_left={v_frame_left})",
            visuals.len()
        ));
    }
    let rope_pos_delta = pos - (tokens.len() as i32);
    if vis_positions.len() > MAX_IMAGE_TOKENS_DEFAULT {
        return Err(format!(
            "visual tokens {} exceed limit {MAX_IMAGE_TOKENS_DEFAULT}",
            vis_positions.len()
        ));
    }
    Ok((pos3, rope_pos_delta, vis_positions))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_respects_unit_and_bounds() {
        assert_eq!(smart_resize(240, 320, 65_536, 3_686_400, 32).unwrap(), (256, 320));
        assert_eq!(smart_resize(64, 64, 65_536, 3_686_400, 32).unwrap(), (256, 256));
        let (h, w) = smart_resize(3000, 4000, 65_536, 3_686_400, 32).unwrap();
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!(h * w <= 3_686_400);
        assert!(smart_resize(1, 300, 65_536, 3_686_400, 32).is_err());
    }

    #[test]
    fn patch_rows_cols_and_pos_embed_interp_match_corners() {
        let rc = patch_rows_cols(4, 6, 2);
        assert_eq!(rc.len(), 24);
        assert_eq!(rc[0], (0, 0));
        assert_eq!(rc[1], (0, 1));
        assert_eq!(rc[2], (1, 0));
        assert_eq!(rc[3], (1, 1));
        assert_eq!(rc[4], (0, 2));

        // 2x2 table [0, 1; 2, 3], D=1 -> corners stay exact under align_corners=true.
        let tbl = vec![0.0f32, 1.0, 2.0, 3.0];
        let interp = pos_embed_interp(&tbl, 2, 1, 1, 4, 4, 2);
        assert_eq!(interp.len(), 16);
        assert!((interp[0] - 0.0).abs() < 1e-6);
        assert!((interp[5] - 1.0).abs() < 1e-6); // block (0,1), (0,1) -> row 0, col 3
        assert!((interp[10] - 2.0).abs() < 1e-6); // block (1,0), (1,0) -> row 3, col 0
        assert!((interp[15] - 3.0).abs() < 1e-6); // row 3, col 3
    }

    #[test]
    fn mrope_positions_match_image_and_video_layout() {
        // 1 image of grid (1, 4, 6) -> hh=2, ww=3 => 6 tokens, max(2,3)=3 pos advance.
        let mut toks = vec![10u32, 11, 248053];
        toks.extend(std::iter::repeat_n(248056u32, 6));
        toks.extend_from_slice(&[248054, 12]);
        let visuals = vec![VisualGridRun {
            is_video: false,
            grid_thw: (1, 4, 6),
        }];
        let (pos3, delta, vpos) = build_mrope_positions(&toks, &visuals, 248056, 248057, 2).unwrap();
        assert_eq!(vpos, vec![3, 4, 5, 6, 7, 8]);
        assert_eq!(pos3[0..3], [[0, 0, 0], [1, 1, 1], [2, 2, 2]]);
        assert_eq!(pos3[3], [3, 3, 3]); // r=0, c=0
        assert_eq!(pos3[5], [3, 3, 5]); // r=0, c=2
        assert_eq!(pos3[6], [3, 4, 3]); // r=1, c=0
        assert_eq!(pos3[8], [3, 4, 5]); // r=1, c=2
        assert_eq!(pos3[9], [6, 6, 6]); // vision_end starts at 3 + max(2,3) = 6
        assert_eq!(pos3[10], [7, 7, 7]);
        assert_eq!(delta, 8 - 11); // end=8, len=11 -> delta=-3

        // 2-frame video (T_grid=2, gh=4, gw=4) -> two separate frames of 4 tokens each separated by timestamp tokens
        let vtoks = vec![
            1, 248053, 248057, 248057, 248057, 248057, 248054, 2, 248053, 248057, 248057, 248057,
            248057, 248054, 3,
        ];
        let vvis = vec![VisualGridRun {
            is_video: true,
            grid_thw: (2, 4, 4),
        }];
        let (vp3, vdelta, vvpos) = build_mrope_positions(&vtoks, &vvis, 248056, 248057, 2).unwrap();
        assert_eq!(vvpos, vec![2, 3, 4, 5, 9, 10, 11, 12]);
        assert_eq!(vp3[2..6], [[2, 2, 2], [2, 2, 3], [2, 3, 2], [2, 3, 3]]);
        assert_eq!(vp3[6..9], [[4, 4, 4], [5, 5, 5], [6, 6, 6]]);
        assert_eq!(vp3[9..13], [[7, 7, 7], [7, 7, 8], [7, 8, 7], [7, 8, 8]]);
        assert_eq!(vp3[14], [10, 10, 10]);
        assert_eq!(vdelta, 11 - 15);
    }

    #[test]
    fn rejects_remote_http_image_urls() {
        assert!(decode_image_url("https://example.com/test.png", 1024 * 1024).is_err());
        assert!(decode_image_url("http://127.0.0.1/a.png", 1024 * 1024).is_err());
    }
}
