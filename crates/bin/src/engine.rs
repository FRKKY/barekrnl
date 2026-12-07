use barekrnl_amd::quant_backend::{DenseLinearWeight, TileDenseWeight};
use barekrnl_amd::{HipDevBuf, HipRuntime};
use barekrnl_core::cpu_oracle::{
    LayerStats, apply_rope_f32, attention_query_f32, ffn_act_mul_f32, rms_norm_f32, summarize_layer,
};
use barekrnl_core::formats::repack::UmaWeightMatrix;
use barekrnl_core::formats::{LoadedModel, load_model};
use barekrnl_core::ir::{FfnActivation, FfnKind, LayerMixerKind};
use barekrnl_core::mem::kv_pool::{KV_PAGE_TOKENS, PagedKvPool};
use barekrnl_core::mem::radix::SparseRadixCache;
use barekrnl_core::mem::uma::ScratchArena;
use barekrnl_core::recipe::RecipeBook;
use barekrnl_core::traits::{Drafter, ExecCtx, HiddenTapBuffer, KvDTypePolicy, QuantFormat, QuantMatrix, UnifiedBuffer};
use barekrnl_decode::spec::drafters::{DFlashDrafter, MtpDrafter, NgramDrafter};
use barekrnl_decode::{
    AdaptiveSpecController, ChatMessage, ChatTemplateEngine, GrammarEngine, SamplingParams,
    Tokenizer, canonical_sample, leviathan_verify_proposal,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub struct LoadedRuntimeModel {
    pub model_id: String,
    pub path: PathBuf,
    pub loaded: LoadedModel,
    pub tokenizer: Tokenizer,
    pub templates: ChatTemplateEngine,
    pub grammar_engine: Option<GrammarEngine>,
    pub hip: Option<Arc<HipRuntime>>,
    pub gpu_weights: HashMap<String, Arc<HipDevBuf>>,
    pub scratch_x_uma: Option<Mutex<barekrnl_core::mem::uma::UmaSlab>>,
    pub scratch_out_uma: Option<Mutex<barekrnl_core::mem::uma::UmaSlab>>,
    pub slot_stride_bytes: usize,
}

impl LoadedRuntimeModel {
    fn find_weight(&self, layer: usize, gguf_suffix: &str, hf_suffix: &str) -> Option<&Arc<UmaWeightMatrix>> {
        let g = format!("blk.{layer}.{gguf_suffix}");
        if let Some(m) = self.loaded.matrices.get(&g) {
            return Some(m);
        }
        let h = format!("model.layers.{layer}.{hf_suffix}");
        self.loaded.matrices.get(&h)
    }

    fn find_global(&self, gguf_name: &str, hf_name: &str) -> Option<&Arc<UmaWeightMatrix>> {
        self.loaded
            .matrices
            .get(gguf_name)
            .or_else(|| self.loaded.matrices.get(hf_name))
    }

    /// Matvec using GPU HIP kernels over pre-allocated mapped UMA scratch buffers (zero hipMalloc/hipMemcpy per layer).
    fn matvec_linear(&self, w: &Arc<UmaWeightMatrix>, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        if let (Some(hip), Some(gpu_w), Some(x_mx), Some(o_mx)) = (
            &self.hip,
            self.gpu_weights.get(w.name()),
            &self.scratch_x_uma,
            &self.scratch_out_uma,
        ) {
            let (rows, cols) = w.shape();
            let x_slab = x_mx.lock().unwrap();
            let o_slab = o_mx.lock().unwrap();
            if cols * 4 <= x_slab.len() && rows * 4 <= o_slab.len() {
                unsafe {
                    std::ptr::copy_nonoverlapping(x.as_ptr(), x_slab.host_ptr() as *mut f32, cols);
                }
                let x_dev = x_slab.dev_ptr();
                let o_dev = o_slab.dev_ptr();
                let _ = (&*x_slab, &*o_slab);
                hip.launch_gemv_m1(
                    w.format(),
                    gpu_w.ptr,
                    x_dev,
                    o_dev,
                    rows as i32,
                    cols as i32,
                    hip.stream,
                )?;
                hip.sync_stream_fast()?;
                unsafe {
                    std::ptr::copy_nonoverlapping(o_slab.host_ptr() as *const f32, out.as_mut_ptr(), rows);
                }
                return Ok(());
            }
        }
        let ctx = ExecCtx {
            stream_handle: 0,
            strict_determinism: true,
            batch_tokens: 1,
            seq_len_hint: 1,
        };
        w.gemv_m1(&ctx, x, out)
    }

    /// Batched linear projection across `m_toks` rows using `TileDenseWeight::gemm_m` (`tile_loaders.hsaco`)
    /// for supported quantized/dense formats (`Q4_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `FP8`) when `m_toks >= 2`,
    /// falling back cleanly per-row to `matvec_linear` otherwise.
    pub fn matvec_batch(
        &self,
        w: &Arc<UmaWeightMatrix>,
        x_batch: &[f32],
        out_batch: &mut [f32],
        m_toks: usize,
    ) -> Result<(), String> {
        if m_toks == 0 {
            return Ok(());
        }
        let (rows, cols) = w.shape();
        if x_batch.len() < m_toks * cols {
            return Err(format!(
                "matvec_batch x_batch len {} < {}",
                x_batch.len(),
                m_toks * cols
            ));
        }
        if out_batch.len() < m_toks * rows {
            return Err(format!(
                "matvec_batch out_batch len {} < {}",
                out_batch.len(),
                m_toks * rows
            ));
        }
        if m_toks == 1 {
            return self.matvec_linear(w, &x_batch[..cols], &mut out_batch[..rows]);
        }

        if let (Some(hip), Some(gpu_w), Some(x_mx), Some(o_mx), Ok(row_stride_bytes)) = (
            &self.hip,
            self.gpu_weights.get(w.name()),
            &self.scratch_x_uma,
            &self.scratch_out_uma,
            TileDenseWeight::row_bytes_for(w.format(), cols),
        ) {
            let x_slab = x_mx.lock().unwrap();
            let o_slab = o_mx.lock().unwrap();
            let max_m_x = x_slab.len().checked_div(cols * 4).unwrap_or(0);
            let max_m_o = o_slab.len().checked_div(rows * 4).unwrap_or(0);
            let chunk_cap = max_m_x.min(max_m_o).min(8);
            if chunk_cap >= 2 {
                let tile_w = TileDenseWeight {
                    data: gpu_w.clone(),
                    format: w.format(),
                    in_dim: cols,
                    out_dim: rows,
                    row_stride_bytes,
                };
                let x_dev = x_slab.dev_ptr();
                let o_dev = o_slab.dev_ptr();
                let mut offset = 0usize;
                while offset < m_toks {
                    let chunk = (m_toks - offset).min(chunk_cap);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            x_batch[offset * cols..].as_ptr(),
                            x_slab.host_ptr() as *mut f32,
                            chunk * cols,
                        );
                    }
                    tile_w.gemm_m(hip, x_dev, o_dev, chunk, hip.stream)?;
                    hip.sync_stream_fast()?;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            o_slab.host_ptr() as *const f32,
                            out_batch[offset * rows..].as_mut_ptr(),
                            chunk * rows,
                        );
                    }
                    offset += chunk;
                }
                return Ok(());
            }
        }

        for m in 0..m_toks {
            self.matvec_linear(
                w,
                &x_batch[m * cols..(m + 1) * cols],
                &mut out_batch[m * rows..(m + 1) * rows],
            )?;
        }
        Ok(())
    }

    /// Pipelined Q/K/V matvec on GPU with a single stream sync across 3 independent weights sharing input x.
    #[allow(clippy::too_many_arguments)]
    fn matvec_triple(
        &self,
        w1: &Arc<UmaWeightMatrix>,
        w2: &Arc<UmaWeightMatrix>,
        w3: &Arc<UmaWeightMatrix>,
        x: &[f32],
        out1: &mut [f32],
        out2: &mut [f32],
        out3: &mut [f32],
    ) -> Result<(), String> {
        if let (
            Some(hip),
            Some(gw1),
            Some(gw2),
            Some(gw3),
            Some(x_mx),
            Some(o_mx),
        ) = (
            &self.hip,
            self.gpu_weights.get(w1.name()),
            self.gpu_weights.get(w2.name()),
            self.gpu_weights.get(w3.name()),
            &self.scratch_x_uma,
            &self.scratch_out_uma,
        ) {
            let (r1, c1) = w1.shape();
            let (r2, c2) = w2.shape();
            let (r3, c3) = w3.shape();
            let max_c = c1.max(c2).max(c3);
            let max_r = r1.max(r2).max(r3);
            let stride = self.slot_stride_bytes;
            let x_slab = x_mx.lock().unwrap();
            let o_slab = o_mx.lock().unwrap();
            if max_c * 4 <= x_slab.len() && max_r * 4 <= stride && stride * 3 <= o_slab.len() {
                unsafe {
                    std::ptr::copy_nonoverlapping(x.as_ptr(), x_slab.host_ptr() as *mut f32, max_c);
                }
                let x_dev = x_slab.dev_ptr();
                let o0_dev = o_slab.dev_ptr();
                let o1_dev = o0_dev + stride as u64;
                let o2_dev = o0_dev + (stride * 2) as u64;
                hip.launch_gemv_m1(w1.format(), gw1.ptr, x_dev, o0_dev, r1 as i32, c1 as i32, hip.stream)?;
                hip.launch_gemv_m1(w2.format(), gw2.ptr, x_dev, o1_dev, r2 as i32, c2 as i32, hip.stream)?;
                hip.launch_gemv_m1(w3.format(), gw3.ptr, x_dev, o2_dev, r3 as i32, c3 as i32, hip.stream)?;
                hip.sync_stream_fast()?;
                unsafe {
                    let base = o_slab.host_ptr();
                    std::ptr::copy_nonoverlapping(base as *const f32, out1.as_mut_ptr(), r1);
                    std::ptr::copy_nonoverlapping(base.add(stride) as *const f32, out2.as_mut_ptr(), r2);
                    std::ptr::copy_nonoverlapping(base.add(stride * 2) as *const f32, out3.as_mut_ptr(), r3);
                }
                return Ok(());
            }
        }
        self.matvec_linear(w1, x, out1)?;
        self.matvec_linear(w2, x, out2)?;
        self.matvec_linear(w3, x, out3)
    }

    /// Pipelined Gate -> Up -> SwiGLU -> Down on GPU with a single stream sync per MLP block.
    fn mlp_swiglu_linear(
        &self,
        wg: &Arc<UmaWeightMatrix>,
        wu: &Arc<UmaWeightMatrix>,
        wd: &Arc<UmaWeightMatrix>,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let (inter, cols) = wg.shape();
        let (out_rows, down_cols) = wd.shape();
        if let (
            Some(hip),
            Some(gg),
            Some(gu),
            Some(gd),
            Some(x_mx),
            Some(o_mx),
        ) = (
            &self.hip,
            self.gpu_weights.get(wg.name()),
            self.gpu_weights.get(wu.name()),
            self.gpu_weights.get(wd.name()),
            &self.scratch_x_uma,
            &self.scratch_out_uma,
        ) {
            let stride = self.slot_stride_bytes;
            let x_slab = x_mx.lock().unwrap();
            let o_slab = o_mx.lock().unwrap();
            if cols * 4 <= x_slab.len() && inter * 4 <= stride && out_rows * 4 <= stride && stride * 3 <= o_slab.len() && down_cols == inter {
                unsafe {
                    std::ptr::copy_nonoverlapping(x.as_ptr(), x_slab.host_ptr() as *mut f32, cols);
                }
                let x_dev = x_slab.dev_ptr();
                let s0_dev = o_slab.dev_ptr();
                let s1_dev = s0_dev + stride as u64;
                let s2_dev = s0_dev + (stride * 2) as u64;
                hip.launch_gemv_m1(wg.format(), gg.ptr, x_dev, s0_dev, inter as i32, cols as i32, hip.stream)?;
                hip.launch_gemv_m1(wu.format(), gu.ptr, x_dev, s1_dev, inter as i32, cols as i32, hip.stream)?;
                hip.launch_swiglu_f32(s0_dev, s1_dev, s2_dev, inter as i32, hip.stream)?;
                hip.launch_gemv_m1(wd.format(), gd.ptr, s2_dev, s0_dev, out_rows as i32, down_cols as i32, hip.stream)?;
                hip.sync_stream_fast()?;
                unsafe {
                    std::ptr::copy_nonoverlapping(o_slab.host_ptr() as *const f32, out.as_mut_ptr(), out_rows);
                }
                return Ok(());
            }
        }
        let mut g = vec![0.0f32; inter];
        let mut u = vec![0.0f32; inter];
        let mut mid = vec![0.0f32; inter];
        self.matvec_linear(wg, x, &mut g)?;
        self.matvec_linear(wu, x, &mut u)?;
        ffn_act_mul_f32(&g, &u, FfnActivation::SwiGlu, &mut mid);
        self.matvec_linear(wd, &mid, out)
    }
}

pub type LayerKvPair = (Vec<Vec<f32>>, Vec<Vec<f32>>);

pub struct ModelKvSession {
    pub kv_layers: Vec<LayerKvPair>,
    pub pos: usize,
}

impl ModelKvSession {
    pub fn new(num_layers: usize) -> Self {
        Self {
            kv_layers: vec![(Vec::new(), Vec::new()); num_layers],
            pos: 0,
        }
    }
}

pub struct InferenceEngine {
    pub model: RwEngineState,
    pub kv_pool: Mutex<PagedKvPool>,
    pub radix: Mutex<SparseRadixCache>,
    pub spec_ctrl: Mutex<AdaptiveSpecController>,
    pub scratch: Mutex<ScratchArena>,
    pub total_requests: Mutex<u64>,
    pub total_tokens: Mutex<u64>,
}

pub struct RwEngineState {
    inner: Mutex<Arc<LoadedRuntimeModel>>,
}

impl RwEngineState {
    pub fn current(&self) -> Arc<LoadedRuntimeModel> {
        self.inner.lock().unwrap().clone()
    }
    pub fn swap(&self, next: Arc<LoadedRuntimeModel>) {
        *self.inner.lock().unwrap() = next;
    }
}

#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_sequences: Vec<String>,
    pub enable_thinking: bool,
    pub json_schema: Option<serde_json::Value>,
    pub logprobs: bool,
    pub top_logprobs: usize,
    pub dump_layer_stats: bool,
    pub spec_kind: Option<String>,
}

#[derive(Debug, Clone)]
pub struct GeneratedToken {
    pub token_id: u32,
    pub bytes: Vec<u8>,
    pub logprob: f32,
    pub top_logprobs: Vec<(u32, f32)>,
}

#[derive(Debug, Clone)]
pub struct GenerationOutput {
    pub tokens: Vec<GeneratedToken>,
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub decode_tok_s: f64,
    pub spec_proposed: usize,
    pub spec_accepted: usize,
    pub layer_stats: Vec<LayerStats>,
    pub finish_reason: String,
}

impl InferenceEngine {
    pub fn load(
        model_path: &Path,
        model_id: Option<String>,
        use_hip: bool,
        kv_policy: KvDTypePolicy,
        enable_grammar: bool,
    ) -> Result<Arc<Self>, String> {
        let rt_model = Self::build_runtime_model(model_path, model_id, use_hip, enable_grammar)?;
        let cfg = &rt_model.loaded.plan.config;
        let kv_pool = PagedKvPool::new(2048, cfg.num_key_value_heads.max(1), cfg.head_dim.max(1), kv_policy);
        let scratch = ScratchArena::new(64 * 1024 * 1024)?;

        Ok(Arc::new(Self {
            model: RwEngineState {
                inner: Mutex::new(Arc::new(rt_model)),
            },
            kv_pool: Mutex::new(kv_pool),
            radix: Mutex::new(SparseRadixCache::new()),
            spec_ctrl: Mutex::new(AdaptiveSpecController::new(6)),
            scratch: Mutex::new(scratch),
            total_requests: Mutex::new(0),
            total_tokens: Mutex::new(0),
        }))
    }

    fn build_runtime_model(
        model_path: &Path,
        model_id: Option<String>,
        use_hip: bool,
        enable_grammar: bool,
    ) -> Result<LoadedRuntimeModel, String> {
        let book = RecipeBook::load_embedded();
        let hip = if use_hip { HipRuntime::init(None).ok() } else { None };
        let fp8_uz = hip.as_ref().map(|h| h.isa.fp8_is_uz).unwrap_or(false);
        let loaded = load_model(model_path, &book, fp8_uz)?;

        let mut gguf_chat_tmpl: Option<String> = None;
        let tokenizer = if model_path.is_file() {
            let gguf = barekrnl_core::formats::gguf::GgufFile::open(model_path)?;
            gguf_chat_tmpl = gguf
                .metadata
                .get("tokenizer.chat_template")
                .and_then(|v| v.as_str())
                .map(String::from);
            Tokenizer::from_gguf(&gguf)?
        } else if model_path.join("tokenizer.json").exists() {
            Tokenizer::from_hf_tokenizer_json(&model_path.join("tokenizer.json"))?
        } else {
            Tokenizer::from_synthetic_vocab(loaded.plan.config.vocab_size)
        };

        let templates = if model_path.is_dir() {
            ChatTemplateEngine::from_model_dir(model_path)?
        } else {
            ChatTemplateEngine::from_raw(
                gguf_chat_tmpl.as_deref(),
                "<|endoftext|>".into(),
                "<|im_end|>".into(),
            )?
        };

        let grammar_engine = if enable_grammar {
            GrammarEngine::from_tokenizer(&tokenizer).ok()
        } else {
            None
        };

        // Upload supported linear weights into HipDevBuf when GPU is active and size fits <= 4 GiB
        let mut gpu_weights = HashMap::new();
        if let Some(ref h) = hip {
            if loaded.slab.len() <= 4 * 1024 * 1024 * 1024 {
                for (name, mat) in &loaded.matrices {
                    if matches!(
                        mat.format(),
                        QuantFormat::Q4_K | QuantFormat::Q6_K | QuantFormat::Q8_0 | QuantFormat::F16 | QuantFormat::BF16 | QuantFormat::F32 | QuantFormat::MXFP4 | QuantFormat::FP8E4M3FN | QuantFormat::FP8E4M3FNUZ
                    ) && mat.byte_len() >= 256
                    {
                        if let Ok(db) = HipDevBuf::alloc(h.api.clone(), mat.byte_len()) {
                            if db.upload(mat.as_bytes()).is_ok() {
                                gpu_weights.insert(name.clone(), Arc::new(db));
                            }
                        }
                    }
                }
            }
        }

        let id = model_id.unwrap_or_else(|| {
            model_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("barekrnl-model")
                .to_string()
        });

        let max_dim = loaded
            .plan
            .config
            .vocab_size
            .max(loaded.plan.config.intermediate_size)
            .max(loaded.plan.config.hidden_size)
            .max(4096);
        let slot_stride_bytes = (max_dim * 4).div_ceil(256) * 256;
        let (scratch_x_uma, scratch_out_uma) = if let Some(ref h) = hip {
            (
                h.alloc_mapped_uma_slab(slot_stride_bytes * 8).ok().map(Mutex::new),
                h.alloc_mapped_uma_slab(slot_stride_bytes * 8).ok().map(Mutex::new),
            )
        } else {
            (None, None)
        };

        Ok(LoadedRuntimeModel {
            model_id: id,
            path: model_path.to_path_buf(),
            loaded,
            tokenizer,
            templates,
            grammar_engine,
            hip,
            gpu_weights,
            scratch_x_uma,
            scratch_out_uma,
            slot_stride_bytes,
        })
    }

    pub fn hot_swap(&self, model_path: &Path, model_id: Option<String>, use_hip: bool) -> Result<String, String> {
        let next = Self::build_runtime_model(model_path, model_id, use_hip, true)?;
        let id = next.model_id.clone();
        self.model.swap(Arc::new(next));
        if let Ok(mut rx) = self.radix.lock() {
            *rx = SparseRadixCache::new();
        }
        Ok(id)
    }

    pub fn render_prompt(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
        enable_thinking: bool,
    ) -> Result<Vec<u32>, String> {
        let m = self.model.current();
        let text = m.templates.render(messages, tools, true, enable_thinking)?;
        Ok(m.tokenizer.encode(&text, m.loaded.plan.config.bos_token_id.is_some()))
    }

    /// Forward one token through the loaded GGUF/SafeTensors transformer (GPU-accelerated or CPU).
    pub fn forward_token_loaded(
        &self,
        m: &LoadedRuntimeModel,
        token: u32,
        pos: usize,
        sess: &mut ModelKvSession,
        mut layer_stats: Option<&mut Vec<LayerStats>>,
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>), String> {
        let cfg = &m.loaded.plan.config;
        let h = cfg.hidden_size;
        let emb_w = m
            .find_global("token_embd.weight", "model.embed_tokens.weight")
            .ok_or("missing token embedding matrix")?;
        let tok_idx = (token as usize).min(emb_w.shape().0.saturating_sub(1));
        let mut x = vec![0.0f32; h];
        emb_w.dequant_row(tok_idx, &mut x)?;

        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let group_size = (cfg.num_attention_heads / cfg.num_key_value_heads.max(1)).max(1);
        let mut taps = Vec::with_capacity(m.loaded.plan.layers.len());

        for (l_idx, lplan) in m.loaded.plan.layers.iter().enumerate() {
            let norm1_w = m
                .find_weight(l_idx, "attn_norm.weight", "input_layernorm.weight")
                .ok_or_else(|| format!("missing layer {l_idx} attn_norm"))?;
            let mut w1 = vec![0.0f32; h];
            norm1_w.dequant_row(0, &mut w1)?;
            let mut xn = vec![0.0f32; h];
            rms_norm_f32(&x, &w1, cfg.rms_norm_eps, lplan.norm_kind, &mut xn);

            let wq = m
                .find_weight(l_idx, "attn_q.weight", "self_attn.q_proj.weight")
                .ok_or_else(|| format!("missing layer {l_idx} wq"))?;
            let wk = m
                .find_weight(l_idx, "attn_k.weight", "self_attn.k_proj.weight")
                .ok_or_else(|| format!("missing layer {l_idx} wk"))?;
            let wv = m
                .find_weight(l_idx, "attn_v.weight", "self_attn.v_proj.weight")
                .ok_or_else(|| format!("missing layer {l_idx} wv"))?;
            let wo = m
                .find_weight(l_idx, "attn_output.weight", "self_attn.o_proj.weight")
                .ok_or_else(|| format!("missing layer {l_idx} wo"))?;

            let mut q = vec![0.0f32; wq.shape().0];
            let mut k = vec![0.0f32; wk.shape().0];
            let mut v = vec![0.0f32; wv.shape().0];
            m.matvec_triple(wq, wk, wv, &xn, &mut q, &mut k, &mut v)?;

            if lplan.qk_norm {
                if let Some(qn_w) = m.find_weight(l_idx, "attn_q_norm.weight", "self_attn.q_norm.weight") {
                    let mut nw = vec![0.0f32; cfg.head_dim];
                    qn_w.dequant_row(0, &mut nw)?;
                    for head in 0..cfg.num_attention_heads {
                        let hs = &mut q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                        let tmp = hs.to_vec();
                        rms_norm_f32(&tmp, &nw, cfg.rms_norm_eps, lplan.norm_kind, hs);
                    }
                }
                if let Some(kn_w) = m.find_weight(l_idx, "attn_k_norm.weight", "self_attn.k_norm.weight") {
                    let mut nw = vec![0.0f32; cfg.head_dim];
                    kn_w.dequant_row(0, &mut nw)?;
                    for head in 0..cfg.num_key_value_heads {
                        let hs = &mut k[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                        let tmp = hs.to_vec();
                        rms_norm_f32(&tmp, &nw, cfg.rms_norm_eps, lplan.norm_kind, hs);
                    }
                }
            }

            for head in 0..cfg.num_attention_heads {
                apply_rope_f32(&mut q[head * cfg.head_dim..(head + 1) * cfg.head_dim], pos, &lplan.rope);
            }
            for head in 0..cfg.num_key_value_heads {
                apply_rope_f32(&mut k[head * cfg.head_dim..(head + 1) * cfg.head_dim], pos, &lplan.rope);
            }

            sess.kv_layers[l_idx].0.push(k);
            sess.kv_layers[l_idx].1.push(v);

            let total_len = sess.kv_layers[l_idx].0.len();
            let min_t = match lplan.mixer {
                LayerMixerKind::SlidingGqa { window } => total_len.saturating_sub(window),
                _ => 0,
            };
            let mask: Vec<bool> = (0..total_len).map(|t| t >= min_t).collect();
            let mut attn_out = vec![0.0f32; q_dim.min(q.len())];
            for head in 0..cfg.num_attention_heads {
                let kvh = head / group_size;
                let qh = &q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                let ks: Vec<&[f32]> = sess.kv_layers[l_idx]
                    .0
                    .iter()
                    .map(|row| &row[kvh * cfg.head_dim..(kvh + 1) * cfg.head_dim])
                    .collect();
                let vs: Vec<&[f32]> = sess.kv_layers[l_idx]
                    .1
                    .iter()
                    .map(|row| &row[kvh * cfg.head_dim..(kvh + 1) * cfg.head_dim])
                    .collect();
                attention_query_f32(
                    qh,
                    &ks,
                    &vs,
                    &mask,
                    lplan.attn_softcap,
                    None,
                    &mut attn_out[head * cfg.head_dim..(head + 1) * cfg.head_dim],
                );
            }

            let mut o_proj = vec![0.0f32; h];
            m.matvec_linear(wo, &attn_out[..wo.shape().1], &mut o_proj)?;
            for i in 0..h {
                x[i] += o_proj[i];
            }

            let norm2_w = m
                .find_weight(l_idx, "ffn_norm.weight", "post_attention_layernorm.weight")
                .ok_or_else(|| format!("missing layer {l_idx} ffn_norm"))?;
            let mut w2 = vec![0.0f32; h];
            norm2_w.dequant_row(0, &mut w2)?;
            let mut xn2 = vec![0.0f32; h];
            rms_norm_f32(&x, &w2, cfg.rms_norm_eps, lplan.norm_kind, &mut xn2);

            let mut ffn_out = vec![0.0f32; h];
            let act = match &lplan.ffn {
                FfnKind::Dense { act, .. } => *act,
                FfnKind::Moe { .. } => FfnActivation::SwiGlu,
            };
            if let (Some(wg), Some(wu), Some(wd)) = (
                m.find_weight(l_idx, "ffn_gate.weight", "mlp.gate_proj.weight"),
                m.find_weight(l_idx, "ffn_up.weight", "mlp.up_proj.weight"),
                m.find_weight(l_idx, "ffn_down.weight", "mlp.down_proj.weight"),
            ) {
                if act == FfnActivation::SwiGlu {
                    m.mlp_swiglu_linear(wg, wu, wd, &xn2, &mut ffn_out)?;
                } else {
                    let inter = wg.shape().0;
                    let mut g = vec![0.0f32; inter];
                    let mut u = vec![0.0f32; inter];
                    let mut mid = vec![0.0f32; inter];
                    m.matvec_linear(wg, &xn2, &mut g)?;
                    m.matvec_linear(wu, &xn2, &mut u)?;
                    ffn_act_mul_f32(&g, &u, act, &mut mid);
                    m.matvec_linear(wd, &mid, &mut ffn_out)?;
                }
            }
            for i in 0..h {
                x[i] += ffn_out[i];
            }
            if let Some(ref mut stats) = layer_stats {
                stats.push(summarize_layer(l_idx, "layer_out", &x));
            }
            taps.push(x.clone());
        }

        let out_norm = m
            .find_global("output_norm.weight", "model.norm.weight")
            .ok_or("missing output_norm.weight")?;
        let mut ow = vec![0.0f32; h];
        out_norm.dequant_row(0, &mut ow)?;
        let mut x_final = vec![0.0f32; h];
        rms_norm_f32(&x, &ow, cfg.rms_norm_eps, barekrnl_core::ir::NormKind::RmsNorm, &mut x_final);

        let lm_head = m
            .find_global("output.weight", "lm_head.weight")
            .unwrap_or(emb_w);
        let mut logits = vec![0.0f32; lm_head.shape().0];
        m.matvec_linear(lm_head, &x_final, &mut logits)?;
        if let Some(cap) = m.loaded.plan.final_softcap {
            for l in &mut logits {
                *l = cap * (*l / cap).tanh();
            }
        }
        let _ = kv_dim;
        Ok((logits, taps))
    }

    /// Batched forward over `tokens.len()` tokens sharing weight reads via `matvec_batch`.
    /// When `prefill_single` is true, all tokens belong sequentially to `sessions[0]` (`pos .. pos + m`)
    /// and only the final token's logits are computed when `need_last_logits_only` is true.
    pub fn forward_batch_tokens(
        &self,
        m: &LoadedRuntimeModel,
        tokens: &[u32],
        sessions: &mut [&mut ModelKvSession],
        prefill_single: bool,
        need_last_logits_only: bool,
    ) -> Result<Vec<Vec<f32>>, String> {
        let m_toks = tokens.len();
        if m_toks == 0 {
            return Ok(Vec::new());
        }
        if !prefill_single && sessions.len() != m_toks {
            return Err(format!(
                "forward_batch_tokens cohort count {} != tokens {}",
                sessions.len(),
                m_toks
            ));
        }
        if prefill_single && sessions.is_empty() {
            return Err("forward_batch_tokens prefill requires 1 session".into());
        }

        let cfg = &m.loaded.plan.config;
        let h = cfg.hidden_size;
        let emb_w = m
            .find_global("token_embd.weight", "model.embed_tokens.weight")
            .ok_or("missing token embedding matrix")?;
        let mut x_batch = vec![0.0f32; m_toks * h];
        for (b, &tok) in tokens.iter().enumerate() {
            let tok_idx = (tok as usize).min(emb_w.shape().0.saturating_sub(1));
            emb_w.dequant_row(tok_idx, &mut x_batch[b * h..(b + 1) * h])?;
        }

        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let group_size = (cfg.num_attention_heads / cfg.num_key_value_heads.max(1)).max(1);
        let base_pos = sessions[0].pos;

        for (l_idx, lplan) in m.loaded.plan.layers.iter().enumerate() {
            let norm1_w = m
                .find_weight(l_idx, "attn_norm.weight", "input_layernorm.weight")
                .ok_or_else(|| format!("missing layer {l_idx} attn_norm"))?;
            let mut w1 = vec![0.0f32; h];
            norm1_w.dequant_row(0, &mut w1)?;
            let mut xn_batch = vec![0.0f32; m_toks * h];
            for b in 0..m_toks {
                rms_norm_f32(
                    &x_batch[b * h..(b + 1) * h],
                    &w1,
                    cfg.rms_norm_eps,
                    lplan.norm_kind,
                    &mut xn_batch[b * h..(b + 1) * h],
                );
            }

            let wq = m
                .find_weight(l_idx, "attn_q.weight", "self_attn.q_proj.weight")
                .ok_or_else(|| format!("missing layer {l_idx} wq"))?;
            let wk = m
                .find_weight(l_idx, "attn_k.weight", "self_attn.k_proj.weight")
                .ok_or_else(|| format!("missing layer {l_idx} wk"))?;
            let wv = m
                .find_weight(l_idx, "attn_v.weight", "self_attn.v_proj.weight")
                .ok_or_else(|| format!("missing layer {l_idx} wv"))?;
            let wo = m
                .find_weight(l_idx, "attn_output.weight", "self_attn.o_proj.weight")
                .ok_or_else(|| format!("missing layer {l_idx} wo"))?;

            let q_rows = wq.shape().0;
            let k_rows = wk.shape().0;
            let v_rows = wv.shape().0;
            let mut q_batch = vec![0.0f32; m_toks * q_rows];
            let mut k_batch = vec![0.0f32; m_toks * k_rows];
            let mut v_batch = vec![0.0f32; m_toks * v_rows];
            m.matvec_batch(wq, &xn_batch, &mut q_batch, m_toks)?;
            m.matvec_batch(wk, &xn_batch, &mut k_batch, m_toks)?;
            m.matvec_batch(wv, &xn_batch, &mut v_batch, m_toks)?;

            let q_norm_w = if lplan.qk_norm {
                if let Some(qn_w) = m.find_weight(l_idx, "attn_q_norm.weight", "self_attn.q_norm.weight") {
                    let mut nw = vec![0.0f32; cfg.head_dim];
                    qn_w.dequant_row(0, &mut nw)?;
                    Some(nw)
                } else {
                    None
                }
            } else {
                None
            };
            let k_norm_w = if lplan.qk_norm {
                if let Some(kn_w) = m.find_weight(l_idx, "attn_k_norm.weight", "self_attn.k_norm.weight") {
                    let mut nw = vec![0.0f32; cfg.head_dim];
                    kn_w.dequant_row(0, &mut nw)?;
                    Some(nw)
                } else {
                    None
                }
            } else {
                None
            };

            let o_in_cols = wo.shape().1;
            let mut attn_batch = vec![0.0f32; m_toks * o_in_cols];
            for b in 0..m_toks {
                let q = &mut q_batch[b * q_rows..(b + 1) * q_rows];
                let k = &mut k_batch[b * k_rows..(b + 1) * k_rows];
                let v = &v_batch[b * v_rows..(b + 1) * v_rows];

                if let Some(ref nw) = q_norm_w {
                    for head in 0..cfg.num_attention_heads {
                        let hs = &mut q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                        let tmp = hs.to_vec();
                        rms_norm_f32(&tmp, nw, cfg.rms_norm_eps, lplan.norm_kind, hs);
                    }
                }
                if let Some(ref nw) = k_norm_w {
                    for head in 0..cfg.num_key_value_heads {
                        let hs = &mut k[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                        let tmp = hs.to_vec();
                        rms_norm_f32(&tmp, nw, cfg.rms_norm_eps, lplan.norm_kind, hs);
                    }
                }

                let sess = if prefill_single { &mut *sessions[0] } else { &mut *sessions[b] };
                let pos_b = if prefill_single { base_pos + b } else { sess.pos };
                for head in 0..cfg.num_attention_heads {
                    apply_rope_f32(&mut q[head * cfg.head_dim..(head + 1) * cfg.head_dim], pos_b, &lplan.rope);
                }
                for head in 0..cfg.num_key_value_heads {
                    apply_rope_f32(&mut k[head * cfg.head_dim..(head + 1) * cfg.head_dim], pos_b, &lplan.rope);
                }

                sess.kv_layers[l_idx].0.push(k.to_vec());
                sess.kv_layers[l_idx].1.push(v.to_vec());

                let total_len = sess.kv_layers[l_idx].0.len();
                let min_t = match lplan.mixer {
                    LayerMixerKind::SlidingGqa { window } => total_len.saturating_sub(window),
                    _ => 0,
                };
                let mask: Vec<bool> = (0..total_len).map(|t| t >= min_t).collect();
                let a_slice = &mut attn_batch[b * o_in_cols..b * o_in_cols + q_dim.min(q_rows).min(o_in_cols)];
                for head in 0..cfg.num_attention_heads {
                    let kvh = head / group_size;
                    let qh = &q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                    let ks: Vec<&[f32]> = sess.kv_layers[l_idx]
                        .0
                        .iter()
                        .map(|row| &row[kvh * cfg.head_dim..(kvh + 1) * cfg.head_dim])
                        .collect();
                    let vs: Vec<&[f32]> = sess.kv_layers[l_idx]
                        .1
                        .iter()
                        .map(|row| &row[kvh * cfg.head_dim..(kvh + 1) * cfg.head_dim])
                        .collect();
                    attention_query_f32(
                        qh,
                        &ks,
                        &vs,
                        &mask,
                        lplan.attn_softcap,
                        None,
                        &mut a_slice[head * cfg.head_dim..(head + 1) * cfg.head_dim],
                    );
                }
            }

            let mut o_batch = vec![0.0f32; m_toks * h];
            m.matvec_batch(wo, &attn_batch, &mut o_batch, m_toks)?;
            for i in 0..(m_toks * h) {
                x_batch[i] += o_batch[i];
            }

            let norm2_w = m
                .find_weight(l_idx, "ffn_norm.weight", "post_attention_layernorm.weight")
                .ok_or_else(|| format!("missing layer {l_idx} ffn_norm"))?;
            let mut w2 = vec![0.0f32; h];
            norm2_w.dequant_row(0, &mut w2)?;
            let mut xn2_batch = vec![0.0f32; m_toks * h];
            for b in 0..m_toks {
                rms_norm_f32(
                    &x_batch[b * h..(b + 1) * h],
                    &w2,
                    cfg.rms_norm_eps,
                    lplan.norm_kind,
                    &mut xn2_batch[b * h..(b + 1) * h],
                );
            }

            let act = match &lplan.ffn {
                FfnKind::Dense { act, .. } => *act,
                FfnKind::Moe { .. } => FfnActivation::SwiGlu,
            };
            if let (Some(wg), Some(wu), Some(wd)) = (
                m.find_weight(l_idx, "ffn_gate.weight", "mlp.gate_proj.weight"),
                m.find_weight(l_idx, "ffn_up.weight", "mlp.up_proj.weight"),
                m.find_weight(l_idx, "ffn_down.weight", "mlp.down_proj.weight"),
            ) {
                let inter = wg.shape().0;
                let mut g_batch = vec![0.0f32; m_toks * inter];
                let mut u_batch = vec![0.0f32; m_toks * inter];
                let mut mid_batch = vec![0.0f32; m_toks * inter];
                let mut ffn_batch = vec![0.0f32; m_toks * h];
                m.matvec_batch(wg, &xn2_batch, &mut g_batch, m_toks)?;
                m.matvec_batch(wu, &xn2_batch, &mut u_batch, m_toks)?;
                for b in 0..m_toks {
                    ffn_act_mul_f32(
                        &g_batch[b * inter..(b + 1) * inter],
                        &u_batch[b * inter..(b + 1) * inter],
                        act,
                        &mut mid_batch[b * inter..(b + 1) * inter],
                    );
                }
                m.matvec_batch(wd, &mid_batch, &mut ffn_batch, m_toks)?;
                for i in 0..(m_toks * h) {
                    x_batch[i] += ffn_batch[i];
                }
            }
        }

        if prefill_single {
            sessions[0].pos += m_toks;
        } else {
            for sess in sessions.iter_mut() {
                sess.pos += 1;
            }
        }

        let out_norm = m
            .find_global("output_norm.weight", "model.norm.weight")
            .ok_or("missing output_norm.weight")?;
        let mut ow = vec![0.0f32; h];
        out_norm.dequant_row(0, &mut ow)?;
        let lm_head = m
            .find_global("output.weight", "lm_head.weight")
            .unwrap_or(emb_w);
        let vocab = lm_head.shape().0;

        if need_last_logits_only {
            let mut x_final = vec![0.0f32; h];
            let last_b = m_toks - 1;
            rms_norm_f32(
                &x_batch[last_b * h..(last_b + 1) * h],
                &ow,
                cfg.rms_norm_eps,
                barekrnl_core::ir::NormKind::RmsNorm,
                &mut x_final,
            );
            let mut logits = vec![0.0f32; vocab];
            m.matvec_linear(lm_head, &x_final, &mut logits)?;
            if let Some(cap) = m.loaded.plan.final_softcap {
                for l in &mut logits {
                    *l = cap * (*l / cap).tanh();
                }
            }
            return Ok(vec![logits]);
        }

        let mut x_final_batch = vec![0.0f32; m_toks * h];
        for b in 0..m_toks {
            rms_norm_f32(
                &x_batch[b * h..(b + 1) * h],
                &ow,
                cfg.rms_norm_eps,
                barekrnl_core::ir::NormKind::RmsNorm,
                &mut x_final_batch[b * h..(b + 1) * h],
            );
        }
        let mut logits_flat = vec![0.0f32; m_toks * vocab];
        m.matvec_batch(lm_head, &x_final_batch, &mut logits_flat, m_toks)?;
        let mut out = Vec::with_capacity(m_toks);
        for b in 0..m_toks {
            let mut row = logits_flat[b * vocab..(b + 1) * vocab].to_vec();
            if let Some(cap) = m.loaded.plan.final_softcap {
                for l in &mut row {
                    *l = cap * (*l / cap).tanh();
                }
            }
            out.push(row);
        }
        Ok(out)
    }

    /// Batched prompt prefill chunk (`<= 8` tokens/step) for GGUF/SafeTensors models.
    pub fn forward_prefill_chunk(
        &self,
        m: &LoadedRuntimeModel,
        sess: &mut ModelKvSession,
        chunk: &[u32],
        need_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        let mut sref = [sess];
        let mut out = Vec::new();
        for (ci, sub) in chunk.chunks(8).enumerate() {
            let is_last = (ci + 1) * 8 >= chunk.len();
            let mut res = self.forward_batch_tokens(
                m,
                sub,
                &mut sref,
                true,
                true,
            )?;
            if is_last && need_last_logits {
                out = res.pop().unwrap_or_default();
            }
        }
        Ok(if need_last_logits { Some(out) } else { None })
    }

    /// True multi-session batched decode across up to 8 concurrent `ModelKvSession`s.
    pub fn forward_batch_decode(
        &self,
        m: &LoadedRuntimeModel,
        sessions: &mut [&mut ModelKvSession],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, String> {
        self.forward_batch_tokens(m, tokens, sessions, false, false)
    }

    pub fn generate(
        &self,
        req: &GenerationRequest,
        mut on_token: impl FnMut(&GeneratedToken) -> bool,
    ) -> Result<GenerationOutput, String> {
        let t_start = Instant::now();
        let m = self.model.current();
        let cfg = &m.loaded.plan.config;
        if req.prompt_tokens.is_empty() {
            return Err("prompt_tokens cannot be empty".into());
        }
        if req.prompt_tokens.len() >= cfg.max_position_embeddings {
            return Err(format!(
                "context length exceeded: prompt {} >= max {}",
                req.prompt_tokens.len(),
                cfg.max_position_embeddings
            ));
        }

        let mut grammar_sess = match (&req.json_schema, &m.grammar_engine) {
            (Some(schema), Some(ge)) => Some(ge.compile_json_schema(schema.clone())?),
            _ => None,
        };

        let cached_prefix_tokens = if let Ok(mut rx) = self.radix.lock() {
            rx.match_longest(&req.prompt_tokens).0
        } else {
            0
        };

        let mut sess = ModelKvSession::new(m.loaded.plan.layers.len());
        let mut layer_stats = Vec::new();
        let mut last_logits = Vec::new();
        let mut last_taps = Vec::new();

        // Prefill prompt tokens (batched `<= 8` per pass when layer telemetry is off)
        if !req.dump_layer_stats && req.prompt_tokens.len() >= 2 {
            last_logits = self
                .forward_prefill_chunk(&m, &mut sess, &req.prompt_tokens, true)?
                .unwrap_or_default();
        } else {
            for (pos, &tok) in req.prompt_tokens.iter().enumerate() {
                let stats_opt = if req.dump_layer_stats && pos + 1 == req.prompt_tokens.len() {
                    Some(&mut layer_stats)
                } else {
                    None
                };
                let (l, t) = self.forward_token_loaded(&m, tok, pos, &mut sess, stats_opt)?;
                last_logits = l;
                last_taps = t;
                sess.pos = pos + 1;
            }
        }
        let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        let mut history = req.prompt_tokens.clone();
        let mut generated = Vec::new();
        let mut finish_reason = "length".to_string();
        let mut spec_proposed = 0usize;
        let mut spec_accepted = 0usize;

        let mut drafter: Option<Box<dyn Drafter>> = match req.spec_kind.as_deref() {
            Some("ngram") => {
                let mut d = NgramDrafter::new(3);
                d.index_tokens(&req.prompt_tokens, 6);
                Some(Box::new(d))
            }
            Some("mtp") => Some(Box::new(MtpDrafter::new(cfg.hidden_size, last_logits.len(), 4))),
            Some("dflash") => Some(Box::new(DFlashDrafter::new(false, vec![0], cfg.hidden_size, last_logits.len()))),
            Some("dflash2") => Some(Box::new(DFlashDrafter::new(true, vec![0], cfg.hidden_size, last_logits.len()))),
            _ => None,
        };

        let decode_start = Instant::now();
        let max_new = req.max_tokens.min(cfg.max_position_embeddings - req.prompt_tokens.len());
        let top_lp_n = if req.logprobs { req.top_logprobs.max(1) } else { 0 };

        let mut step = 0u64;
        while generated.len() < max_new {
            let g_mask = if let Some(ref mut gs) = grammar_sess {
                if gs.is_stopped() {
                    finish_reason = "stop".into();
                    break;
                }
                Some(gs.next_mask()?)
            } else {
                None
            };

            // Adaptive speculative drafting step when enabled and no complex penalties active
            if let Some(ref mut d) = drafter {
                let k_rec = self.spec_ctrl.lock().map(|c| c.recommended_draft_len(1)).unwrap_or(4);
                if k_rec > 0 && generated.len() + 2 <= max_new {
                    let mut taps = HiddenTapBuffer {
                        hidden_dim: cfg.hidden_size,
                        ..HiddenTapBuffer::default()
                    };
                    if let Some(last) = last_taps.last() {
                        taps.layers.insert(0, last.clone());
                    }
                    let ctx = ExecCtx {
                        stream_handle: 0,
                        strict_determinism: true,
                        batch_tokens: 1,
                        seq_len_hint: sess.pos,
                    };
                    let prop = d.propose(&ctx, &history, &taps, k_rec.min(max_new - generated.len()), g_mask.as_ref())?;
                    let prop_len = prop.tokens.len();
                    let mut target_rows = Vec::with_capacity(prop_len + 1);
                    target_rows.push(last_logits.clone());
                    let saved_pos = sess.pos;
                    let saved_kv = sess.kv_layers.clone();
                    let mut last_t_row = last_taps.clone();
                    for &dtok in &prop.tokens {
                        let (nl, nt) = self.forward_token_loaded(&m, dtok, sess.pos, &mut sess, None)?;
                        sess.pos += 1;
                        target_rows.push(nl);
                        last_t_row = nt;
                    }
                    let acc = leviathan_verify_proposal(
                        &prop,
                        &target_rows,
                        req.sampling.temperature,
                        req.sampling.seed,
                        step,
                        g_mask.as_ref(),
                    )?;
                    let keep = acc.accepted_tokens.len();
                    // Rollback rejected KV tokens
                    for (kl, vl) in sess.kv_layers.iter_mut().enumerate() {
                        let _ = saved_kv[kl].0.len();
                        kl_truncate(vl, saved_pos + keep);
                    }
                    sess.pos = saved_pos + keep;
                    spec_proposed += prop_len;
                    spec_accepted += keep;
                    if let Ok(mut c) = self.spec_ctrl.lock() {
                        c.observe(1, keep, prop_len);
                    }
                    let mut cancelled = false;
                    for &tok in &acc.accepted_tokens {
                        if generated.len() >= max_new {
                            break;
                        }
                        if cfg.eos_token_ids.contains(&tok) || m.tokenizer.eos_ids.contains(&tok) {
                            finish_reason = "stop".into();
                            cancelled = true;
                            break;
                        }
                        if let Some(ref mut gs) = grammar_sess {
                            let _ = gs.commit_token(tok);
                        }
                        let gt = GeneratedToken {
                            token_id: tok,
                            bytes: m.tokenizer.decode_tokens_raw_bytes(&[tok]),
                            logprob: 0.0,
                            top_logprobs: Vec::new(),
                        };
                        history.push(tok);
                        let keep_going = on_token(&gt);
                        generated.push(gt);
                        if !keep_going {
                            finish_reason = "cancelled".into();
                            cancelled = true;
                            break;
                        }
                    }
                    if !cancelled && generated.len() < max_new {
                        let b = acc.bonus_token;
                        if cfg.eos_token_ids.contains(&b) || m.tokenizer.eos_ids.contains(&b) {
                            finish_reason = "stop".into();
                            break;
                        }
                        if let Some(ref mut gs) = grammar_sess {
                            let _ = gs.commit_token(b);
                        }
                        let gt = GeneratedToken {
                            token_id: b,
                            bytes: m.tokenizer.decode_tokens_raw_bytes(&[b]),
                            logprob: 0.0,
                            top_logprobs: Vec::new(),
                        };
                        history.push(b);
                        let keep_going = on_token(&gt);
                        generated.push(gt);
                        if !keep_going {
                            finish_reason = "cancelled".into();
                            break;
                        }
                        let (nl, nt) = self.forward_token_loaded(&m, b, sess.pos, &mut sess, None)?;
                        sess.pos += 1;
                        last_logits = nl;
                        last_taps = nt;
                    } else if cancelled {
                        break;
                    }
                    let _ = last_t_row;
                    step += 1;
                    continue;
                }
            }

            let samp = canonical_sample(
                &last_logits,
                &history,
                &req.sampling,
                g_mask.as_ref(),
                step,
                top_lp_n,
            );
            let tok = samp.token_id;
            if cfg.eos_token_ids.contains(&tok) || m.tokenizer.eos_ids.contains(&tok) {
                finish_reason = "stop".into();
                break;
            }
            if let Some(ref mut gs) = grammar_sess {
                let _ = gs.commit_token(tok);
            }
            let gt = GeneratedToken {
                token_id: tok,
                bytes: m.tokenizer.decode_tokens_raw_bytes(&[tok]),
                logprob: samp.logprob,
                top_logprobs: samp.top_logprobs,
            };
            history.push(tok);
            let keep_going = on_token(&gt);
            generated.push(gt);
            if !keep_going {
                finish_reason = "cancelled".into();
                break;
            }
            if generated.len() >= max_new {
                break;
            }
            let (nl, nt) = self.forward_token_loaded(&m, tok, sess.pos, &mut sess, None)?;
            sess.pos += 1;
            last_logits = nl;
            last_taps = nt;
            step += 1;
        }

        // Insert prompt prefix into Sparse Radix Cache for subsequent cache_read_input_tokens hits
        if let (Ok(mut rx), Ok(mut pool)) = (self.radix.lock(), self.kv_pool.lock()) {
            let n_pages = req.prompt_tokens.len().div_ceil(KV_PAGE_TOKENS).min(4);
            let mut pids = Vec::new();
            for _ in 0..n_pages {
                if let Some(id) = pool.alloc_page(req.prompt_tokens.len()) {
                    pids.push(id);
                }
            }
            rx.insert_prefix(&req.prompt_tokens, pids, None, &mut pool);
        }

        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let decode_s = decode_start.elapsed().as_secs_f64().max(1e-6);
        let decode_tok_s = generated.len() as f64 / decode_s;

        if let Ok(mut c) = self.total_requests.lock() {
            *c += 1;
        }
        if let Ok(mut t) = self.total_tokens.lock() {
            *t += generated.len() as u64;
        }

        Ok(GenerationOutput {
            completion_tokens: generated.len(),
            tokens: generated,
            prompt_tokens: req.prompt_tokens.len(),
            cached_prefix_tokens,
            ttft_ms,
            total_ms,
            decode_tok_s,
            spec_proposed,
            spec_accepted,
            layer_stats,
            finish_reason,
        })
    }
}

fn kl_truncate(kv: &mut (Vec<Vec<f32>>, Vec<Vec<f32>>), len: usize) {
    kv.0.truncate(len);
    kv.1.truncate(len);
}
