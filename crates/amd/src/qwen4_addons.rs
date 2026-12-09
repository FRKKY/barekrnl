use crate::gpu_runner::HipDevBuf;
use crate::hip_ffi::HipApi;
use crate::qwen4_model::Qwen4TextConfig;
use barekrnl_core::formats::gguf::{GgmlType, GgufFile, dequantize_row_to_f32};
use barekrnl_core::formats::safetensors::{SafeTensorEntry, load_safetensors_shard};
use barekrnl_core::traits::DType;
use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AddonKind {
    Auto,
    Steering,
    Lora,
    Ple,
    Loop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SteeringMode {
    Add = 0,
    Project = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SteeringHook {
    AttnOut,
    PostLayerHc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraTarget {
    LmHead,
    QsaQ,
    QsaK,
    QsaV,
    QsaO,
    GdnQkv,
    GdnZ,
    GdnA,
    GdnB,
    GdnOut,
    SharedGate,
    SharedUp,
    SharedDown,
}

#[derive(Debug, Clone)]
pub struct AddonSpec {
    pub kind: AddonKind,
    pub name: Option<String>,
    pub mode: Option<SteeringMode>,
    pub layer_range: Option<(usize, usize)>,
    pub default_scale: Option<f32>,
    pub path: PathBuf,
}

impl AddonSpec {
    /// Parse plug-and-play `--addon` specs:
    /// - `<PATH>` (auto-detect format, default name = file/dir stem)
    /// - `steer:<NAME>:<MODE>:<A-B>:<SCALE>:<PATH>` or `<NAME>:<MODE>:<A-B>:<SCALE>:<PATH>`
    /// - `lora:<NAME>[:<SCALE>]:<PATH>`
    /// - `ple:[<NAME>:]<PATH>`
    pub fn parse_one(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        if s.is_empty() {
            return Err("empty --addon spec".into());
        }
        // If raw string is directly an existing path (no prefix stripping ambiguity), accept immediately.
        let as_path = PathBuf::from(s);
        if !s.contains(':') || as_path.exists() {
            return Ok(Self {
                kind: AddonKind::Auto,
                name: None,
                mode: None,
                layer_range: None,
                default_scale: None,
                path: as_path,
            });
        }
        let parts: Vec<&str> = s.split(':').collect();
        match parts[0] {
            "steer" | "steering" => {
                if parts.len() == 2 {
                    return Ok(Self {
                        kind: AddonKind::Steering,
                        name: None,
                        mode: None,
                        layer_range: None,
                        default_scale: None,
                        path: PathBuf::from(parts[1]),
                    });
                }
                if parts.len() == 3 {
                    return Ok(Self {
                        kind: AddonKind::Steering,
                        name: non_empty(parts[1]),
                        mode: None,
                        layer_range: None,
                        default_scale: None,
                        path: PathBuf::from(parts[2]),
                    });
                }
                if parts.len() >= 6 {
                    let path_str = parts[5..].join(":");
                    return Ok(Self {
                        kind: AddonKind::Steering,
                        name: non_empty(parts[1]),
                        mode: Some(parse_steering_mode(parts[2])?),
                        layer_range: parse_layer_range(parts[3])?,
                        default_scale: Some(parse_scale(parts[4])?),
                        path: PathBuf::from(path_str),
                    });
                }
                Err(format!("invalid steer spec `{s}`; expected steer:<NAME>:<MODE>:<A-B>:<SCALE>:<PATH> or steer:<PATH>"))
            }
            "lora" | "adapter" => match parts.len() {
                2 => Ok(Self {
                    kind: AddonKind::Lora,
                    name: None,
                    mode: None,
                    layer_range: None,
                    default_scale: None,
                    path: PathBuf::from(parts[1]),
                }),
                3 => Ok(Self {
                    kind: AddonKind::Lora,
                    name: non_empty(parts[1]),
                    mode: None,
                    layer_range: None,
                    default_scale: None,
                    path: PathBuf::from(parts[2]),
                }),
                _ => {
                    let path_str = parts[3..].join(":");
                    Ok(Self {
                        kind: AddonKind::Lora,
                        name: non_empty(parts[1]),
                        mode: None,
                        layer_range: None,
                        default_scale: Some(parse_scale(parts[2])?),
                        path: PathBuf::from(path_str),
                    })
                }
            },
            "ple" => match parts.len() {
                2 => Ok(Self {
                    kind: AddonKind::Ple,
                    name: None,
                    mode: None,
                    layer_range: None,
                    default_scale: None,
                    path: PathBuf::from(parts[1]),
                }),
                _ => Ok(Self {
                    kind: AddonKind::Ple,
                    name: non_empty(parts[1]),
                    mode: None,
                    layer_range: None,
                    default_scale: None,
                    path: PathBuf::from(parts[2..].join(":")),
                }),
            },
            "loop" | "looping" => match parts.len() {
                2 => Ok(Self {
                    kind: AddonKind::Loop,
                    name: None,
                    mode: None,
                    layer_range: None,
                    default_scale: None,
                    path: PathBuf::from(parts[1]),
                }),
                3 => Ok(Self {
                    kind: AddonKind::Loop,
                    name: non_empty(parts[1]),
                    mode: None,
                    layer_range: None,
                    default_scale: None,
                    path: PathBuf::from(parts[2]),
                }),
                4 => Ok(Self {
                    kind: AddonKind::Loop,
                    name: non_empty(parts[1]),
                    mode: None,
                    layer_range: Some((parse_passes(parts[2])?, 0)),
                    default_scale: None,
                    path: PathBuf::from(parts[3]),
                }),
                _ => Ok(Self {
                    kind: AddonKind::Loop,
                    name: non_empty(parts[1]),
                    mode: None,
                    layer_range: Some((parse_passes(parts[2])?, 0)),
                    default_scale: Some(parse_scale(parts[3])?),
                    path: PathBuf::from(parts[4..].join(":")),
                }),
            },
            _ => {
                // `<NAME>:<MODE>:<A-B>:<SCALE>:<PATH>` basalt compatibility syntax
                if parts.len() >= 5 {
                    let path_str = parts[4..].join(":");
                    return Ok(Self {
                        kind: AddonKind::Steering,
                        name: non_empty(parts[0]),
                        mode: Some(parse_steering_mode(parts[1])?),
                        layer_range: parse_layer_range(parts[2])?,
                        default_scale: Some(parse_scale(parts[3])?),
                        path: PathBuf::from(path_str),
                    });
                }
                Ok(Self {
                    kind: AddonKind::Auto,
                    name: None,
                    mode: None,
                    layer_range: None,
                    default_scale: None,
                    path: PathBuf::from(s),
                })
            }
        }
    }

    pub fn parse_list(raw: &str) -> Result<Vec<Self>, String> {
        let mut out = Vec::new();
        for piece in raw.split(';') {
            let trimmed = piece.trim();
            if !trimmed.is_empty() {
                out.push(Self::parse_one(trimmed)?);
            }
        }
        Ok(out)
    }
}

fn non_empty(s: &str) -> Option<String> {
    let t = s.trim();
    if t.is_empty() { None } else { Some(t.to_string()) }
}

fn parse_steering_mode(s: &str) -> Result<SteeringMode, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "add" | "addition" => Ok(SteeringMode::Add),
        "proj" | "project" | "subspace" => Ok(SteeringMode::Project),
        other => Err(format!("unknown steering mode `{other}` (expected add|project)")),
    }
}

fn parse_layer_range(s: &str) -> Result<Option<(usize, usize)>, String> {
    let t = s.trim();
    if t.is_empty() || t == "*" || t == "all" {
        return Ok(None);
    }
    let (a, b) = t
        .split_once('-')
        .ok_or_else(|| format!("invalid layer range `{t}` (expected A-B)"))?;
    let start: usize = a.trim().parse().map_err(|_| format!("invalid layer start `{a}`"))?;
    let end: usize = b.trim().parse().map_err(|_| format!("invalid layer end `{b}`"))?;
    if end < start {
        return Err(format!("layer range `{start}-{end}` has end < start"));
    }
    Ok(Some((start, end)))
}

fn parse_passes(s: &str) -> Result<usize, String> {
    let p: usize = s.trim().parse().map_err(|_| format!("invalid loop passes `{s}`"))?;
    if !(1..=8).contains(&p) {
        return Err(format!("loop passes {p} out of range 1..=8"));
    }
    Ok(p)
}

fn parse_scale(s: &str) -> Result<f32, String> {
    let v: f32 = s.trim().parse().map_err(|_| format!("invalid scale `{s}`"))?;
    if !v.is_finite() {
        return Err(format!("non-finite scale `{s}`"));
    }
    Ok(v)
}

#[derive(Debug, Clone)]
pub struct AddonModelShape {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub qsa_q_out: usize,
    pub qsa_k_out: usize,
    pub qsa_v_out: usize,
    pub qsa_o_in: usize,
    pub gdn_qkv_out: usize,
    pub gdn_z_out: usize,
    pub gdn_a_out: usize,
    pub gdn_b_out: usize,
    pub gdn_out_in: usize,
    pub shared_inter: usize,
}

impl AddonModelShape {
    pub fn from_qwen4_cfg(cfg: &Qwen4TextConfig) -> Self {
        let qsa_q_out = cfg.num_attention_heads * cfg.head_dim * 2;
        let qsa_k_out = cfg.num_key_value_heads * cfg.head_dim;
        let qsa_v_out = cfg.num_key_value_heads * cfg.head_dim;
        let qsa_o_in = cfg.num_attention_heads * cfg.head_dim;
        let gdn_k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let gdn_v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let gdn_qkv_out = gdn_k_dim * 2 + gdn_v_dim;
        let gdn_z_out = gdn_v_dim;
        let gdn_a_out = cfg.linear_num_value_heads;
        let gdn_b_out = cfg.linear_num_value_heads;
        let gdn_out_in = gdn_v_dim;
        Self {
            hidden_size: cfg.hidden_size,
            num_hidden_layers: cfg.num_hidden_layers,
            vocab_size: cfg.vocab_size,
            qsa_q_out,
            qsa_k_out,
            qsa_v_out,
            qsa_o_in,
            gdn_qkv_out,
            gdn_z_out,
            gdn_a_out,
            gdn_b_out,
            gdn_out_in,
            shared_inter: cfg.shared_expert_intermediate_size,
        }
    }

    pub fn dims_for(&self, target: LoraTarget) -> (usize, usize) {
        let d = self.hidden_size;
        match target {
            LoraTarget::LmHead => (d, self.vocab_size),
            LoraTarget::QsaQ => (d, self.qsa_q_out),
            LoraTarget::QsaK => (d, self.qsa_k_out),
            LoraTarget::QsaV => (d, self.qsa_v_out),
            LoraTarget::QsaO => (self.qsa_o_in, d),
            LoraTarget::GdnQkv => (d, self.gdn_qkv_out),
            LoraTarget::GdnZ => (d, self.gdn_z_out),
            LoraTarget::GdnA => (d, self.gdn_a_out),
            LoraTarget::GdnB => (d, self.gdn_b_out),
            LoraTarget::GdnOut => (self.gdn_out_in, d),
            LoraTarget::SharedGate => (d, self.shared_inter),
            LoraTarget::SharedUp => (d, self.shared_inter),
            LoraTarget::SharedDown => (self.shared_inter, d),
        }
    }
}

pub struct SteeringLayerGpu {
    pub rank: usize,
    pub strength: f32,
    pub basis_gpu: HipDevBuf,
}

pub struct LoadedSteering {
    pub name: String,
    pub path: String,
    pub format_label: String,
    pub mode: SteeringMode,
    pub hook: SteeringHook,
    pub default_scale: f32,
    pub layers: Vec<Option<SteeringLayerGpu>>,
    pub layer_range: Option<(usize, usize)>,
}

pub struct LoraMatrixPair {
    pub rank: usize,
    pub alpha_over_rank: f32,
    pub in_dim: usize,
    pub out_dim: usize,
    pub a_f16_gpu: HipDevBuf, // [R, K] f16
    pub b_f16_gpu: HipDevBuf, // [N, R] f16
}

pub struct LoadedLora {
    pub name: String,
    pub path: String,
    pub format_label: String,
    pub rank: usize,
    pub alpha: f32,
    pub default_scale: f32,
    pub lm_head: Option<LoraMatrixPair>,
    pub layer_targets: Vec<Vec<(LoraTarget, LoraMatrixPair)>>,
    pub target_count: usize,
}

impl LoadedLora {
    pub fn layer_pair(&self, layer: usize, target: LoraTarget) -> Option<&LoraMatrixPair> {
        self.layer_targets
            .get(layer)
            .and_then(|v| v.iter().find(|(t, _)| *t == target).map(|(_, p)| p))
    }

    pub fn has_layer_target(&self, layer: usize, target: LoraTarget) -> bool {
        self.layer_pair(layer, target).is_some()
    }
}

pub struct LoopMixerGpu {
    /// Stored transposed as `[S, R, D]` FP32 for coalesced GPU reads.
    pub down_srd_gpu: HipDevBuf,
    /// Stored as `[S, R, D]` FP32 for coalesced GPU reads.
    pub up_srd_gpu: HipDevBuf,
}

pub struct LoadedLoopAdapter {
    pub name: String,
    pub path: String,
    pub format_label: String,
    pub start: usize,
    pub stop: usize,
    pub rank: usize,
    pub streams: usize,
    pub hidden_size: usize,
    pub default_passes: usize,
    pub trained_passes: usize,
    pub default_exit_strength: f32,
    pub carry_tanh_gpu: HipDevBuf,
    pub entry: LoopMixerGpu,
    pub mixers: Vec<LoopMixerGpu>,
}

#[derive(Debug, Clone, Default)]
pub struct ActiveAddonPlan {
    pub steering_active: Vec<(usize, f32)>,
    pub lora_active: Vec<(usize, f32)>,
    /// `(loop_idx, passes, exit_strength)` when active (`passes >= 2 && exit_strength > 0`).
    pub loop_active: Option<(usize, usize, f32)>,
    pub max_lora_rank: usize,
    /// True when an active LoRA carries per-layer (trunk) targets, i.e. changes hidden states.
    /// An `lm_head`-only LoRA leaves this false: it only shifts the final logits.
    pub lora_trunk: bool,
    pub ple_epoch: u64,
    pub addon_hash: u64,
}

impl ActiveAddonPlan {
    pub fn has_forward_mods(&self) -> bool {
        !self.steering_active.is_empty()
            || !self.lora_active.is_empty()
            || self.loop_active.is_some()
    }

    /// Addons that change hidden states. Speculative drafting, drafter taps and state commits
    /// stay valid when this is false, as long as every vocabulary head on the path applies
    /// the `lm_head` LoRA (see `apply_lora_on(None, LoraTarget::LmHead, ..)`).
    pub fn has_trunk_mods(&self) -> bool {
        !self.steering_active.is_empty() || self.lora_trunk || self.loop_active.is_some()
    }

    pub fn recompute_hash(&mut self) {
        if self.ple_epoch == 0
            && self.steering_active.is_empty()
            && self.lora_active.is_empty()
            && self.loop_active.is_none()
        {
            self.addon_hash = 0;
            return;
        }
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x100000001b3);
        };
        mix(&mut h, self.ple_epoch ^ 0x504c455f45504f43);
        for &(idx, scale) in &self.steering_active {
            mix(&mut h, 0x53544545u64 ^ (idx as u64));
            mix(&mut h, normalize_f32_bits(scale) as u64);
        }
        for &(idx, scale) in &self.lora_active {
            mix(&mut h, 0x4c4f5241u64 ^ (idx as u64));
            mix(&mut h, normalize_f32_bits(scale) as u64);
        }
        if let Some((idx, passes, strength)) = self.loop_active {
            mix(&mut h, 0x4c4f4f50u64 ^ (idx as u64));
            mix(&mut h, passes as u64);
            mix(&mut h, normalize_f32_bits(strength) as u64);
        }
        if h == 0 {
            h = 1;
        }
        self.addon_hash = h;
    }
}

#[inline]
fn normalize_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0 } else { v.to_bits() }
}

#[derive(Debug, Clone, Serialize)]
pub struct SteeringAddonSummary {
    pub name: String,
    pub format: String,
    pub mode: SteeringMode,
    pub hook: SteeringHook,
    pub default_scale: f32,
    pub active_layers: usize,
    pub path: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoraAddonSummary {
    pub name: String,
    pub format: String,
    pub rank: usize,
    pub alpha: f32,
    pub default_scale: f32,
    pub target_tensors: usize,
    pub has_lm_head: bool,
    pub path: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PleAddonSummary {
    pub name: String,
    pub path: String,
    pub epoch: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoopAddonSummary {
    pub name: String,
    pub format: String,
    pub start: usize,
    pub stop: usize,
    pub rank: usize,
    pub default_passes: usize,
    pub trained_passes: usize,
    pub default_exit_strength: f32,
    pub path: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AddonsSnapshot {
    pub steering: Vec<SteeringAddonSummary>,
    pub loras: Vec<LoraAddonSummary>,
    pub loops: Vec<LoopAddonSummary>,
    pub ple: Option<PleAddonSummary>,
    pub epoch: u64,
}

#[derive(Debug, Clone, Default)]
pub struct RequestAddonOverrides {
    /// `core_parameters.steering_scale` (WARMIND style scalar applied to subspace/default sidecar)
    pub core_steering_scale: Option<f32>,
    /// `steer: {"name": scale}` (Control-vector per-name scale overrides)
    pub steer_map: BTreeMap<String, f32>,
    /// `lora` / `adapter` explicit selection or `<base>:<lora>` model shorthand
    pub lora_names: Vec<String>,
    /// `lora_scale` (scalar override when `lora` is active, default 1.0)
    pub lora_scale: Option<f32>,
    /// Optional explicit looping adapter name
    pub loop_name: Option<String>,
    /// Optional per-request loop passes (`1` = bypass/stock, `2..=8` = active)
    pub loop_passes: Option<usize>,
    /// Optional per-request loop exit strength (`0.0..=1.0`; `0.0` = stock)
    pub loop_exit_strength: Option<f32>,
}

pub struct AddonRegistry {
    api: Arc<HipApi>,
    shape: AddonModelShape,
    steerings: Vec<Arc<LoadedSteering>>,
    loras: Vec<Arc<LoadedLora>>,
    loops: Vec<Arc<LoadedLoopAdapter>>,
    ple: Option<PleAddonSummary>,
    ple_epoch: u64,
    epoch: u64,
}

impl AddonRegistry {
    pub fn new(api: Arc<HipApi>, cfg: &Qwen4TextConfig) -> Self {
        Self {
            api,
            shape: AddonModelShape::from_qwen4_cfg(cfg),
            steerings: Vec::new(),
            loras: Vec::new(),
            loops: Vec::new(),
            ple: None,
            ple_epoch: 0,
            epoch: 0,
        }
    }

    pub fn set_initial_ple(&mut self, path: &Path) {
        self.ple = Some(PleAddonSummary {
            name: derive_addon_name(path),
            path: path.display().to_string(),
            epoch: 0,
        });
    }

    pub fn steering(&self, idx: usize) -> Option<&LoadedSteering> {
        self.steerings.get(idx).map(|s| s.as_ref())
    }

    pub fn lora(&self, idx: usize) -> Option<&LoadedLora> {
        self.loras.get(idx).map(|l| l.as_ref())
    }

    pub fn loop_adapter(&self, idx: usize) -> Option<&LoadedLoopAdapter> {
        self.loops.get(idx).map(|l| l.as_ref())
    }

    pub fn plan_has_attn_out_mod(&self, plan: &ActiveAddonPlan, layer: usize) -> bool {
        let steer_hit = plan.steering_active.iter().any(|&(idx, scale)| {
            scale != 0.0
                && self.steerings.get(idx).is_some_and(|s| {
                    s.hook == SteeringHook::AttnOut
                        && s.layers.get(layer).and_then(|x| x.as_ref()).is_some()
                })
        });
        if steer_hit {
            return true;
        }
        plan.lora_active.iter().any(|&(idx, scale)| {
            scale != 0.0
                && self.loras.get(idx).is_some_and(|l| {
                    l.has_layer_target(layer, LoraTarget::QsaO)
                        || l.has_layer_target(layer, LoraTarget::GdnOut)
                })
        })
    }

    pub fn plan_has_any_layer_lora(&self, plan: &ActiveAddonPlan, layer: usize) -> bool {
        plan.lora_active.iter().any(|&(idx, scale)| {
            scale != 0.0
                && self
                    .loras
                    .get(idx)
                    .and_then(|l| l.layer_targets.get(layer))
                    .is_some_and(|v| !v.is_empty())
        })
    }

    pub fn plan_has_layer_target(&self, plan: &ActiveAddonPlan, layer: usize, target: LoraTarget) -> bool {
        plan.lora_active.iter().any(|&(idx, scale)| {
            scale != 0.0
                && self
                    .loras
                    .get(idx)
                    .is_some_and(|l| l.has_layer_target(layer, target))
        })
    }

    pub fn snapshot(&self) -> AddonsSnapshot {
        AddonsSnapshot {
            steering: self
                .steerings
                .iter()
                .map(|s| SteeringAddonSummary {
                    name: s.name.clone(),
                    format: s.format_label.clone(),
                    mode: s.mode,
                    hook: s.hook,
                    default_scale: s.default_scale,
                    active_layers: s.layers.iter().filter(|l| l.is_some()).count(),
                    path: s.path.clone(),
                })
                .collect(),
            loras: self
                .loras
                .iter()
                .map(|l| LoraAddonSummary {
                    name: l.name.clone(),
                    format: l.format_label.clone(),
                    rank: l.rank,
                    alpha: l.alpha,
                    default_scale: l.default_scale,
                    target_tensors: l.target_count,
                    has_lm_head: l.lm_head.is_some(),
                    path: l.path.clone(),
                })
                .collect(),
            loops: self
                .loops
                .iter()
                .map(|lp| LoopAddonSummary {
                    name: lp.name.clone(),
                    format: lp.format_label.clone(),
                    start: lp.start,
                    stop: lp.stop,
                    rank: lp.rank,
                    default_passes: lp.default_passes,
                    trained_passes: lp.trained_passes,
                    default_exit_strength: lp.default_exit_strength,
                    path: lp.path.clone(),
                })
                .collect(),
            ple: self.ple.clone(),
            epoch: self.epoch,
        }
    }

    /// Resolve a per-request `ActiveAddonPlan`. Returns Err(msg) -> HTTP 400 on unknown names or invalid values.
    pub fn resolve_request_plan(&self, req: &RequestAddonOverrides) -> Result<ActiveAddonPlan, String> {
        if let Some(s) = req.core_steering_scale {
            if !s.is_finite() || s < 0.0 {
                return Err(format!("invalid core_parameters.steering_scale: {s}"));
            }
        }
        if let Some(ls) = req.lora_scale {
            if !ls.is_finite() {
                return Err(format!("invalid lora_scale: {ls}"));
            }
        }
        for name in req.steer_map.keys() {
            if !self.steerings.iter().any(|s| &s.name == name) {
                return Err(format!("unknown steering addon `{name}`"));
            }
        }
        for name in &req.lora_names {
            if !self.loras.iter().any(|l| &l.name == name) {
                return Err(format!("unknown LoRA addon `{name}`"));
            }
        }

        if let Some(ref lp_name) = req.loop_name
            && !self.loops.iter().any(|l| &l.name == lp_name)
        {
            return Err(format!("unknown loop adapter `{lp_name}`"));
        }
        if let Some(passes) = req.loop_passes
            && !(1..=8).contains(&passes)
        {
            return Err(format!("invalid loop_passes={passes} (expected 1..=8)"));
        }
        if let Some(es) = req.loop_exit_strength
            && (!es.is_finite() || !(0.0..=1.0).contains(&es))
        {
            return Err(format!("invalid loop_exit_strength={es} (expected 0.0..=1.0)"));
        }

        let mut plan = ActiveAddonPlan {
            steering_active: Vec::new(),
            lora_active: Vec::new(),
            loop_active: None,
            max_lora_rank: 0,
            lora_trunk: false,
            ple_epoch: self.ple_epoch,
            addon_hash: 0,
        };

        for (idx, st) in self.steerings.iter().enumerate() {
            let eff = if let Some(&override_s) = req.steer_map.get(&st.name) {
                if !override_s.is_finite() {
                    return Err(format!("non-finite scale for steering `{}`", st.name));
                }
                override_s
            } else if let Some(cs) = req.core_steering_scale {
                if st.format_label == "warmind-sidecar" {
                    cs
                } else {
                    st.default_scale
                }
            } else {
                st.default_scale
            };
            if eff != 0.0 {
                plan.steering_active.push((idx, eff));
            }
        }

        if let Some(explicit_name) = req.lora_names.first() {
            let lora_scale = req.lora_scale.unwrap_or(1.0);
            for name in &req.lora_names {
                if let Some((idx, lr)) = self.loras.iter().enumerate().find(|(_, l)| &l.name == name) {
                    if lora_scale != 0.0 {
                        plan.max_lora_rank = plan.max_lora_rank.max(lr.rank);
                        plan.lora_trunk |= lr.layer_targets.iter().any(|v| !v.is_empty());
                        plan.lora_active.push((idx, lora_scale));
                    }
                } else {
                    return Err(format!("unknown LoRA addon `{explicit_name}`"));
                }
            }
        } else {
            for (idx, lr) in self.loras.iter().enumerate() {
                let s = if lr.default_scale != 0.0 {
                    req.lora_scale.unwrap_or(lr.default_scale)
                } else {
                    0.0
                };
                if s != 0.0 {
                    plan.max_lora_rank = plan.max_lora_rank.max(lr.rank);
                    plan.lora_trunk |= lr.layer_targets.iter().any(|v| !v.is_empty());
                    plan.lora_active.push((idx, s));
                }
            }
        }

        if let Some(lp_name) = req.loop_name.as_deref() {
            let (idx, lp) = self
                .loops
                .iter()
                .enumerate()
                .find(|(_, l)| l.name == lp_name)
                .ok_or_else(|| format!("unknown loop adapter `{lp_name}`"))?;
            let passes = req.loop_passes.unwrap_or_else(|| lp.default_passes.max(2));
            let strength = req.loop_exit_strength.unwrap_or(lp.default_exit_strength);
            if passes >= 2 && strength > 0.0 {
                plan.loop_active = Some((idx, passes, strength));
            }
        } else if req.loop_passes.is_some() || req.loop_exit_strength.is_some() {
            let (idx, lp) = self
                .loops
                .iter()
                .enumerate()
                .next()
                .ok_or_else(|| "loop_passes/loop_exit_strength requested but no loop adapter is loaded".to_string())?;
            let passes = req.loop_passes.unwrap_or(lp.default_passes);
            let strength = req.loop_exit_strength.unwrap_or(lp.default_exit_strength);
            if passes >= 2 && strength > 0.0 {
                plan.loop_active = Some((idx, passes, strength));
            }
        } else if let Some((idx, lp)) = self.loops.iter().enumerate().find(|(_, l)| l.default_passes >= 2) {
            let strength = lp.default_exit_strength;
            if strength > 0.0 {
                plan.loop_active = Some((idx, lp.default_passes, strength));
            }
        }

        plan.recompute_hash();
        Ok(plan)
    }

    pub fn scan_addons_dir(&mut self, dir: &Path) -> Result<Vec<(AddonKind, String)>, String> {
        if !dir.is_dir() {
            return Err(format!("--addons-dir `{}` is not a directory", dir.display()));
        }
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .collect();
        entries.sort();

        let mut loaded = Vec::new();
        for p in entries {
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if fname.starts_with('.') {
                continue;
            }
            let is_cand = p.is_dir()
                || fname.ends_with(".gguf")
                || fname.ends_with(".safetensors")
                || fname.ends_with(".f32");
            if !is_cand {
                continue;
            }
            let spec = AddonSpec {
                kind: AddonKind::Auto,
                name: None,
                mode: None,
                layer_range: None,
                default_scale: None,
                path: p,
            };
            match self.load_spec(&spec)? {
                LoadedOutcome::Steering(n) => loaded.push((AddonKind::Steering, n)),
                LoadedOutcome::Lora(n) => loaded.push((AddonKind::Lora, n)),
                LoadedOutcome::Loop(n) => loaded.push((AddonKind::Loop, n)),
                LoadedOutcome::Ple { name, .. } => loaded.push((AddonKind::Ple, name)),
            }
        }
        Ok(loaded)
    }

    pub fn load_spec(&mut self, spec: &AddonSpec) -> Result<LoadedOutcome, String> {
        let kind = if spec.kind == AddonKind::Auto {
            detect_addon_kind(&spec.path)?
        } else {
            spec.kind
        };
        let name = spec
            .name
            .clone()
            .unwrap_or_else(|| derive_addon_name(&spec.path));
        match kind {
            AddonKind::Steering => {
                let st = Arc::new(load_steering_addon(
                    &self.api,
                    &self.shape,
                    &name,
                    spec.mode,
                    spec.layer_range,
                    spec.default_scale,
                    &spec.path,
                )?);
                self.upsert_steering(st);
                self.epoch += 1;
                Ok(LoadedOutcome::Steering(name))
            }
            AddonKind::Lora => {
                let default_scale = spec.default_scale.unwrap_or(0.0);
                let lr = Arc::new(load_lora_addon(
                    &self.api,
                    &self.shape,
                    &name,
                    default_scale,
                    &spec.path,
                )?);
                self.upsert_lora(lr);
                self.epoch += 1;
                Ok(LoadedOutcome::Lora(name))
            }
            AddonKind::Ple => {
                let path = resolve_ple_path(&spec.path)?;
                let table = barekrnl_core::formats::ple::PleNgramTable::open(&path)?;
                self.ple_epoch += 1;
                self.epoch += 1;
                self.ple = Some(PleAddonSummary {
                    name: name.clone(),
                    path: path.display().to_string(),
                    epoch: self.ple_epoch,
                });
                Ok(LoadedOutcome::Ple {
                    name,
                    path,
                    table: Arc::new(table),
                })
            }
            AddonKind::Loop => {
                let default_passes = spec.layer_range.map(|(p, _)| p).unwrap_or(1);
                let lp = Arc::new(load_loop_adapter(
                    &self.api,
                    &self.shape,
                    &name,
                    default_passes,
                    spec.default_scale,
                    &spec.path,
                )?);
                self.upsert_loop(lp);
                self.epoch += 1;
                Ok(LoadedOutcome::Loop(name))
            }
            AddonKind::Auto => unreachable!(),
        }
    }

    pub fn unload(&mut self, name: &str, kind: Option<AddonKind>) -> Result<bool, String> {
        let mut removed = false;
        if kind.is_none() || kind == Some(AddonKind::Steering) {
            let before = self.steerings.len();
            self.steerings.retain(|s| s.name != name);
            if self.steerings.len() != before {
                removed = true;
            }
        }
        if kind.is_none() || kind == Some(AddonKind::Lora) {
            let before = self.loras.len();
            self.loras.retain(|l| l.name != name);
            if self.loras.len() != before {
                removed = true;
            }
        }
        if kind.is_none() || kind == Some(AddonKind::Loop) {
            let before = self.loops.len();
            self.loops.retain(|l| l.name != name);
            if self.loops.len() != before {
                removed = true;
            }
        }
        if removed {
            self.epoch += 1;
        }
        Ok(removed)
    }

    fn upsert_steering(&mut self, item: Arc<LoadedSteering>) {
        if let Some(pos) = self.steerings.iter().position(|s| s.name == item.name) {
            self.steerings[pos] = item;
        } else {
            self.steerings.push(item);
        }
    }

    fn upsert_lora(&mut self, item: Arc<LoadedLora>) {
        if let Some(pos) = self.loras.iter().position(|l| l.name == item.name) {
            self.loras[pos] = item;
        } else {
            self.loras.push(item);
        }
    }

    fn upsert_loop(&mut self, item: Arc<LoadedLoopAdapter>) {
        if let Some(pos) = self.loops.iter().position(|l| l.name == item.name) {
            self.loops[pos] = item;
        } else {
            self.loops.push(item);
        }
    }
}

pub enum LoadedOutcome {
    Steering(String),
    Lora(String),
    Loop(String),
    Ple {
        name: String,
        path: PathBuf,
        table: Arc<barekrnl_core::formats::ple::PleNgramTable>,
    },
}

pub fn derive_addon_name(path: &Path) -> String {
    let file_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("addon");
    if (file_name == "adapter_model.safetensors"
        || file_name == "adapter.safetensors"
        || file_name == "ngram_embedding.safetensors")
        && let Some(parent) = path.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str())
    {
        if parent == "peft"
            && let Some(gp) = path
                .parent()
                .and_then(|p| p.parent())
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
        {
            return gp.to_string();
        }
        return parent.to_string();
    }
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(file_name)
        .to_string()
}

pub fn detect_addon_kind(path: &Path) -> Result<AddonKind, String> {
    if !path.exists() {
        return Err(format!("addon path `{}` does not exist", path.display()));
    }
    if path.is_dir() {
        if path.join("adapter.safetensors").exists() && !path.join("adapter_config.json").exists() {
            return detect_addon_kind(&path.join("adapter.safetensors"));
        }
        if path.join("adapter_config.json").exists()
            || path.join("adapter_model.safetensors").exists()
            || path.join("peft/adapter_config.json").exists()
            || path.join("peft/adapter_model.safetensors").exists()
        {
            return Ok(AddonKind::Lora);
        }
        if path.join("ngram_embedding.safetensors").exists() {
            return Ok(AddonKind::Ple);
        }
        // Check single .gguf or .safetensors inside dir
        for ent in std::fs::read_dir(path).map_err(|e| format!("read_dir {}: {e}", path.display()))? {
            if let Ok(ent) = ent {
                let ep = ent.path();
                if let Some(ext) = ep.extension().and_then(|e| e.to_str()) {
                    if ext == "gguf" || ext == "safetensors" {
                        return detect_addon_kind(&ep);
                    }
                }
            }
        }
        return Err(format!("unable to auto-detect addon kind in directory {}", path.display()));
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "f32" | "vec" => Ok(AddonKind::Steering),
        "gguf" => {
            let gguf = GgufFile::open(path)?;
            let g_type = gguf
                .metadata
                .get("general.type")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let a_type = gguf
                .metadata
                .get("adapter.type")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let arch = gguf
                .metadata
                .get("general.architecture")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if g_type == "adapter"
                || a_type == "lora"
                || gguf.tensors.keys().any(|k| k.ends_with(".lora_a") || k.ends_with(".lora_b"))
            {
                return Ok(AddonKind::Lora);
            }
            if arch == "controlvector" || gguf.tensors.keys().any(|k| k.starts_with("direction.")) {
                return Ok(AddonKind::Steering);
            }
            Err(format!("unrecognized GGUF addon `{}` (type={g_type}, arch={arch})", path.display()))
        }
        "safetensors" => {
            let entries = load_safetensors_shard(path, false)?;
            if entries.iter().any(|e| {
                (e.name.starts_with("layers.") && (e.name.ends_with(".basis") || e.name.ends_with(".direction")))
                    || e.name.starts_with("direction.")
            }) {
                return Ok(AddonKind::Steering);
            }
            if entries.iter().any(|e| e.name.contains("lora_A") || e.name.contains("lora_a")) {
                return Ok(AddonKind::Lora);
            }
            if entries.iter().any(|e| e.name == "carry" || e.name == "entry.down") {
                return Ok(AddonKind::Loop);
            }
            if entries.iter().any(|e| e.name.contains("ngram") || e.name == "weight" || e.name == "embed_tokens.weight") {
                return Ok(AddonKind::Ple);
            }
            Err(format!("unrecognized SafeTensors addon `{}`", path.display()))
        }
        other => Err(format!("unsupported addon extension `{other}` on {}", path.display())),
    }
}

fn resolve_ple_path(path: &Path) -> Result<PathBuf, String> {
    if path.is_dir() {
        let p = path.join("ngram_embedding.safetensors");
        if p.is_file() {
            return Ok(p);
        }
        return Err(format!("no ngram_embedding.safetensors in {}", path.display()));
    }
    Ok(path.to_path_buf())
}

fn load_steering_addon(
    api: &Arc<HipApi>,
    shape: &AddonModelShape,
    name: &str,
    mode_opt: Option<SteeringMode>,
    range_opt: Option<(usize, usize)>,
    scale_opt: Option<f32>,
    path: &Path,
) -> Result<LoadedSteering, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let d = shape.hidden_size;
    let n_layers = shape.num_hidden_layers;
    let mut layers: Vec<Option<SteeringLayerGpu>> = (0..n_layers).map(|_| None).collect();

    if ext == "safetensors" {
        let entries = load_safetensors_shard(path, false)?;
        let by_name: HashMap<String, SafeTensorEntry> =
            entries.into_iter().map(|e| (e.name.clone(), e)).collect();

        // Check WARMIND rank-2 subspace format: layers.{l}.basis + layers.{l}.strength
        let is_warmind = by_name.keys().any(|k| k.starts_with("layers.") && k.ends_with(".basis"));
        if is_warmind {
            let mode = mode_opt.unwrap_or(SteeringMode::Project);
            let default_scale = scale_opt.unwrap_or(0.0);
            for (l_idx, slot) in layers.iter_mut().enumerate() {
                if let Some((a, b)) = range_opt
                    && (l_idx < a || l_idx > b)
                {
                    continue;
                }
                let basis_key = format!("layers.{l_idx}.basis");
                let str_key = format!("layers.{l_idx}.strength");
                let Some(basis_entry) = by_name.get(&basis_key) else {
                    continue;
                };
                let strength = match by_name.get(&str_key) {
                    Some(se) => {
                        let vals = read_safetensor_f32(se)?;
                        if vals.is_empty() { 1.0 } else { vals[0] }
                    }
                    None => 1.0,
                };
                if basis_entry.shape.len() != 2 || basis_entry.shape[1] != d {
                    return Err(format!(
                        "{basis_key}: expected [rank, {d}], got {:?}",
                        basis_entry.shape
                    ));
                }
                let rank = basis_entry.shape[0];
                if rank == 0 || rank > 4 {
                    return Err(format!("{basis_key}: unsupported subspace rank {rank} (expected 1..4)"));
                }
                let basis_f32 = read_safetensor_f32(basis_entry)?;
                let buf = upload_f32_slice(api, &basis_f32)?;
                *slot = Some(SteeringLayerGpu {
                    rank,
                    strength,
                    basis_gpu: buf,
                });
            }
            return Ok(LoadedSteering {
                name: name.to_string(),
                path: path.display().to_string(),
                format_label: "warmind-sidecar".to_string(),
                mode,
                hook: SteeringHook::AttnOut,
                default_scale,
                layers,
                layer_range: range_opt,
            });
        }

        // Fallback safetensors single direction per layer (`direction.{l}` or `layers.{l}.direction`)
        let mode = mode_opt.unwrap_or(SteeringMode::Add);
        let default_scale = scale_opt.unwrap_or(0.0);
        for (l_idx, slot) in layers.iter_mut().enumerate() {
            if let Some((a, b)) = range_opt
                && (l_idx < a || l_idx > b)
            {
                continue;
            }
            let entry = by_name
                .get(&format!("direction.{l_idx}"))
                .or_else(|| by_name.get(&format!("layers.{l_idx}.direction")));
            let Some(e) = entry else { continue };
            let vec_f32 = read_safetensor_f32(e)?;
            if vec_f32.len() != d {
                return Err(format!("steering layer {l_idx}: expected {d} elems, got {}", vec_f32.len()));
            }
            let buf = upload_f32_slice(api, &vec_f32)?;
            *slot = Some(SteeringLayerGpu {
                rank: 1,
                strength: 1.0,
                basis_gpu: buf,
            });
        }
        return Ok(LoadedSteering {
            name: name.to_string(),
            path: path.display().to_string(),
            format_label: "safetensors-vector".to_string(),
            mode,
            hook: SteeringHook::PostLayerHc,
            default_scale,
            layers,
            layer_range: range_opt,
        });
    }

    if ext == "gguf" {
        let gguf = GgufFile::open(path)?;
        let fname_low = path.to_string_lossy().to_ascii_lowercase();
        let mode = mode_opt.unwrap_or_else(|| {
            if fname_low.contains("project") || fname_low.contains("refusal") {
                SteeringMode::Project
            } else {
                SteeringMode::Add
            }
        });
        let default_scale = scale_opt.unwrap_or(0.0);
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        for (l_idx, slot) in layers.iter_mut().enumerate() {
            if let Some((a, b)) = range_opt
                && (l_idx < a || l_idx > b)
            {
                continue;
            }
            let Some(info) = gguf.tensors.get(&format!("direction.{l_idx}")) else {
                continue;
            };
            let n_elems: usize = info.dims.iter().product();
            if n_elems != d {
                return Err(format!("gguf direction.{l_idx}: expected {d} elems, got {n_elems}"));
            }
            let mut vec_f32 = vec![0.0f32; n_elems];
            read_gguf_tensor_f32(&mut f, info.ggml_type, info.data_offset, info.byte_len, &mut vec_f32)?;
            let buf = upload_f32_slice(api, &vec_f32)?;
            *slot = Some(SteeringLayerGpu {
                rank: 1,
                strength: 1.0,
                basis_gpu: buf,
            });
        }
        return Ok(LoadedSteering {
            name: name.to_string(),
            path: path.display().to_string(),
            format_label: "gguf-controlvector".to_string(),
            mode,
            hook: SteeringHook::PostLayerHc,
            default_scale,
            layers,
            layer_range: range_opt,
        });
    }

    // Raw `.f32` vector file: flat row-major float32 `[num_layers_or_range, hidden_size]`
    let raw = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if raw.len() % (4 * d) != 0 {
        return Err(format!("raw .f32 vector `{}` byte len {} not divisible by 4*{d}", path.display(), raw.len()));
    }
    let rows = raw.len() / (4 * d);
    let (start_l, end_l) = range_opt.unwrap_or((0, rows.saturating_sub(1)));
    let mode = mode_opt.unwrap_or(SteeringMode::Add);
    let default_scale = scale_opt.unwrap_or(0.0);
    for (row_idx, l_idx) in (start_l..=end_l.min(n_layers.saturating_sub(1))).enumerate() {
        let src_row = if rows == n_layers { l_idx } else { row_idx };
        if src_row >= rows {
            break;
        }
        let off = src_row * d * 4;
        let mut vec_f32 = vec![0.0f32; d];
        for i in 0..d {
            vec_f32[i] = f32::from_le_bytes([
                raw[off + i * 4],
                raw[off + i * 4 + 1],
                raw[off + i * 4 + 2],
                raw[off + i * 4 + 3],
            ]);
        }
        let buf = upload_f32_slice(api, &vec_f32)?;
        layers[l_idx] = Some(SteeringLayerGpu {
            rank: 1,
            strength: 1.0,
            basis_gpu: buf,
        });
    }
    Ok(LoadedSteering {
        name: name.to_string(),
        path: path.display().to_string(),
        format_label: "raw-f32".to_string(),
        mode,
        hook: SteeringHook::PostLayerHc,
        default_scale,
        layers,
        layer_range: range_opt,
    })
}

#[derive(Debug, Deserialize)]
struct PeftAdapterConfig {
    #[serde(default)]
    r: usize,
    #[serde(default)]
    lora_alpha: f32,
}

fn resolve_lora_source(path: &Path) -> Result<(PathBuf, Option<PathBuf>), String> {
    if path.is_dir() {
        if path.join("adapter_model.safetensors").is_file() {
            let cfg = path.join("adapter_config.json");
            return Ok((
                path.join("adapter_model.safetensors"),
                cfg.is_file().then_some(cfg),
            ));
        }
        if path.join("peft/adapter_model.safetensors").is_file() {
            let cfg = path.join("peft/adapter_config.json");
            return Ok((
                path.join("peft/adapter_model.safetensors"),
                cfg.is_file().then_some(cfg),
            ));
        }
        // Single .gguf inside dir
        for ent in std::fs::read_dir(path).map_err(|e| format!("read_dir {}: {e}", path.display()))? {
            if let Ok(ent) = ent {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()) == Some("gguf") {
                    return Ok((p, None));
                }
            }
        }
        return Err(format!("no LoRA weights found in directory {}", path.display()));
    }
    let cfg = path.parent().map(|p| p.join("adapter_config.json")).filter(|p| p.is_file());
    Ok((path.to_path_buf(), cfg))
}

fn load_lora_addon(
    api: &Arc<HipApi>,
    shape: &AddonModelShape,
    name: &str,
    default_scale: f32,
    path: &Path,
) -> Result<LoadedLora, String> {
    let (weights_path, cfg_path) = resolve_lora_source(path)?;
    let ext = weights_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let mut lm_head: Option<LoraMatrixPair> = None;
    let mut layer_targets: Vec<Vec<(LoraTarget, LoraMatrixPair)>> =
        (0..shape.num_hidden_layers).map(|_| Vec::new()).collect();
    let mut global_rank = 0usize;
    let mut global_alpha = 0.0f32;
    let mut target_count = 0usize;

    if ext == "gguf" {
        let gguf = GgufFile::open(&weights_path)?;
        let alpha_meta = gguf
            .metadata
            .get("adapter.lora.alpha")
            .and_then(|v| v.as_f32())
            .unwrap_or(0.0);
        global_alpha = alpha_meta;

        type GgufKey = (Option<usize>, LoraTarget);
        let mut grouped: BTreeMap<GgufKey, (Option<String>, Option<String>)> = BTreeMap::new();
        for k in gguf.tensors.keys() {
            let Some((layer, target, is_a)) = map_lora_tensor_name(k) else {
                continue;
            };
            let entry = grouped.entry((layer, target)).or_insert((None, None));
            if is_a {
                entry.0 = Some(k.clone());
            } else {
                entry.1 = Some(k.clone());
            }
        }
        let mut f = File::open(&weights_path).map_err(|e| format!("open {}: {e}", weights_path.display()))?;
        for ((layer_opt, target), (a_key, b_key)) in grouped {
            let (Some(ak), Some(bk)) = (a_key, b_key) else {
                continue;
            };
            let ai = &gguf.tensors[&ak];
            let bi = &gguf.tensors[&bk];
            if ai.dims.len() != 2 || bi.dims.len() != 2 {
                return Err(format!("LoRA GGUF tensor `{ak}`/`{bk}` must be 2D"));
            }
            let (in_dim, out_dim) = shape.dims_for(target);
            // In GGUF, dims = [ne0 (contiguous cols), ne1 (rows)]
            let rank = infer_rank_from_gguf(&ai.dims, in_dim)?;
            let mut a_f32 = vec![0.0f32; ai.dims[0] * ai.dims[1]];
            read_gguf_tensor_f32(&mut f, ai.ggml_type, ai.data_offset, ai.byte_len, &mut a_f32)?;
            // If GGUF row-major has [in_dim, rank] (`dims=[rank, in_dim]`), transpose to [rank, in_dim].
            let a_rk_f16 = if ai.dims[0] == in_dim && ai.dims[1] == rank {
                f32_to_f16_bits_slice(&a_f32)
            } else if ai.dims[0] == rank && ai.dims[1] == in_dim {
                transpose_f32_to_f16_bits(&a_f32, in_dim, rank)
            } else {
                return Err(format!("{ak}: dims {:?} mismatch (rank={rank}, K={in_dim})", ai.dims));
            };

            let mut b_f32 = vec![0.0f32; bi.dims[0] * bi.dims[1]];
            read_gguf_tensor_f32(&mut f, bi.ggml_type, bi.data_offset, bi.byte_len, &mut b_f32)?;
            // Desired `[out_dim, rank]` (`[N, R]`) row-major. In GGUF row-major: `dims=[R, N]` directly, or `dims=[N, R]` transposed.
            let b_nr_f16 = if bi.dims[0] == rank && bi.dims[1] == out_dim {
                f32_to_f16_bits_slice(&b_f32)
            } else if bi.dims[0] == out_dim && bi.dims[1] == rank {
                transpose_f32_to_f16_bits(&b_f32, rank, out_dim)
            } else {
                return Err(format!("{bk}: dims {:?} mismatch (rank={rank}, N={out_dim})", bi.dims));
            };

            let alpha = if alpha_meta > 0.0 { alpha_meta } else { rank as f32 };
            global_rank = global_rank.max(rank);
            global_alpha = alpha;
            let pair = LoraMatrixPair {
                rank,
                alpha_over_rank: alpha / (rank.max(1) as f32),
                in_dim,
                out_dim,
                a_f16_gpu: upload_u16_slice(api, &a_rk_f16)?,
                b_f16_gpu: upload_u16_slice(api, &b_nr_f16)?,
            };
            push_lora_pair(layer_opt, target, pair, &mut lm_head, &mut layer_targets, &mut target_count)?;
        }
        return Ok(LoadedLora {
            name: name.to_string(),
            path: path.display().to_string(),
            format_label: "gguf-lora".to_string(),
            rank: global_rank,
            alpha: global_alpha,
            default_scale,
            lm_head,
            layer_targets,
            target_count,
        });
    }

    // PEFT SafeTensors
    let peft_cfg: Option<PeftAdapterConfig> = if let Some(cp) = cfg_path {
        let txt = std::fs::read_to_string(&cp).map_err(|e| format!("read {}: {e}", cp.display()))?;
        Some(serde_json::from_str(&txt).map_err(|e| format!("parse {}: {e}", cp.display()))?)
    } else {
        None
    };

    let entries = load_safetensors_shard(&weights_path, false)?;
    let mut grouped: BTreeMap<(Option<usize>, LoraTarget), (Option<SafeTensorEntry>, Option<SafeTensorEntry>)> =
        BTreeMap::new();
    for entry in entries {
        let Some((layer, target, is_a)) = map_lora_tensor_name(&entry.name) else {
            continue;
        };
        let slot = grouped.entry((layer, target)).or_insert((None, None));
        if is_a {
            slot.0 = Some(entry);
        } else {
            slot.1 = Some(entry);
        }
    }

    for ((layer_opt, target), (a_opt, b_opt)) in grouped {
        let (Some(ae), Some(be)) = (a_opt, b_opt) else {
            continue;
        };
        if ae.shape.len() != 2 || be.shape.len() != 2 {
            return Err(format!("PEFT LoRA `{}`/`{}` must be 2D", ae.name, be.name));
        }
        let (in_dim, out_dim) = shape.dims_for(target);
        let rank = infer_rank_from_peft(&ae.shape, in_dim, peft_cfg.as_ref().map(|c| c.r))?;
        let a_f32 = read_safetensor_f32(&ae)?;
        let a_rk_f16 = if ae.shape == [rank, in_dim] {
            f32_to_f16_bits_slice(&a_f32)
        } else if ae.shape == [in_dim, rank] {
            transpose_f32_to_f16_bits(&a_f32, in_dim, rank)
        } else {
            return Err(format!("{}: shape {:?} mismatch (rank={rank}, K={in_dim})", ae.name, ae.shape));
        };

        let b_f32 = read_safetensor_f32(&be)?;
        let b_nr_f16 = if be.shape == [out_dim, rank] {
            f32_to_f16_bits_slice(&b_f32)
        } else if be.shape == [rank, out_dim] {
            transpose_f32_to_f16_bits(&b_f32, rank, out_dim)
        } else {
            return Err(format!("{}: shape {:?} mismatch (rank={rank}, N={out_dim})", be.name, be.shape));
        };

        let alpha = peft_cfg
            .as_ref()
            .filter(|c| c.lora_alpha > 0.0)
            .map(|c| c.lora_alpha)
            .unwrap_or(rank as f32);
        global_rank = global_rank.max(rank);
        global_alpha = alpha;
        let pair = LoraMatrixPair {
            rank,
            alpha_over_rank: alpha / (rank.max(1) as f32),
            in_dim,
            out_dim,
            a_f16_gpu: upload_u16_slice(api, &a_rk_f16)?,
            b_f16_gpu: upload_u16_slice(api, &b_nr_f16)?,
        };
        push_lora_pair(layer_opt, target, pair, &mut lm_head, &mut layer_targets, &mut target_count)?;
    }

    if target_count == 0 {
        return Err(format!("LoRA `{}` matched 0 Qwen4 target tensors", path.display()));
    }

    Ok(LoadedLora {
        name: name.to_string(),
        path: path.display().to_string(),
        format_label: "peft-safetensors".to_string(),
        rank: global_rank,
        alpha: global_alpha,
        default_scale,
        lm_head,
        layer_targets,
        target_count,
    })
}

fn push_lora_pair(
    layer_opt: Option<usize>,
    target: LoraTarget,
    pair: LoraMatrixPair,
    lm_head: &mut Option<LoraMatrixPair>,
    layer_targets: &mut [Vec<(LoraTarget, LoraMatrixPair)>],
    target_count: &mut usize,
) -> Result<(), String> {
    if let Some(l) = layer_opt {
        if l >= layer_targets.len() {
            return Err(format!("LoRA layer {l} exceeds model layer count {}", layer_targets.len()));
        }
        layer_targets[l].push((target, pair));
    } else if target == LoraTarget::LmHead {
        *lm_head = Some(pair);
    } else {
        return Err(format!("non-lm_head LoRA target {target:?} missing layer index"));
    }
    *target_count += 1;
    Ok(())
}

fn infer_rank_from_gguf(dims: &[usize], in_dim: usize) -> Result<usize, String> {
    if dims[0] == in_dim {
        Ok(dims[1])
    } else if dims[1] == in_dim {
        Ok(dims[0])
    } else {
        Err(format!("cannot match GGUF lora_a dims {dims:?} with in_dim={in_dim}"))
    }
}

fn infer_rank_from_peft(shape: &[usize], in_dim: usize, cfg_r: Option<usize>) -> Result<usize, String> {
    if shape[1] == in_dim {
        Ok(shape[0])
    } else if shape[0] == in_dim {
        Ok(shape[1])
    } else if let Some(r) = cfg_r {
        if r > 0 && (shape[0] == r || shape[1] == r) {
            return Ok(r);
        }
        Err(format!("cannot match PEFT lora_A shape {shape:?} with in_dim={in_dim}"))
    } else {
        Err(format!("cannot match PEFT lora_A shape {shape:?} with in_dim={in_dim}"))
    }
}

pub fn map_lora_tensor_name(raw: &str) -> Option<(Option<usize>, LoraTarget, bool)> {
    let (stem, is_a) = if let Some(s) = raw.strip_suffix(".lora_A.weight") {
        (s, true)
    } else if let Some(s) = raw.strip_suffix(".lora_A.default.weight") {
        (s, true)
    } else if let Some(s) = raw.strip_suffix(".lora_B.weight") {
        (s, false)
    } else if let Some(s) = raw.strip_suffix(".lora_B.default.weight") {
        (s, false)
    } else if let Some(s) = raw.strip_suffix(".lora_a") {
        (s, true)
    } else if let Some(s) = raw.strip_suffix(".lora_b") {
        (s, false)
    } else {
        return None;
    };

    let mut s = stem.strip_suffix(".weight").unwrap_or(stem);
    loop {
        if let Some(rest) = s.strip_prefix("base_model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("model.") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix("language_model.") {
            s = rest;
        } else {
            break;
        }
    }

    if s == "lm_head" || s == "output" {
        return Some((None, LoraTarget::LmHead, is_a));
    }

    let (layer_idx, mod_name) = if let Some(rest) = s.strip_prefix("layers.") {
        let (l_str, tail) = rest.split_once('.')?;
        (l_str.parse::<usize>().ok()?, tail)
    } else if let Some(rest) = s.strip_prefix("blk.") {
        let (l_str, tail) = rest.split_once('.')?;
        (l_str.parse::<usize>().ok()?, tail)
    } else {
        return None;
    };

    let target = match mod_name {
        "self_attn.q_proj" | "attn_q" => LoraTarget::QsaQ,
        "self_attn.k_proj" | "attn_k" => LoraTarget::QsaK,
        "self_attn.v_proj" | "attn_v" => LoraTarget::QsaV,
        "self_attn.o_proj" | "attn_output" => LoraTarget::QsaO,
        "linear_attn.in_proj_qkv" | "attn_qkv" => LoraTarget::GdnQkv,
        "linear_attn.in_proj_z" | "attn_gate" | "ssm_z" => LoraTarget::GdnZ,
        "linear_attn.in_proj_a" | "ssm_alpha" => LoraTarget::GdnA,
        "linear_attn.in_proj_b" | "ssm_beta" => LoraTarget::GdnB,
        "linear_attn.out_proj" | "ssm_out" => LoraTarget::GdnOut,
        "mlp.shared_expert.gate_proj" | "ffn_gate_shexp" => LoraTarget::SharedGate,
        "mlp.shared_expert.up_proj" | "ffn_up_shexp" => LoraTarget::SharedUp,
        "mlp.shared_expert.down_proj" | "ffn_down_shexp" => LoraTarget::SharedDown,
        _ => return None,
    };

    Some((Some(layer_idx), target, is_a))
}

fn read_safetensor_f32(e: &SafeTensorEntry) -> Result<Vec<f32>, String> {
    let mut f = File::open(&e.shard_path).map_err(|err| format!("open {}: {err}", e.shard_path.display()))?;
    f.seek(SeekFrom::Start(e.file_offset)).map_err(|err| err.to_string())?;
    let mut buf = vec![0u8; e.byte_len];
    f.read_exact(&mut buf).map_err(|err| err.to_string())?;
    let count: usize = e.shape.iter().product();
    let mut out = vec![0.0f32; count];
    match e.dtype {
        DType::F32 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let off = i * 4;
                *dst = f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
            }
        }
        DType::BF16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]);
                *dst = bf16::from_bits(bits).to_f32();
            }
        }
        DType::F16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]);
                *dst = f16::from_bits(bits).to_f32();
            }
        }
        other => return Err(format!("unsupported addon tensor dtype {other:?} in {}", e.name)),
    }
    Ok(out)
}

fn read_gguf_tensor_f32(
    f: &mut File,
    ty: GgmlType,
    data_offset: u64,
    byte_len: usize,
    out: &mut [f32],
) -> Result<(), String> {
    f.seek(SeekFrom::Start(data_offset)).map_err(|e| e.to_string())?;
    let mut raw = vec![0u8; byte_len];
    f.read_exact(&mut raw).map_err(|e| e.to_string())?;
    dequantize_row_to_f32(ty, &raw, out)
}

fn f32_to_f16_bits_slice(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| f16::from_f32(v).to_bits()).collect()
}

fn transpose_f32_to_f16_bits(src: &[f32], rows: usize, cols: usize) -> Vec<u16> {
    let mut out = vec![0u16; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = f16::from_f32(src[r * cols + c]).to_bits();
        }
    }
    out
}

fn upload_f32_slice(api: &Arc<HipApi>, vals: &[f32]) -> Result<HipDevBuf, String> {
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    let buf = HipDevBuf::alloc(api.clone(), bytes.len())?;
    buf.upload(bytes)?;
    Ok(buf)
}

fn upload_u16_slice(api: &Arc<HipApi>, vals: &[u16]) -> Result<HipDevBuf, String> {
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 2) };
    let buf = HipDevBuf::alloc(api.clone(), bytes.len())?;
    buf.upload(bytes)?;
    Ok(buf)
}

#[derive(Debug, Clone, Deserialize)]
struct LoopMetaConfig {
    hidden_size: usize,
    streams: usize,
    #[serde(default = "default_loop_start")]
    start: usize,
    #[serde(default = "default_loop_stop")]
    stop: usize,
    #[serde(default = "default_loop_rank")]
    rank: usize,
}

fn default_loop_start() -> usize { 16 }
fn default_loop_stop() -> usize { 24 }
fn default_loop_rank() -> usize { 32 }

fn read_safetensors_metadata(path: &Path) -> Result<HashMap<String, String>, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut lb = [0u8; 8];
    f.read_exact(&mut lb).map_err(|e| e.to_string())?;
    let hlen = u64::from_le_bytes(lb) as usize;
    if hlen > 64 * 1024 * 1024 {
        return Err(format!("safetensors header too large: {hlen}"));
    }
    let mut hb = vec![0u8; hlen];
    f.read_exact(&mut hb).map_err(|e| e.to_string())?;
    let v: serde_json::Value = serde_json::from_slice(&hb).map_err(|e| e.to_string())?;
    let mut out = HashMap::new();
    if let Some(meta) = v.get("__metadata__").and_then(|m| m.as_object()) {
        for (k, mv) in meta {
            if let Some(s) = mv.as_str() {
                out.insert(k.clone(), s.to_string());
            }
        }
    }
    Ok(out)
}

fn resolve_loop_path(path: &Path) -> Result<PathBuf, String> {
    if path.is_dir() {
        let p = path.join("adapter.safetensors");
        if p.is_file() {
            return Ok(p);
        }
        return Err(format!("no adapter.safetensors in {}", path.display()));
    }
    Ok(path.to_path_buf())
}

fn transpose_s_d_r_to_s_r_d(src: &[f32], s: usize, d: usize, r: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; s * r * d];
    for si in 0..s {
        for di in 0..d {
            for ri in 0..r {
                out[(si * r + ri) * d + di] = src[(si * d + di) * r + ri];
            }
        }
    }
    out
}

fn load_loop_mixer(
    api: &Arc<HipApi>,
    by_name: &HashMap<String, SafeTensorEntry>,
    down_key: &str,
    up_key: &str,
    s: usize,
    d: usize,
    r: usize,
) -> Result<LoopMixerGpu, String> {
    let de = by_name
        .get(down_key)
        .ok_or_else(|| format!("missing loop tensor `{down_key}`"))?;
    let ue = by_name
        .get(up_key)
        .ok_or_else(|| format!("missing loop tensor `{up_key}`"))?;
    if de.shape != [s, d, r] {
        return Err(format!("{down_key}: expected [{s}, {d}, {r}], got {:?}", de.shape));
    }
    if ue.shape != [s, r, d] {
        return Err(format!("{up_key}: expected [{s}, {r}, {d}], got {:?}", ue.shape));
    }
    let down_raw = read_safetensor_f32(de)?;
    let down_srd = transpose_s_d_r_to_s_r_d(&down_raw, s, d, r);
    let up_srd = read_safetensor_f32(ue)?;
    Ok(LoopMixerGpu {
        down_srd_gpu: upload_f32_slice(api, &down_srd)?,
        up_srd_gpu: upload_f32_slice(api, &up_srd)?,
    })
}

fn load_loop_adapter(
    api: &Arc<HipApi>,
    shape: &AddonModelShape,
    name: &str,
    default_passes: usize,
    exit_override: Option<f32>,
    raw_path: &Path,
) -> Result<LoadedLoopAdapter, String> {
    let path = resolve_loop_path(raw_path)?;
    let meta = read_safetensors_metadata(&path)?;
    let format_label = meta
        .get("format")
        .cloned()
        .unwrap_or_else(|| "qwen4-loop-v1".to_string());
    if format_label != "qwen4-loop-v1" && format_label != "qwen4-loop-v2" {
        return Err(format!(
            "{}: unsupported loop adapter format `{format_label}`",
            path.display()
        ));
    }
    let entries = load_safetensors_shard(&path, false)?;
    let by_name: HashMap<String, SafeTensorEntry> =
        entries.into_iter().map(|e| (e.name.clone(), e)).collect();

    let cfg = if let Some(cfg_json) = meta.get("config") {
        serde_json::from_str::<LoopMetaConfig>(cfg_json)
            .map_err(|e| format!("{}: invalid loop metadata.config: {e}", path.display()))?
    } else {
        let carry_e = by_name
            .get("carry")
            .ok_or_else(|| format!("{}: missing `carry` tensor", path.display()))?;
        let entry_e = by_name
            .get("entry.down")
            .ok_or_else(|| format!("{}: missing `entry.down` tensor", path.display()))?;
        if entry_e.shape.len() != 3 {
            return Err(format!("entry.down expected rank-3, got {:?}", entry_e.shape));
        }
        LoopMetaConfig {
            streams: carry_e.shape[0],
            hidden_size: entry_e.shape[1],
            start: 16,
            stop: 24,
            rank: entry_e.shape[2],
        }
    };

    if cfg.hidden_size != shape.hidden_size {
        return Err(format!(
            "loop adapter hidden_size {} != model {}",
            cfg.hidden_size, shape.hidden_size
        ));
    }
    if cfg.stop <= cfg.start || cfg.stop > shape.num_hidden_layers || !(cfg.stop - cfg.start).is_multiple_of(4) {
        return Err(format!(
            "invalid loop span {}..{} for {} layers",
            cfg.start, cfg.stop, shape.num_hidden_layers
        ));
    }
    if cfg.rank == 0 || cfg.rank > 64 {
        return Err(format!("loop mixer rank {} out of supported range 1..=64", cfg.rank));
    }
    let carry_e = by_name
        .get("carry")
        .ok_or_else(|| format!("{}: missing `carry` tensor", path.display()))?;
    let carry_raw = read_safetensor_f32(carry_e)?;
    if carry_raw.len() != cfg.streams {
        return Err(format!("carry len {} != streams {}", carry_raw.len(), cfg.streams));
    }
    let carry_tanh: Vec<f32> = carry_raw.iter().map(|&v| v.tanh()).collect();
    let carry_tanh_gpu = upload_f32_slice(api, &carry_tanh)?;

    let entry = load_loop_mixer(
        api,
        &by_name,
        "entry.down",
        "entry.up",
        cfg.streams,
        cfg.hidden_size,
        cfg.rank,
    )?;
    let num_taps = (cfg.stop - cfg.start) / 4;
    let mut mixers = Vec::with_capacity(num_taps);
    for t in 0..num_taps {
        mixers.push(load_loop_mixer(
            api,
            &by_name,
            &format!("mixers.{t}.down"),
            &format!("mixers.{t}.up"),
            cfg.streams,
            cfg.hidden_size,
            cfg.rank,
        )?);
    }

    let trained_exit = if let Some(ex) = by_name.get("exit_logit") {
        let vals = read_safetensor_f32(ex)?;
        if vals.is_empty() {
            1.0
        } else {
            1.0 / (1.0 + (-vals[0]).exp())
        }
    } else {
        1.0
    };
    let default_exit_strength = exit_override.unwrap_or(trained_exit).clamp(0.0, 1.0);
    let trained_passes = meta
        .get("passes")
        .and_then(|p| p.trim().parse::<usize>().ok())
        .unwrap_or(2);

    Ok(LoadedLoopAdapter {
        name: name.to_string(),
        path: path.display().to_string(),
        format_label,
        start: cfg.start,
        stop: cfg.stop,
        rank: cfg.rank,
        streams: cfg.streams,
        hidden_size: cfg.hidden_size,
        default_passes,
        trained_passes,
        default_exit_strength,
        carry_tanh_gpu,
        entry,
        mixers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addon_spec_parses_cli_variants() {
        let s1 = AddonSpec::parse_one("verbosity:add:4-39:0:/tmp/v.gguf").unwrap();
        assert_eq!(s1.kind, AddonKind::Steering);
        assert_eq!(s1.name.as_deref(), Some("verbosity"));
        assert_eq!(s1.mode, Some(SteeringMode::Add));
        assert_eq!(s1.layer_range, Some((4, 39)));
        assert_eq!(s1.default_scale, Some(0.0));
        assert_eq!(s1.path, PathBuf::from("/tmp/v.gguf"));

        let s2 = AddonSpec::parse_one("lora:multilingual:1.0:/tmp/lpf.gguf").unwrap();
        assert_eq!(s2.kind, AddonKind::Lora);
        assert_eq!(s2.name.as_deref(), Some("multilingual"));
        assert_eq!(s2.default_scale, Some(1.0));
        assert_eq!(s2.path, PathBuf::from("/tmp/lpf.gguf"));

        let s3 = AddonSpec::parse_one("/tmp/warmind-qwen4-v1-steering.safetensors").unwrap();
        assert_eq!(s3.kind, AddonKind::Auto);
        assert_eq!(s3.name, None);

        let s4 = AddonSpec::parse_one("loop:halofx:3:0.274:/tmp/adapter.safetensors").unwrap();
        assert_eq!(s4.kind, AddonKind::Loop);
        assert_eq!(s4.name.as_deref(), Some("halofx"));
        assert_eq!(s4.layer_range, Some((3, 0)));
        assert!((s4.default_scale.unwrap() - 0.274).abs() < 1e-5);
    }

    #[test]
    fn lora_tensor_names_map_peft_and_gguf() {
        assert_eq!(
            map_lora_tensor_name("base_model.model.lm_head.lora_A.weight"),
            Some((None, LoraTarget::LmHead, true))
        );
        assert_eq!(
            map_lora_tensor_name("output.weight.lora_b"),
            Some((None, LoraTarget::LmHead, false))
        );
        assert_eq!(
            map_lora_tensor_name("base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight"),
            Some((Some(3), LoraTarget::QsaQ, true))
        );
        assert_eq!(
            map_lora_tensor_name("base_model.model.model.language_model.layers.12.linear_attn.in_proj_qkv.lora_B.weight"),
            Some((Some(12), LoraTarget::GdnQkv, false))
        );
        assert_eq!(
            map_lora_tensor_name("base_model.model.model.language_model.layers.7.mlp.shared_expert.down_proj.lora_A.weight"),
            Some((Some(7), LoraTarget::SharedDown, true))
        );
        assert_eq!(
            map_lora_tensor_name("blk.5.attn_q.weight.lora_a"),
            Some((Some(5), LoraTarget::QsaQ, true))
        );
    }

    #[test]
    fn active_addon_plan_hash_is_zero_when_idle() {
        let mut p = ActiveAddonPlan::default();
        p.recompute_hash();
        assert_eq!(p.addon_hash, 0);
        assert!(!p.has_forward_mods());

        p.steering_active.push((0, 0.5));
        p.recompute_hash();
        let h1 = p.addon_hash;
        assert_ne!(h1, 0);
        assert!(p.has_forward_mods());

        p.steering_active[0].1 = 1.0;
        p.recompute_hash();
        assert_ne!(p.addon_hash, h1);
    }
}
