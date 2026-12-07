use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelRecipe {
    pub model: RecipeModelSection,
    pub layers: RecipeLayersSection,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RecipeModelSection {
    pub family: String,
    #[serde(default)]
    pub match_architectures: Vec<String>,
    #[serde(default)]
    pub norm: RecipeNorm,
    #[serde(default)]
    pub rope: RecipeRope,
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
    #[serde(default)]
    pub attn_logit_softcapping: Option<f32>,
    #[serde(default)]
    pub host_tables: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct RecipeNorm {
    #[serde(default = "default_norm_kind")]
    pub kind: String,
    #[serde(default)]
    pub sandwich: bool,
    #[serde(default = "default_true")]
    pub fp32_accum: bool,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct RecipeRope {
    #[serde(default = "default_rope_kind")]
    pub kind: String,
    #[serde(default)]
    pub partial_rotary_from_config: bool,
    #[serde(default = "default_true")]
    pub fp32_trig: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RecipeLayersSection {
    pub pattern: Vec<String>,
    #[serde(default)]
    pub ffn: RecipeFfn,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct RecipeFfn {
    #[serde(default = "default_ffn_kind")]
    pub kind: String,
    #[serde(default = "default_router_kind")]
    pub router: String,
    #[serde(default)]
    pub shared_expert: bool,
    #[serde(default)]
    pub correction_bias: bool,
    #[serde(default)]
    pub bias_from_config: bool,
    #[serde(default)]
    pub top_k_from_config: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DrafterRecipe {
    pub drafter: DrafterRecipeSection,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DrafterRecipeSection {
    pub kind: String,
    #[serde(default)]
    pub tap_layers: Vec<i32>,
    #[serde(default)]
    pub kv_injection: bool,
    #[serde(default)]
    pub grouped_dynamic_conv: bool,
    #[serde(default)]
    pub low_rank_selector: bool,
    #[serde(default)]
    pub feature_fusion: Option<String>,
    #[serde(default)]
    pub tree_attention: bool,
    #[serde(default)]
    pub dynamic_tree: bool,
    #[serde(default = "default_true")]
    pub causal: bool,
    #[serde(default = "default_block_len")]
    pub default_block_len: usize,
    #[serde(default)]
    pub default_tree_nodes: usize,
    #[serde(default = "default_pref_dev")]
    pub preferred_device: String,
}

fn default_norm_kind() -> String {
    "rms_norm".into()
}
fn default_rope_kind() -> String {
    "neox".into()
}
fn default_ffn_kind() -> String {
    "swiglu".into()
}
fn default_router_kind() -> String {
    "softmax".into()
}
fn default_pref_dev() -> String {
    "auto".into()
}
fn default_true() -> bool {
    true
}
fn default_block_len() -> usize {
    4
}

pub struct RecipeBook {
    pub models: Vec<ModelRecipe>,
    pub drafters: HashMap<String, DrafterRecipe>,
}

impl RecipeBook {
    pub fn load_embedded() -> Self {
        let model_tomls = [
            include_str!("../../../recipes/llama.toml"),
            include_str!("../../../recipes/deepseek_moe.toml"),
            include_str!("../../../recipes/gemma.toml"),
            include_str!("../../../recipes/qwen_hybrid_gdn.toml"),
            include_str!("../../../recipes/qwen4_exp.toml"),
        ];
        let drafter_tomls = [
            include_str!("../../../recipes/drafters/mtp.toml"),
            include_str!("../../../recipes/drafters/dflash.toml"),
            include_str!("../../../recipes/drafters/dflash2.toml"),
            include_str!("../../../recipes/drafters/eagle3.toml"),
        ];
        let mut models = Vec::new();
        for raw in model_tomls {
            if let Ok(r) = toml::from_str::<ModelRecipe>(raw) {
                models.push(r);
            }
        }
        let mut drafters = HashMap::new();
        for raw in drafter_tomls {
            if let Ok(d) = toml::from_str::<DrafterRecipe>(raw) {
                drafters.insert(d.drafter.kind.clone(), d);
            }
        }
        Self { models, drafters }
    }

    pub fn load_dir(&mut self, dir: &Path) -> Result<(), String> {
        if !dir.exists() {
            return Ok(());
        }
        let entries = std::fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("toml") {
                let txt = std::fs::read_to_string(&p)
                    .map_err(|e| format!("read {}: {e}", p.display()))?;
                if let Ok(m) = toml::from_str::<ModelRecipe>(&txt) {
                    self.models.retain(|x| x.model.family != m.model.family);
                    self.models.push(m);
                }
            }
        }
        let ddir = dir.join("drafters");
        if ddir.exists() {
            let dentries =
                std::fs::read_dir(&ddir).map_err(|e| format!("read_dir {}: {e}", ddir.display()))?;
            for entry in dentries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) == Some("toml") {
                    let txt = std::fs::read_to_string(&p)
                        .map_err(|e| format!("read {}: {e}", p.display()))?;
                    if let Ok(d) = toml::from_str::<DrafterRecipe>(&txt) {
                        self.drafters.insert(d.drafter.kind.clone(), d);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn match_architecture(&self, arch: &str) -> Option<&ModelRecipe> {
        self.models
            .iter()
            .find(|r| r.model.match_architectures.iter().any(|a| a.eq_ignore_ascii_case(arch)))
    }
}
