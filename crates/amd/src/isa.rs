use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AmdIsaFamily {
    Rdna3_5, // gfx1151 (Strix Halo)
    Rdna3,   // gfx110x
    Rdna4,   // gfx120x
    Cdna3,   // gfx942
    Generic,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IsaCapabilities {
    pub gcn_arch_name: String,
    pub family: AmdIsaFamily,
    pub wave_size: u32,
    pub cu_count: u32,
    pub mall_cache_mib: u32,
    pub is_apu_uma: bool,
    pub native_fp8_wmma: bool,
    pub fp8_is_uz: bool,
    pub peak_dram_gb_s: f32,
}

impl IsaCapabilities {
    pub fn from_arch(gcn_arch: &str, cu_count: u32) -> Self {
        let arch_lower = gcn_arch.to_ascii_lowercase();
        if arch_lower.starts_with("gfx1151") {
            Self {
                gcn_arch_name: gcn_arch.to_string(),
                family: AmdIsaFamily::Rdna3_5,
                wave_size: 32,
                cu_count: cu_count.max(40),
                mall_cache_mib: 32,
                is_apu_uma: true,
                native_fp8_wmma: false, // RDNA 3.5 upcasts FP8/MXFP4 in VOPD VALU -> BF16 WMMA
                fp8_is_uz: false,
                peak_dram_gb_s: 256.0, // 256-bit LPDDR5X-8000 theoretical; ~215-225 GB/s practical
            }
        } else if arch_lower.starts_with("gfx12") {
            Self {
                gcn_arch_name: gcn_arch.to_string(),
                family: AmdIsaFamily::Rdna4,
                wave_size: 32,
                cu_count: cu_count.max(32),
                mall_cache_mib: 64,
                is_apu_uma: false,
                native_fp8_wmma: true,
                fp8_is_uz: false,
                peak_dram_gb_s: 640.0,
            }
        } else if arch_lower.starts_with("gfx94") {
            Self {
                gcn_arch_name: gcn_arch.to_string(),
                family: AmdIsaFamily::Cdna3,
                wave_size: 64,
                cu_count: cu_count.max(304),
                mall_cache_mib: 256,
                is_apu_uma: false,
                native_fp8_wmma: true,
                fp8_is_uz: true, // CDNA3 uses E4M3FNUZ
                peak_dram_gb_s: 5300.0,
            }
        } else if arch_lower.starts_with("gfx110") {
            Self {
                gcn_arch_name: gcn_arch.to_string(),
                family: AmdIsaFamily::Rdna3,
                wave_size: 32,
                cu_count: cu_count.max(32),
                mall_cache_mib: 64,
                is_apu_uma: false,
                native_fp8_wmma: false,
                fp8_is_uz: false,
                peak_dram_gb_s: 960.0,
            }
        } else {
            Self {
                gcn_arch_name: gcn_arch.to_string(),
                family: AmdIsaFamily::Generic,
                wave_size: 32,
                cu_count: cu_count.max(16),
                mall_cache_mib: 16,
                is_apu_uma: false,
                native_fp8_wmma: false,
                fp8_is_uz: false,
                peak_dram_gb_s: 256.0,
            }
        }
    }
}
