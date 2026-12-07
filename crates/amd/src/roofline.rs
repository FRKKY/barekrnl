use crate::isa::IsaCapabilities;
use barekrnl_core::traits::{DeviceHint, RooflineTelemetry};

/// Live LPDDR5X bandwidth & GTT headroom arbiter preventing NPU/CPU bus contention during GPU M=1 decode.
pub struct RooflineArbiter {
    pub isa: IsaCapabilities,
    pub xdna_ready: bool,
    pub min_gpu_eff_pct: f32,
}

impl RooflineArbiter {
    pub fn new(isa: IsaCapabilities, xdna_ready: bool) -> Self {
        Self {
            isa,
            xdna_ready,
            min_gpu_eff_pct: 80.0,
        }
    }

    pub fn read_gtt_bytes() -> (u64, u64) {
        let used = std::fs::read_to_string("/sys/class/drm/card0/device/mem_info_gtt_used")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let total = std::fs::read_to_string("/sys/class/drm/card0/device/mem_info_gtt_total")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        (used, total)
    }

    pub fn snapshot(&self, dram_bw_gb_s: f32, last_graph_dispatch_us: f32) -> RooflineTelemetry {
        let (gtt_used_bytes, gtt_total_bytes) = Self::read_gtt_bytes();
        let eff = if self.isa.peak_dram_gb_s > 0.0 {
            (dram_bw_gb_s / self.isa.peak_dram_gb_s) * 100.0
        } else {
            0.0
        };
        RooflineTelemetry {
            dram_bw_gb_s,
            dram_bus_eff_pct: eff,
            gpu_cu_busy_pct: eff.min(100.0),
            npu_tile_busy_pct: 0.0,
            gtt_used_bytes,
            gtt_total_bytes,
            last_graph_dispatch_us,
            throttle_npu_heavy: dram_bw_gb_s > 0.0 && eff < self.min_gpu_eff_pct,
        }
    }

    /// Chooses best accelerator while protecting GPU M=1 LPDDR5X saturation.
    pub fn resolve_drafter_device(
        &self,
        hint: DeviceHint,
        batch_tokens: usize,
        gpu_decode_active: bool,
        drafter_fits_npu_sram: bool,
    ) -> DeviceHint {
        match hint {
            DeviceHint::CpuHost => DeviceHint::CpuHost,
            DeviceHint::NpuSram => {
                if self.xdna_ready && (!gpu_decode_active || drafter_fits_npu_sram) {
                    DeviceHint::NpuSram
                } else {
                    DeviceHint::GpuWave32
                }
            }
            DeviceHint::GpuWave32 => DeviceHint::GpuWave32,
            DeviceHint::Auto => {
                if self.xdna_ready && drafter_fits_npu_sram && batch_tokens == 1 {
                    DeviceHint::NpuSram
                } else {
                    DeviceHint::GpuWave32
                }
            }
        }
    }
}
