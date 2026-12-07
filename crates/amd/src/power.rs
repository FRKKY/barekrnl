use barekrnl_core::mem::topo::PptPowerSteerer as CorePptSteerer;
use std::fs;
use std::path::PathBuf;

/// Dynamic GPU PPT / Package Power Steerer for Strix Halo (gfx1151).
/// Reads sysfs hwmon `power1_average` (microwatts) strictly read-only to bound sustained power
/// during batched speculative verify while keeping speculative draft depth `K` in `[4, 15]`.
#[derive(Clone)]
pub struct GpuPptSteerer {
    hwmon_power_path: Option<PathBuf>,
    target_watts: f32,
    core: CorePptSteerer,
    last_watts: f32,
}

impl GpuPptSteerer {
    pub fn discover(target_watts: f32) -> Self {
        let mut found = None;
        if let Ok(cards) = fs::read_dir("/sys/class/drm") {
            let mut card_dirs: Vec<PathBuf> = cards
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.starts_with("card") && !n.contains('-'))
                })
                .collect();
            card_dirs.sort();
            for card in card_dirs {
                let hwmon_dir = card.join("device/hwmon");
                if let Ok(mons) = fs::read_dir(&hwmon_dir) {
                    let mut mon_dirs: Vec<PathBuf> = mons.flatten().map(|e| e.path()).collect();
                    mon_dirs.sort();
                    for mon in mon_dirs {
                        let p = mon.join("power1_average");
                        if p.exists() {
                            found = Some(p);
                            break;
                        }
                    }
                }
                if found.is_some() {
                    break;
                }
            }
        }
        Self {
            hwmon_power_path: found,
            target_watts: target_watts.max(40.0),
            core: CorePptSteerer::new(),
            last_watts: 0.0,
        }
    }

    pub fn read_watts(&mut self) -> Option<f32> {
        let p = self.hwmon_power_path.as_ref()?;
        let s = fs::read_to_string(p).ok()?;
        let uw = s.trim().parse::<u64>().ok()?;
        let w = (uw as f32) * 1e-6;
        self.last_watts = w;
        Some(w)
    }

    #[inline]
    pub fn last_watts(&self) -> f32 {
        self.last_watts
    }

    #[inline]
    pub fn core(&self) -> &CorePptSteerer {
        &self.core
    }

    /// Adjust speculative draft length `K` in `[min_k, max_k]` using live PPT headroom + acceptance rate.
    pub fn steer_draft_k(&mut self, cur_k: usize, min_k: usize, max_k: usize, accept_ema: f32) -> usize {
        let lo = min_k.max(1);
        let hi = max_k.clamp(lo, 15);
        let base_k = if accept_ema >= 0.80 {
            hi
        } else if accept_ema >= 0.60 {
            ((lo + hi) / 2 + 2).min(hi)
        } else if accept_ema >= 0.35 {
            ((lo + hi) / 2).max(lo)
        } else {
            lo
        };
        if let Some(w) = self.read_watts() {
            if w > self.target_watts * 1.08 {
                return cur_k.saturating_sub(1).max(lo).min(base_k);
            }
            if w < self.target_watts * 0.90 && accept_ema >= 0.70 {
                return (cur_k + 2).min(hi).max(base_k);
            }
        }
        base_k
    }
}
