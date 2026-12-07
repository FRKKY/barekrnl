use std::collections::BTreeSet;
use std::fs;
use std::sync::{Arc, Condvar, Mutex};

#[derive(Debug, Clone)]
pub struct CcdTopology {
    pub ccds: Vec<Vec<usize>>,
    pub l3_bytes_per_ccd: usize,
    pub total_cpus: usize,
}

fn parse_cpu_list(spec: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in spec.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.parse::<usize>(), b.parse::<usize>()) {
                for id in lo..=hi {
                    out.push(id);
                }
            }
        } else if let Ok(id) = p.parse::<usize>() {
            out.push(id);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn parse_size_kb(spec: &str) -> Option<usize> {
    let s = spec.trim();
    if let Some(num) = s.strip_suffix('K') {
        num.parse::<usize>().ok().map(|k| k * 1024)
    } else if let Some(num) = s.strip_suffix('M') {
        num.parse::<usize>().ok().map(|m| m * 1024 * 1024)
    } else {
        s.parse::<usize>().ok()
    }
}

impl CcdTopology {
    /// Auto-probe Linux sysfs L3 shared_cpu_list topology (fallback: split online CPUs in half).
    pub fn probe() -> Self {
        let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();
        let mut l3_bytes_per_ccd = 32 * 1024 * 1024;
        let mut max_cpu = 0usize;

        if let Ok(entries) = fs::read_dir("/sys/devices/system/cpu") {
            for ent in entries.flatten() {
                let name = ent.file_name();
                let s = name.to_string_lossy();
                if let Some(rest) = s.strip_prefix("cpu")
                    && !rest.is_empty()
                    && rest.bytes().all(|b| b.is_ascii_digit())
                {
                    if let Ok(cid) = rest.parse::<usize>() {
                        max_cpu = max_cpu.max(cid + 1);
                    }
                    let l3_dir = ent.path().join("cache/index3");
                    if let Ok(shared) = fs::read_to_string(l3_dir.join("shared_cpu_list")) {
                        let cpus = parse_cpu_list(&shared);
                        if !cpus.is_empty() {
                            seen.insert(cpus);
                        }
                    }
                    if let Ok(sz) = fs::read_to_string(l3_dir.join("size"))
                        && let Some(bytes) = parse_size_kb(&sz)
                    {
                        l3_bytes_per_ccd = bytes;
                    }
                }
            }
        }

        let mut ccds: Vec<Vec<usize>> = seen.into_iter().collect();
        if ccds.is_empty() {
            let n = std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(16);
            let half = (n / 2).max(1);
            ccds.push((0..half).collect());
            if n > half {
                ccds.push((half..n).collect());
            }
            max_cpu = n;
        } else {
            ccds.sort_by_key(|c| c.first().copied().unwrap_or(0));
        }

        Self {
            ccds,
            l3_bytes_per_ccd,
            total_cpus: max_cpu.max(1),
        }
    }

    /// CPUs attached to CCD0 (reserved for `SSD-L3` micro-drafter + Suffix Automaton + hint routers).
    pub fn ccd0_cpus(&self) -> &[usize] {
        self.ccds.first().map(Vec::as_slice).unwrap_or(&[])
    }

    /// CPUs attached to CCD1 (or CCD0 fallback if single-CCD host), reserved for `io_uring` streaming.
    pub fn ccd1_cpus(&self) -> &[usize] {
        if self.ccds.len() > 1 {
            &self.ccds[1]
        } else {
            self.ccd0_cpus()
        }
    }
}

/// Pin the current OS thread to a slice of logical CPU IDs via `sched_setaffinity`.
pub fn pin_current_thread(cpus: &[usize]) -> Result<(), String> {
    if cpus.is_empty() {
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    {
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            let max_bits = std::mem::size_of::<libc::cpu_set_t>() * 8;
            for &cpu in cpus {
                if cpu < max_bits {
                    libc::CPU_SET(cpu, &mut set);
                }
            }
            let rc = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
            if rc != 0 {
                return Err(format!(
                    "sched_setaffinity failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
        }
    }
    Ok(())
}

/// Coordinates Thermodynamic PPT Power Steering: parks CPU worker threads in zero-watt
/// condvar sleep during heavy GPU prefill, and unparks CCD0/CCD1 workers for decode/verify.
#[derive(Clone)]
pub struct PptPowerSteerer {
    state: Arc<(Mutex<bool>, Condvar)>,
}

impl Default for PptPowerSteerer {
    fn default() -> Self {
        Self::new()
    }
}

impl PptPowerSteerer {
    pub fn new() -> Self {
        Self {
            state: Arc::new((Mutex::new(false), Condvar::new())),
        }
    }

    pub fn park_for_prefill(&self) {
        if let Ok(mut parked) = self.state.0.lock() {
            *parked = true;
        }
    }

    pub fn unpark_for_decode(&self) {
        if let Ok(mut parked) = self.state.0.lock() {
            *parked = false;
            self.state.1.notify_all();
        }
    }

    pub fn wait_if_parked(&self) {
        if let Ok(mut parked) = self.state.0.lock() {
            while *parked {
                match self.state.1.wait(parked) {
                    Ok(guard) => parked = guard,
                    Err(_) => break,
                }
            }
        }
    }
}
