use crate::hip_ffi::{HIP_ERROR_NOT_READY, HIP_STREAM_CAPTURE_MODE_RELAXED, HipApi, HipEvent, HipGraph, HipGraphExec, HipStream};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GraphKey {
    pub batch_tokens: usize,
    pub proposal_kind: u16,
    pub kv_seq_bucket: usize,
}

pub struct HipGraphCache {
    api: Arc<HipApi>,
    entries: HashMap<GraphKey, HipGraphExec>,
}

unsafe impl Send for HipGraphCache {}
unsafe impl Sync for HipGraphCache {}

impl HipGraphCache {
    pub fn new(api: Arc<HipApi>) -> Self {
        Self {
            api,
            entries: HashMap::new(),
        }
    }

    pub fn get_or_capture<F>(
        &mut self,
        key: GraphKey,
        stream: HipStream,
        record_fn: F,
    ) -> Result<HipGraphExec, String>
    where
        F: FnOnce(HipStream) -> Result<(), String>,
    {
        if let Some(&exec) = self.entries.get(&key) {
            return Ok(exec);
        }
        self.api.check(
            unsafe { (self.api.hip_stream_begin_capture)(stream, HIP_STREAM_CAPTURE_MODE_RELAXED) },
            "hipStreamBeginCapture",
        )?;
        let res = record_fn(stream);
        let mut graph: HipGraph = std::ptr::null_mut();
        let end_rc = unsafe { (self.api.hip_stream_end_capture)(stream, &mut graph) };
        res?;
        self.api.check(end_rc, "hipStreamEndCapture")?;

        let mut exec: HipGraphExec = std::ptr::null_mut();
        let inst_rc = unsafe {
            (self.api.hip_graph_instantiate)(
                &mut exec,
                graph,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        unsafe { (self.api.hip_graph_destroy)(graph) };
        self.api.check(inst_rc, "hipGraphInstantiate")?;
        self.entries.insert(key, exec);
        Ok(exec)
    }

    pub fn get(&self, key: &GraphKey) -> Option<HipGraphExec> {
        self.entries.get(key).copied()
    }

    pub fn launch(&self, exec: HipGraphExec, stream: HipStream) -> Result<(), String> {
        self.api
            .check(unsafe { (self.api.hip_graph_launch)(exec, stream) }, "hipGraphLaunch")
    }

    pub fn invalidate(&mut self, key: GraphKey) {
        if let Some(exec) = self.entries.remove(&key) {
            unsafe {
                (self.api.hip_graph_exec_destroy)(exec);
            }
        }
    }
}

impl Drop for HipGraphCache {
    fn drop(&mut self) {
        for (_, exec) in self.entries.drain() {
            unsafe {
                (self.api.hip_graph_exec_destroy)(exec);
            }
        }
    }
}

/// Non-blocking fence watchdog preventing daemon hangs on stalled GPU/NPU submissions.
pub fn wait_event_with_watchdog(
    api: &HipApi,
    ev: HipEvent,
    timeout: Duration,
) -> Result<(), String> {
    let start = Instant::now();
    loop {
        let rc = unsafe { (api.hip_event_query)(ev) };
        if rc == 0 {
            return Ok(());
        }
        if rc != HIP_ERROR_NOT_READY {
            return api.check(rc, "hipEventQuery");
        }
        if start.elapsed() > timeout {
            return Err(format!(
                "GPU watchdog timeout after {:?} — fence did not complete; isolating slot",
                timeout
            ));
        }
        std::thread::yield_now();
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutotuneProfile {
    pub gcn_arch: String,
    pub gemv_m1_waves_per_wg: u32,
    pub skinny_wmma_threshold_m: usize,
    pub hipblaslt_prefill_threshold_m: usize,
    pub measured_m1_gb_s: f32,
}

impl AutotuneProfile {
    pub fn cache_path() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        PathBuf::from(home).join(".cache/barekrnl/autotune.json")
    }

    pub fn load_or_default(gcn_arch: &str) -> Self {
        let p = Self::cache_path();
        if let Ok(raw) = std::fs::read_to_string(&p)
            && let Ok(prof) = serde_json::from_str::<Self>(&raw)
            && prof.gcn_arch == gcn_arch
        {
            return prof;
        }
        Self {
            gcn_arch: gcn_arch.to_string(),
            gemv_m1_waves_per_wg: 8,
            skinny_wmma_threshold_m: 2,
            hipblaslt_prefill_threshold_m: 64,
            measured_m1_gb_s: 0.0,
        }
    }

    pub fn save(&self) -> Result<(), String> {
        let p = Self::cache_path();
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let s = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(&p, s).map_err(|e| e.to_string())
    }
}
