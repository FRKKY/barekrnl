use crate::hip_ffi::{
    HIP_HOST_MALLOC_MAPPED, HIP_HOST_REGISTER_MAPPED, HIP_HOST_REGISTER_PORTABLE,
    HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE, HIP_R_16F, HIP_R_32F,
    HIP_STREAM_NON_BLOCKING, HIPBLAS_COMPUTE_32F, HIPBLAS_OP_N, HIPBLAS_OP_T,
    HIPBLAS_STATUS_SUCCESS, HIPBLASLT_MATMUL_DESC_TRANSA, HIPBLASLT_MATMUL_DESC_TRANSB,
    HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
    HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, HipApi, HipEvent, HipFunction, HipModule,
    HipStream, HipblasLtApi, HipblasLtHandle, HipblasLtMatmulAlgo, HipblasLtMatmulDesc,
    HipblasLtMatmulHeuristicResult, HipblasLtMatrixLayout,
};
use crate::hip_graph::{AutotuneProfile, GraphKey, HipGraphCache, wait_event_with_watchdog};
use crate::isa::IsaCapabilities;
use crate::roofline::RooflineArbiter;
use crate::xdna::probe_xdna;
use barekrnl_core::mem::uma::{LazyUmaArena, UmaSlab};
use barekrnl_core::traits::{DeviceBackend, DeviceKind, QuantFormat, RooflineTelemetry, UnifiedBuffer};
use std::any::Any;
use std::collections::HashMap;
use std::os::raw::c_void;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Exl3RepackJob {
    pub src: u64,
    pub dst: u64,
    pub a_tiles: u32,
    pub b_tiles: u32,
    pub k2: u32,
    pub mode: u32,
    pub split_k: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Exl3LinJob {
    pub tiles: u64,
    pub x: u64,
    pub suh: u64,
    pub svh: u64,
    pub y: u64,
    pub part: u64,
    pub done: u64,
    pub hc_h: u64,
    pub hc_inj: u64,
    pub z_gate: u64,
    pub in_dim: i32,
    pub out_dim: i32,
    pub k2: i32,
    pub cb_id: i32,
    pub split_k: i32,
    pub hc_streams: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Exl3GemvItem {
    pub job: u32,
    pub s: u32,
    pub b0: u32,
    pub nb: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SgLinJob {
    pub tiles: u64,
    pub xh: u64,
    pub suh: u64,
    pub svh: u64,
    pub partial: u64,
    pub in_dim: i32,
    pub out_dim: i32,
    pub k2: i32,
    pub rows: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MoeBatchJobMeta {
    pub expert_id: i32,
    pub rows: i32,
    pub tok_packed: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SgExpertBases {
    pub g_tr: u64,
    pub g_suh: u64,
    pub g_svh: u64,
    pub g_tr_stride: u64,
    pub g_suh_stride: u64,
    pub g_svh_stride: u64,
    pub u_tr: u64,
    pub u_suh: u64,
    pub u_svh: u64,
    pub u_tr_stride: u64,
    pub u_suh_stride: u64,
    pub u_svh_stride: u64,
    pub d_tr: u64,
    pub d_suh: u64,
    pub d_svh: u64,
    pub d_tr_stride: u64,
    pub d_suh_stride: u64,
    pub d_svh_stride: u64,
    pub top_k: i32,
    pub pad: i32,
}

pub struct HipDevBuf {
    api: Arc<HipApi>,
    pub ptr: u64,
    pub bytes: usize,
    pub host_ptr: Option<*mut u8>,
    owner: Option<Arc<dyn Any + Send + Sync>>,
}

unsafe impl Send for HipDevBuf {}
unsafe impl Sync for HipDevBuf {}

impl HipDevBuf {
    pub fn alloc(api: Arc<HipApi>, bytes: usize) -> Result<Self, String> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let alloc_bytes = bytes.max(256);
        api.check(unsafe { (api.hip_malloc)(&mut ptr, alloc_bytes) }, "hipMalloc")?;
        Ok(Self {
            api,
            ptr: ptr as u64,
            bytes: alloc_bytes,
            host_ptr: None,
            owner: None,
        })
    }

    pub fn alloc_mapped_uma(api: Arc<HipApi>, bytes: usize) -> Result<Self, String> {
        let len = bytes.max(4096).div_ceil(4096) * 4096;
        let mut hptr: *mut c_void = std::ptr::null_mut();
        api.check(
            unsafe { (api.hip_host_malloc)(&mut hptr, len, HIP_HOST_MALLOC_MAPPED) },
            "hipHostMalloc(Mapped)",
        )?;
        let mut dptr: *mut c_void = std::ptr::null_mut();
        api.check(
            unsafe { (api.hip_host_get_device_pointer)(&mut dptr, hptr, 0) },
            "hipHostGetDevicePointer",
        )?;
        let api_drop = api.clone();
        let slab = Arc::new(unsafe {
            UmaSlab::from_raw(
                hptr as *mut u8,
                dptr as u64,
                len,
                None,
                Box::new(move |p| {
                    let _ = (api_drop.hip_host_free)(p as *mut c_void);
                }),
            )?
        });
        Ok(Self {
            api,
            ptr: dptr as u64,
            bytes: len,
            host_ptr: Some(hptr as *mut u8),
            owner: Some(slab),
        })
    }

    pub fn alloc_from_arena(
        api: Arc<HipApi>,
        arena: Arc<LazyUmaArena>,
        bytes: usize,
        align: usize,
    ) -> Result<Self, String> {
        let slice = arena.alloc_slice(bytes, align)?;
        Ok(Self {
            api,
            ptr: slice.dev_ptr,
            bytes: slice.len,
            host_ptr: Some(slice.host_ptr),
            owner: Some(arena),
        })
    }

    pub fn reserve_deferred_from_arena(
        api: Arc<HipApi>,
        arena: Arc<LazyUmaArena>,
        bytes: usize,
        align: usize,
    ) -> Result<(Self, usize, usize), String> {
        let slice = arena.reserve_slice_deferred(bytes, align)?;
        let off = slice.arena_offset;
        let len = slice.len;
        Ok((
            Self {
                api,
                ptr: slice.dev_ptr,
                bytes: slice.len,
                host_ptr: Some(slice.host_ptr),
                owner: Some(arena),
            },
            off,
            len,
        ))
    }

    pub fn upload(&self, src: &[u8]) -> Result<(), String> {
        self.upload_at(0, src)
    }

    pub fn upload_at(&self, byte_offset: usize, src: &[u8]) -> Result<(), String> {
        if byte_offset.saturating_add(src.len()) > self.bytes {
            return Err(format!(
                "HipDevBuf::upload_at overflow: off={byte_offset} len={} cap={}",
                src.len(),
                self.bytes
            ));
        }
        if let Some(hp) = self.host_ptr {
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), hp.add(byte_offset), src.len());
            }
            return Ok(());
        }
        self.api.check(
            unsafe {
                (self.api.hip_memcpy)(
                    (self.ptr + byte_offset as u64) as *mut c_void,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    HIP_MEMCPY_HOST_TO_DEVICE,
                )
            },
            "hipMemcpy H2D",
        )
    }

    pub fn zero_async(&self, stream: HipStream) -> Result<(), String> {
        if let Some(hp) = self.host_ptr {
            unsafe {
                std::ptr::write_bytes(hp, 0, self.bytes);
            }
            return Ok(());
        }
        self.api.check(
            unsafe { (self.api.hip_memset_async)(self.ptr as *mut c_void, 0, self.bytes, stream) },
            "hipMemsetAsync(zero_async)",
        )
    }

    pub fn zero(&self) -> Result<(), String> {
        if let Some(hp) = self.host_ptr {
            unsafe {
                std::ptr::write_bytes(hp, 0, self.bytes);
            }
            return Ok(());
        }
        self.api.check(
            unsafe {
                (self.api.hip_memset_async)(
                    self.ptr as *mut c_void,
                    0,
                    self.bytes,
                    std::ptr::null_mut(),
                )
            },
            "hipMemsetAsync(zero)",
        )?;
        self.api.check(
            unsafe { (self.api.hip_stream_synchronize)(std::ptr::null_mut()) },
            "hipStreamSynchronize(zero)",
        )
    }

    pub fn download(&self, dst: &mut [u8]) -> Result<(), String> {
        if dst.len() > self.bytes {
            return Err("HipDevBuf::download overflow".into());
        }
        if let Some(hp) = self.host_ptr {
            unsafe {
                std::ptr::copy_nonoverlapping(hp, dst.as_mut_ptr(), dst.len());
            }
            return Ok(());
        }
        self.api.check(
            unsafe {
                (self.api.hip_memcpy)(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr as *const c_void,
                    dst.len(),
                    HIP_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "hipMemcpy D2H",
        )
    }

    pub fn upload_async(&self, src: &[u8], stream: HipStream) -> Result<(), String> {
        if src.is_empty() {
            return Ok(());
        }
        if src.len() > self.bytes {
            return Err(format!(
                "HipDevBuf::upload_async overflow: len={} cap={}",
                src.len(),
                self.bytes
            ));
        }
        if let Some(hp) = self.host_ptr {
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), hp, src.len());
            }
            return Ok(());
        }
        self.api.check(
            unsafe {
                (self.api.hip_memcpy_async)(
                    self.ptr as *mut c_void,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    stream,
                )
            },
            "hipMemcpyAsync H2D",
        )
    }

    pub fn download_async(&self, dst: &mut [u8], stream: HipStream) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        if dst.len() > self.bytes {
            return Err(format!(
                "HipDevBuf::download_async overflow: len={} cap={}",
                dst.len(),
                self.bytes
            ));
        }
        if let Some(hp) = self.host_ptr {
            unsafe {
                std::ptr::copy_nonoverlapping(hp, dst.as_mut_ptr(), dst.len());
            }
            return Ok(());
        }
        self.api.check(
            unsafe {
                (self.api.hip_memcpy_async)(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr as *const c_void,
                    dst.len(),
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    stream,
                )
            },
            "hipMemcpyAsync D2H",
        )
    }
}

impl Drop for HipDevBuf {
    fn drop(&mut self) {
        if self.owner.is_none() && self.ptr != 0 {
            unsafe {
                (self.api.hip_free)(self.ptr as *mut c_void);
            }
        }
    }
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct HipblasLtKey {
    m: i32,
    n: i32,
    k: i32,
    batch: i32,
    out_f32: bool,
    stride_a: i64,
    stride_b: i64,
    stride_c: i64,
}

struct HipblasLtPlan {
    desc: HipblasLtMatmulDesc,
    a_layout: HipblasLtMatrixLayout,
    b_layout: HipblasLtMatrixLayout,
    c_layout: HipblasLtMatrixLayout,
    algo: HipblasLtMatmulAlgo,
    ws_bytes: usize,
}

pub struct HipblasLtRunner {
    api: Arc<HipApi>,
    lt: HipblasLtApi,
    handle: HipblasLtHandle,
    workspace: HipDevBuf,
    ev_start: HipEvent,
    ev_stop: HipEvent,
    cache: HashMap<HipblasLtKey, HipblasLtPlan>,
    algo_cache: HashMap<(i32, i32, i32, bool, bool), [u8; 16]>,
}

unsafe impl Send for HipblasLtRunner {}
unsafe impl Sync for HipblasLtRunner {}

impl HipblasLtRunner {
    fn new(api: Arc<HipApi>) -> Result<Self, String> {
        let lt = api
            .hipblaslt
            .ok_or_else(|| "hipBLASLt library not available".to_string())?;
        let mut handle: HipblasLtHandle = std::ptr::null_mut();
        let st = unsafe { (lt.create)(&mut handle) };
        if st != HIPBLAS_STATUS_SUCCESS || handle.is_null() {
            return Err(format!("hipblasLtCreate failed: status={st}"));
        }
        let workspace = match HipDevBuf::alloc(api.clone(), 32 * 1024 * 1024) {
            Ok(w) => w,
            Err(e) => {
                unsafe { (lt.destroy)(handle) };
                return Err(e);
            }
        };
        let mut ev_start: HipEvent = std::ptr::null_mut();
        let mut ev_stop: HipEvent = std::ptr::null_mut();
        if let Err(e) = api
            .check(unsafe { (api.hip_event_create)(&mut ev_start) }, "lt ev_start")
            .and_then(|_| api.check(unsafe { (api.hip_event_create)(&mut ev_stop) }, "lt ev_stop"))
        {
            if !ev_start.is_null() {
                unsafe { (api.hip_event_destroy)(ev_start) };
            }
            unsafe { (lt.destroy)(handle) };
            return Err(e);
        }
        Ok(Self {
            api,
            lt,
            handle,
            workspace,
            ev_start,
            ev_stop,
            cache: HashMap::new(),
            algo_cache: HashMap::new(),
        })
    }

    fn build_plan(
        &mut self,
        key: HipblasLtKey,
        a_ptr: u64,
        b_ptr: u64,
        c_ptr: u64,
        beta: f32,
        stream: HipStream,
    ) -> Result<&HipblasLtPlan, String> {
        if !self.cache.contains_key(&key) {
            let lt = self.lt;
            let mut desc: HipblasLtMatmulDesc = std::ptr::null_mut();
            let st = unsafe { (lt.matmul_desc_create)(&mut desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) };
            if st != HIPBLAS_STATUS_SUCCESS {
                return Err(format!("hipblasLtMatmulDescCreate failed: {st}"));
            }
            let op_t = HIPBLAS_OP_T;
            let op_n = HIPBLAS_OP_N;
            unsafe {
                (lt.matmul_desc_set_attribute)(
                    desc,
                    HIPBLASLT_MATMUL_DESC_TRANSA,
                    &op_t as *const _ as *const c_void,
                    std::mem::size_of::<i32>(),
                );
                (lt.matmul_desc_set_attribute)(
                    desc,
                    HIPBLASLT_MATMUL_DESC_TRANSB,
                    &op_n as *const _ as *const c_void,
                    std::mem::size_of::<i32>(),
                );
            }

            let out_dtype = if key.out_f32 { HIP_R_32F } else { HIP_R_16F };
            let mut a_layout: HipblasLtMatrixLayout = std::ptr::null_mut();
            let mut b_layout: HipblasLtMatrixLayout = std::ptr::null_mut();
            let mut c_layout: HipblasLtMatrixLayout = std::ptr::null_mut();
            let st_a = unsafe {
                (lt.matrix_layout_create)(
                    &mut a_layout,
                    HIP_R_16F,
                    key.k as u64,
                    key.n as u64,
                    key.k as i64,
                )
            };
            let st_b = unsafe {
                (lt.matrix_layout_create)(
                    &mut b_layout,
                    HIP_R_16F,
                    key.k as u64,
                    key.m as u64,
                    key.k as i64,
                )
            };
            let st_c = unsafe {
                (lt.matrix_layout_create)(
                    &mut c_layout,
                    out_dtype,
                    key.n as u64,
                    key.m as u64,
                    key.n as i64,
                )
            };
            if st_a != HIPBLAS_STATUS_SUCCESS
                || st_b != HIPBLAS_STATUS_SUCCESS
                || st_c != HIPBLAS_STATUS_SUCCESS
            {
                unsafe {
                    if !c_layout.is_null() {
                        (lt.matrix_layout_destroy)(c_layout);
                    }
                    if !b_layout.is_null() {
                        (lt.matrix_layout_destroy)(b_layout);
                    }
                    if !a_layout.is_null() {
                        (lt.matrix_layout_destroy)(a_layout);
                    }
                    (lt.matmul_desc_destroy)(desc);
                }
                return Err(format!(
                    "hipblasLtMatrixLayoutCreate failed: {st_a}/{st_b}/{st_c}"
                ));
            }

            if key.batch > 1 {
                let batch = key.batch;
                for (lay, stride) in [
                    (a_layout, key.stride_a),
                    (b_layout, key.stride_b),
                    (c_layout, key.stride_c),
                ] {
                    unsafe {
                        (lt.matrix_layout_set_attribute)(
                            lay,
                            HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                            &batch as *const _ as *const c_void,
                            std::mem::size_of::<i32>(),
                        );
                        (lt.matrix_layout_set_attribute)(
                            lay,
                            HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                            &stride as *const _ as *const c_void,
                            std::mem::size_of::<i64>(),
                        );
                    }
                }
            }

            let akey = (key.n, key.k, key.batch, key.out_f32, key.m >= 2048);
            let mut pref: *mut c_void = std::ptr::null_mut();
            let max_ws: u64 = self.workspace.bytes as u64;
            let mut heur = [HipblasLtMatmulHeuristicResult::default(); 32];
            let mut ret_cnt: i32 = 0;
            let st_p = unsafe { (lt.matmul_pref_create)(&mut pref) };
            if st_p == HIPBLAS_STATUS_SUCCESS {
                unsafe {
                    (lt.matmul_pref_set_attribute)(
                        pref,
                        HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                        &max_ws as *const _ as *const c_void,
                        std::mem::size_of::<u64>(),
                    );
                    (lt.matmul_algo_get_heuristic)(
                        self.handle,
                        desc,
                        a_layout,
                        b_layout,
                        c_layout,
                        c_layout,
                        pref,
                        heur.len() as i32,
                        heur.as_mut_ptr(),
                        &mut ret_cnt,
                    );
                    (lt.matmul_pref_destroy)(pref);
                }
            }
            if ret_cnt <= 0 {
                unsafe {
                    (lt.matrix_layout_destroy)(c_layout);
                    (lt.matrix_layout_destroy)(b_layout);
                    (lt.matrix_layout_destroy)(a_layout);
                    (lt.matmul_desc_destroy)(desc);
                }
                return Err(format!(
                    "hipblasLtMatmulAlgoGetHeuristic found 0 algos for m={} n={} k={} b={}",
                    key.m, key.n, key.k, key.batch
                ));
            }

            let n_cand = (ret_cnt as usize).min(heur.len());
            let (best_algo, best_ws) = if let Some(&saved_data) = self.algo_cache.get(&akey) {
                if let Some(hit) = heur[..n_cand].iter().find(|h| {
                    h.state == HIPBLAS_STATUS_SUCCESS
                        && h.workspace_size <= self.workspace.bytes
                        && h.algo.data == saved_data
                }) {
                    (hit.algo, hit.workspace_size)
                } else {
                    (heur[0].algo, heur[0].workspace_size.min(self.workspace.bytes))
                }
            } else {
                let mut algo = heur[0].algo;
                let mut ws = heur[0].workspace_size.min(self.workspace.bytes);
                let skip_tune = key.m <= 256 || (key.batch == 1 && key.n <= 16);
                if n_cand > 1 && !skip_tune {
                    let is_big = key.m >= 4096;
                    let use_mtune = key.m > 8192 || (!is_big && key.m > 1024);
                    let m_tune = if is_big {
                        key.m.min(8192)
                    } else {
                        key.m.min(1024)
                    };
                    let out_dtype_tune = if key.out_f32 { HIP_R_32F } else { HIP_R_16F };
                    let mut b_tune_layout: HipblasLtMatrixLayout = std::ptr::null_mut();
                    let mut c_tune_layout: HipblasLtMatrixLayout = std::ptr::null_mut();
                    let (tune_b_lay, tune_c_lay) = if use_mtune {
                        let st_bt = unsafe {
                            (lt.matrix_layout_create)(
                                &mut b_tune_layout,
                                HIP_R_16F,
                                key.k as u64,
                                m_tune as u64,
                                key.k as i64,
                            )
                        };
                        let st_ct = unsafe {
                            (lt.matrix_layout_create)(
                                &mut c_tune_layout,
                                out_dtype_tune,
                                key.n as u64,
                                m_tune as u64,
                                key.n as i64,
                            )
                        };
                        if st_bt == HIPBLAS_STATUS_SUCCESS && st_ct == HIPBLAS_STATUS_SUCCESS {
                            if key.batch > 1 {
                                let batch = key.batch;
                                let stride_c_tune = if beta != 0.0 {
                                    (m_tune as i64) * (key.n as i64)
                                } else {
                                    key.stride_c
                                };
                                for (lay, stride) in [
                                    (b_tune_layout, key.stride_b),
                                    (c_tune_layout, stride_c_tune),
                                ] {
                                    unsafe {
                                        (lt.matrix_layout_set_attribute)(
                                            lay,
                                            HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                            &batch as *const _ as *const c_void,
                                            std::mem::size_of::<i32>(),
                                        );
                                        (lt.matrix_layout_set_attribute)(
                                            lay,
                                            HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                            &stride as *const _ as *const c_void,
                                            std::mem::size_of::<i64>(),
                                        );
                                    }
                                }
                            }
                            (b_tune_layout, c_tune_layout)
                        } else {
                            unsafe {
                                if !c_tune_layout.is_null() {
                                    (lt.matrix_layout_destroy)(c_tune_layout);
                                }
                                if !b_tune_layout.is_null() {
                                    (lt.matrix_layout_destroy)(b_tune_layout);
                                }
                            }
                            b_tune_layout = std::ptr::null_mut();
                            c_tune_layout = std::ptr::null_mut();
                            (b_layout, c_layout)
                        }
                    } else {
                        (b_layout, c_layout)
                    };

                    // If caller has beta != 0, use an isolated temp C buffer during timing so c_ptr is never corrupted.
                    let bench_tmp = if beta != 0.0 {
                        let elem = if key.out_f32 { 4usize } else { 2usize };
                        let bytes = (key.batch as usize) * (m_tune as usize) * (key.n as usize) * elem;
                        HipDevBuf::alloc(self.api.clone(), bytes.max(64)).ok()
                    } else {
                        None
                    };
                    if beta == 0.0 || bench_tmp.is_some() {
                        let bench_c = bench_tmp.as_ref().map(|b| b.ptr).unwrap_or(c_ptr);
                        let one_f32: f32 = 1.0;
                        let zero_f32: f32 = 0.0;
                        let mut best_ms = f32::INFINITY;
                        let max_cand = if is_big { 24 } else { 8 };
                        for h in heur.iter().take(n_cand.min(max_cand)) {
                            if h.state != HIPBLAS_STATUS_SUCCESS || h.workspace_size > self.workspace.bytes {
                                continue;
                            }
                            let st_w = unsafe {
                                (lt.matmul)(
                                    self.handle,
                                    desc,
                                    &one_f32 as *const _ as *const c_void,
                                    a_ptr as *const c_void,
                                    a_layout,
                                    b_ptr as *const c_void,
                                    tune_b_lay,
                                    &zero_f32 as *const _ as *const c_void,
                                    bench_c as *const c_void,
                                    tune_c_lay,
                                    bench_c as *mut c_void,
                                    tune_c_lay,
                                    &h.algo,
                                    self.workspace.ptr as *mut c_void,
                                    h.workspace_size,
                                    stream,
                                )
                            };
                            if st_w != HIPBLAS_STATUS_SUCCESS {
                                continue;
                            }
                            let n_iters = if is_big { 2 } else { 1 };
                            let _ = unsafe { (self.api.hip_event_record)(self.ev_start, stream) };
                            let mut st_i = HIPBLAS_STATUS_SUCCESS;
                            for _ in 0..n_iters {
                                st_i = unsafe {
                                    (lt.matmul)(
                                        self.handle,
                                        desc,
                                        &one_f32 as *const _ as *const c_void,
                                        a_ptr as *const c_void,
                                        a_layout,
                                        b_ptr as *const c_void,
                                        tune_b_lay,
                                        &zero_f32 as *const _ as *const c_void,
                                        bench_c as *const c_void,
                                        tune_c_lay,
                                        bench_c as *mut c_void,
                                        tune_c_lay,
                                        &h.algo,
                                        self.workspace.ptr as *mut c_void,
                                        h.workspace_size,
                                        stream,
                                    )
                                };
                                if st_i != HIPBLAS_STATUS_SUCCESS {
                                    break;
                                }
                            }
                            if st_i != HIPBLAS_STATUS_SUCCESS {
                                continue;
                            }
                            let _ = unsafe { (self.api.hip_event_record)(self.ev_stop, stream) };
                            let _ = unsafe { (self.api.hip_event_synchronize)(self.ev_stop) };
                            let mut ms = f32::INFINITY;
                            let _ = unsafe { (self.api.hip_event_elapsed_time)(&mut ms, self.ev_start, self.ev_stop) };
                            ms /= n_iters as f32;
                            if ms < best_ms {
                                best_ms = ms;
                                algo = h.algo;
                                ws = h.workspace_size;
                            }
                        }
                        if use_mtune && !best_ms.is_finite() {
                            algo = heur[0].algo;
                            ws = heur[0].workspace_size.min(self.workspace.bytes);
                        }
                    }
                    if !c_tune_layout.is_null() {
                        unsafe {
                            (lt.matrix_layout_destroy)(c_tune_layout);
                        }
                    }
                    if !b_tune_layout.is_null() {
                        unsafe {
                            (lt.matrix_layout_destroy)(b_tune_layout);
                        }
                    }
                }
                self.algo_cache.insert(akey, algo.data);
                (algo, ws)
            };

            self.cache.insert(
                key,
                HipblasLtPlan {
                    desc,
                    a_layout,
                    b_layout,
                    c_layout,
                    algo: best_algo,
                    ws_bytes: best_ws,
                },
            );
        }
        Ok(self.cache.get(&key).expect("plan inserted"))
    }
}

impl Drop for HipblasLtRunner {
    fn drop(&mut self) {
        let lt = self.lt;
        for (_, plan) in self.cache.drain() {
            unsafe {
                (lt.matrix_layout_destroy)(plan.c_layout);
                (lt.matrix_layout_destroy)(plan.b_layout);
                (lt.matrix_layout_destroy)(plan.a_layout);
                (lt.matmul_desc_destroy)(plan.desc);
            }
        }
        if !self.ev_stop.is_null() {
            unsafe {
                (self.api.hip_event_destroy)(self.ev_stop);
            }
        }
        if !self.ev_start.is_null() {
            unsafe {
                (self.api.hip_event_destroy)(self.ev_start);
            }
        }
        if !self.handle.is_null() {
            unsafe {
                (lt.destroy)(self.handle);
            }
        }
    }
}

pub struct HipRuntime {
    pub api: Arc<HipApi>,
    pub isa: IsaCapabilities,
    pub stream: HipStream,
    pub aux_stream: HipStream,
    pub modules: Vec<HipModule>,
    pub funcs: HashMap<String, HipFunction>,
    pub graphs: Mutex<HipGraphCache>,
    pub autotune: AutotuneProfile,
    pub arbiter: RooflineArbiter,
    pub hipblaslt: Mutex<Option<HipblasLtRunner>>,
}

unsafe impl Send for HipRuntime {}
unsafe impl Sync for HipRuntime {}

impl HipRuntime {
    pub fn init(hsaco_dir: Option<&Path>) -> Result<Arc<Self>, String> {
        let api = HipApi::load()?;
        let count = api.device_count()?;
        if count <= 0 {
            return Err("no HIP devices detected".into());
        }
        api.check(unsafe { (api.hip_set_device)(0) }, "hipSetDevice(0)")?;
        let name = api.device_name(0)?;
        let cu = api.multiprocessor_count(0) as u32;
        let isa = IsaCapabilities::from_arch(&name, cu);

        let mut stream: HipStream = std::ptr::null_mut();
        api.check(unsafe { (api.hip_stream_create)(&mut stream) }, "hipStreamCreate")?;

        let mut least_prio = 0;
        let mut greatest_prio = 0;
        let _ = unsafe {
            (api.hip_device_get_stream_priority_range)(&mut least_prio, &mut greatest_prio)
        };
        let mut aux_stream: HipStream = std::ptr::null_mut();
        api.check(
            unsafe {
                (api.hip_stream_create_with_priority)(
                    &mut aux_stream,
                    HIP_STREAM_NON_BLOCKING,
                    greatest_prio,
                )
            },
            "hipStreamCreateWithPriority",
        )?;

        let dir = resolve_hsaco_dir(hsaco_dir)?;

        let mut modules = Vec::new();
        let mut funcs = HashMap::new();
        let spec_modules = [
            ("gemv_m1.hsaco", &["gemv_m1_f32", "gemv_m1_bf16", "gemv_m1_q8_0", "gemv_m1_q4_k", "gemv_m1_q6_k", "gemv_m1_mxfp4", "gemv_m1_fp8"][..]),
            (
                "exl3_gemv.hsaco",
                &[
                    "hadamard128_in_batch_f16",
                    "hadamard128_in_f16",
                    "hadamard128_scale_f32",
                    "exl3_gemv_k3_mul1",
                    "exl3_gemv_k4_mul1",
                    "exl3_gemv_k5_mul1",
                    "exl3_gemv_k6_mul1",
                    "exl3_gemv_k8_mul1",
                    "exl3_gemv_k4_mul24",
                    "exl3_gemv_k6_mul24",
                    "exl3_gemv_m1_generic",
                    "exl3_gemv_f_k3_mul1",
                    "exl3_gemv_f_k4_mul1",
                    "exl3_gemv_f_k5_mul1",
                    "exl3_gemv_f_k6_mul1",
                    "exl3_gemv_f_k8_mul1",
                    "exl3_gemv_f_k4_mul24",
                    "exl3_gemv_f_k6_mul24",
                    "exl3_gemv_f_m1_generic",
                    "exl3_gemv_pair_f_k6_mul1",
                    "exl3_gemv_pair_f_k4_mul1",
                    "moe_hadamard128_in_f16",
                    "moe_exl3_gemv_k4_mul1",
                    "moe_exl3_gemv_k6_mul1",
                    "moe_exl3_gate_up_k4_mul1",
                    "moe_exl3_gemv_generic",
                    "moe_exl3_f_gemv_k4_mul1",
                    "moe_exl3_f_gemv_k6_mul1",
                    "moe_exl3_f_gate_up_k4_mul1",
                    "moe_exl3_f_gemv_generic",
                    "moe_swiglu_wht_f16",
                    "moe_shared_swiglu_wht_f16",
                    "moe_down_wht_combine_f32",
                    "moe_down_wht_combine_v2_f32",
                    "exl3_ring_flow_f",
                    "moe_sg_prep_r1_f32",
                    "moe_sg_decode_r1_f32",
                    "moe_sg_decode_r2_f32",
                    "moe_sg_decode_r3_f32",
                    "moe_sg_decode_r3_dyn_f32",
                    "moe_sg_xh_and_prep_r1_f16",
                    "moe_down_combine_hc_write_f32",
                    "moe_down_combine_hc_write_dyn_f32",
                    "hadamard128_in_m_f16",
                    "exl3_ring_flow_m4_f",
                    "exl3_ring_flow_m6_f",
                    "exl3_ring_flow_m8_f",
                    "exl3_ring_coop_m4_f",
                    "exl3_ring_coop_m6_f",
                    "exl3_ring_coop_m8_f",
                    "exl3_sg_dense_m4_f",
                    "exl3_sg_dense_m6_f",
                    "exl3_sg_dense_m8_f",
                    "exl3_gemm_front8_m_f32",
                    "exl3_gemm_front8_splitk_f32",
                    "reduce_splitk_f32",
                    "moe_group_experts_m_k",
                    "moe_group_experts_m64_k",
                    "moe_route_and_group_m_f32",
                    "moe_sg_xh_and_prep_m_f16",
                    "moe_sg_decode_m_f32",
                    "moe_sg_decode_m4_f32",
                    "moe_sg_decode_m8_f32",
                    "moe_sg_decode_k5_k8_m4_f32",
                    "moe_sg_decode_k5_k8_m8_f32",
                    "moe_down_combine_hc_write_m_f32",
                    "lookahead_init_k",
                    "lookahead_reset_k",
                    "lookahead_stop_k",
                    "lookahead_hold_k",
                ][..],
            ),
            (
                "qwen4_ops.hsaco",
                &[
                    "gemv_m1_f16",
                    "gemv_f16_part_f32",
                    "gemv_q8_64_part_f32",
                    "embed_tile_bf16_to_f32",
                    "hc_norm_streams_f32",
                    "hc_write_norm_f32",
                    "hc_down_inject_q8_f32",
                    "hc_down_inject_q8_part_f32",
                    "hc_down_inject_q4_part_f32",
                    "hc_up_mix_q8_f32",
                    "hc_up_mix_q8_packed_f32",
                    "hc_up_mix_q4_packed_f32",
                    "hc_write_f32",
                    "ple_score_u_f32",
                    "ple_conv_add_f32",
                    "gdn_conv_silu_f32",
                    "gdn_step_full_f32",
                    "gdn_step_full_v2_f32",
                    "gdn_step_full_v2_nogate_f32",
                    "gdn_step_full_v2_f16state_f32",
                    "gdn_step_full_v2_bf16state_f32",
                    "qsa_prep_cache_f32",
                    "qsa_prep_cache_f16kv_f32",
                    "qsa_score_blocks_f32",
                    "qsa_attend_gated_f32",
                    "qsa_attend_gated_f16kv_f32",
                    "moe_route_topk_f32",
                    "moe_route_topk_v2_f32",
                    "moe_route_topk_adaptive_f32",
                    "argmax_partial_f32",
                    "argmax_final_f32",
                    "argmax_top2_partial_f32",
                    "argmax_top2_final_f32",
                    "embed_tokens_m_f32",
                    "ple_score_u_m_f32",
                    "ple_score_u_m_f16kv_f32",
                    "ple_conv_apply_m_f32",
                    "ple_conv_apply_m_meta_f32",
                    "ple_hist_commit_k_f32",
                    "ple_hist_commit_branch_f32",
                    "ple_conv_apply_prefill_f32",
                    "hc_down_inject_q8_m_f32",
                    "hc_down_inject_q8_m6_f32",
                    "hc_down_inject_q8_m8_f32",
                    "hc_down_inject_q8_lds_m4_f32",
                    "hc_down_inject_q8_lds_m6_f32",
                    "hc_down_inject_q8_lds_m8_f32",
                    "hc_down_inject_q8_wmma_m8_f32",
                    "hc_up_mix_q8_packed_wmma_m8_f32",
                    "hc_pack_fn_q8_frag_k",
                    "hc_pack_up_q8_frag_k",
                    "hc_w2_q8_m8_f32",
                    "hc_w2_q8_m8_d2048_l256_f32",
                    "hc_w2_down_mid_q8_m8_f32",
                    "hc_w2_up_q8_m8_f32",
                    "hc_w2_down_mid_q8_m8_d2048_l256_f32",
                    "hc_w2_up_q8_m8_d2048_l256_f32",
                    "hc_q8_dots_d2048_l256_r1_f32",
                    "hc_q8_dots_d2048_l256_r2_f32",
                    "hc_q8_dots_d2048_l256_r3_f32",
                    "hc_q8_dots_d2048_l256_r4_f32",
                    "hc_q8_dots_d2048_l256_r8_f32",
                    "hc_q8_mix_d2048_l256_r1_f32",
                    "hc_q8_mix_d2048_l256_r2_f32",
                    "hc_q8_mix_d2048_l256_r3_f32",
                    "hc_q8_mix_d2048_l256_r4_f32",
                    "hc_q8_mix_d2048_l256_r8_f32",
                    "hc_down_frag_wmma_m8_f32",
                    "hc_down_frag_wmma_hi_m8_f32",
                    "hc_mid_frag_m8_f32",
                    "hc_up_frag_wmma_m8_f32",
                    "hc_up_frag_wmma_hi_m8_f32",
                    "hc_down_frag_wmma_gen_m8_f32",
                    "hc_down_frag_wmma_hi_gen_m8_f32",
                    "hc_mid_frag_gen_m8_f32",
                    "hc_up_frag_wmma_gen_m8_f32",
                    "hc_up_frag_wmma_hi_gen_m8_f32",
                    "hc_mid_up_frag_wmma_m8_f32",
                    "hc_down_bw_m8_f32",
                    "hc_mid_bw_m8_f32",
                    "hc_up_bw_m8_f32",
                    "hc_down_bw_d2048_m8_f32",
                    "hc_mid_bw_d2048_m8_f32",
                    "hc_up_bw_d2048_m8_f32",
                    "hc_pack_h_f16_ss_m_f32",
                    "hc_down_inject_q8_f16x_m4_f32",
                    "hc_down_inject_q8_f16x_m6_f32",
                    "hc_down_inject_q8_f16x_m8_f32",
                    "hc_down_inject_q4_m_f32",
                    "hc_down_inject_q4_m6_f32",
                    "hc_down_inject_q4_m8_f32",
                    "hc_up_mix_q8_packed_m_f32",
                    "hc_up_mix_q8_packed_m4_f32",
                    "hc_up_mix_q8_packed_m6_f32",
                    "hc_up_mix_q8_packed_m8_f32",
                    "hc_fused_q8_m4_f32",
                    "hc_fused_q8_m6_f32",
                    "hc_fused_q8_m8_f32",
                    "hc_up_mix_q8_packed_d16_m4_f32",
                    "hc_up_mix_q8_packed_d16_m6_f32",
                    "hc_up_mix_q8_packed_d16_m8_f32",
                    "hc_up_mix_q4_packed_m_f32",
                    "hc_up_mix_q4_packed_m4_f32",
                    "hc_up_mix_q4_packed_m6_f32",
                    "hc_up_mix_q4_packed_m8_f32",
                    "gemv_f16_m_part_f32",
                    "gemv_f16_m8_part_f32",
                    "gemv_f16_m_part_bank_f32",
                    "gemv_f16_m8_part_bank_f32",
                    "gemv_q8_64_m_part_f32",
                    "gemv_q8_64_m8_part_f32",
                    "moe_route_topk_m_f32",
                    "moe_route_topk_m_f16_k",
                    "moe_route_topk512_w32_f16_k",
                    "gdn_conv_silu_m_f32",
                    "gdn_conv_silu_m_meta_f32",
                    "gdn_conv_silu_m_meta_bank_f32",
                    "gdn_conv_commit_k_f32",
                    "gdn_conv_commit_branch_f32",
                    "gdn_conv_commit_meta_f32",
                    "gdn_conv_commit_all_f32",
                    "gdn_step_verify_m_f32",
                    "gdn_step_verify_m_f16state_f32",
                    "gdn_step_verify_m_bf16state_f32",
                    "gdn_step_verify_deferred_m_f32",
                    "gdn_step_verify_deferred_m_f16state_f32",
                    "gdn_step_verify_deferred_m_bf16state_f32",
                    "gdn_verify_fused_m_f32",
                    "gdn_verify_fused_m_f16state_f32",
                    "gdn_verify_fused_m_bf16state_f32",
                    "gdn_verify_rolesplit_bf16_f32",
                    "gdn_verify_rolesplit_cohort_bf16_f32",
                    "warm_device_pages_k",
                    "gdn_step_commit_k_f32",
                    "gdn_step_commit_k_f16state_f32",
                    "gdn_step_commit_k_bf16state_f32",
                    "qsa_prep_cache_m_f32",
                    "qsa_prep_cache_m_meta_f32",
                    "qsa_prep_cache_m_f16kv_f32",
                    "qsa_prep_cache_m_meta_f16kv_f32",
                    "qsa_attend_verify_m_f32",
                    "qsa_attend_verify_m_meta_f32",
                    "qsa_attend_verify_m_f16kv_f32",
                    "qsa_attend_verify_m_meta_f16kv_f32",
                    "qsa_attend_verify_m_legacy_f16kv_f32",
                    "qsa_attend_verify_m_meta_legacy_f16kv_f32",
                    "qsa_attend_split_f16kv_m_f32",
                    "qsa_attend_split_f16kv_m_meta_f32",
                    "qsa_attend_split_reduce_m_f32",
                    "qsa_select_positions_m_f32",
                    "qsa_select_positions_m_meta_f32",
                    "mtp_fuse_norm_f32",
                    "mtp_fuse_norm_meta_f32",
                    "mtp_fuse_norm_m_f32",
                    "mtp_add_stream_embed_f32",
                    "mtp_add_stream_embed_m_f32",
                    "mtp_advance_meta_f32",
                    "gemv_q2_128_lmhead_f32",
                    "gemv_q2_128_lmhead_m_f32",
                    "gemv_f16_f16in_m8_f32",
                    "gemv_q8_64_f16in_m8_f32",
                    "gemv_q8_64_f16in_m16_f32",
                    "gemv_q8_64_f16in_b8_f32",
                    "gemv_q4_64_f16in_m1_f32",
                    "gemv_q4_64_f16in_m2_f32",
                    "gemv_q4_64_f16in_m3_f32",
                    "gemv_q4_64_f16in_m4_f32",
                    "gemv_q4_64_f16in_m5_f32",
                    "gemv_q4_64_f16in_m6_f32",
                    "gemv_q4_64_f16in_m7_f32",
                    "gemv_q4_64_f16in_m8_f32",
                    "gemv_q4_64_f16in_m10_f32",
                    "gemv_q4_64_f16in_m12_f32",
                    "gemv_q4_64_f16in_m16_f32",
                    "gemv_q4_64_f16in_b8_f32",
                    "q2_block_top8_f32",
                    "argmax_partial_m_f32",
                    "verify_greedy_from_argmax_m",
                    "argmax_m_from_partial_f32",
                    "steering_apply_hc_f32",
                    "steering_apply_hc_f16",
                    "lora_a_f16_f32",
                    "lora_b_add_f16_f32",
                    "loop_enter_f32",
                    "loop_mix_f32",
                    "loop_blend_exit_f32",
                    "dflash_tap_hc_mean_f32",
                    "dflash_tap_copy_f32",
                    "dflash_rmsnorm_f32_f16",
                    "dflash_f32_to_f16",
                    "dflash_residual_add_f32",
                    "dflash_grouped_conv_f32",
                    "dflash_qk_norm_rope_store_f32",
                    "dflash_qk_norm_rope_store_meta_f32",
                    "dflash_swa_gqa_f32",
                    "dflash_swa_gqa_meta_f32",
                    "dflash_swiglu_f32_f16",
                    "dflash_topk16_stage1_f32",
                    "dflash_topk16_stage2_f32",
                    "dflash_candidate_select_f32",
                    "vit_layernorm_f32_to_f16",
                    "vit_add_bias_pos_f32",
                    "vit_add_bias_residual_f32",
                    "vit_bias_gelu_tanh_f16",
                    "vit_bias_gelu_erf_f16",
                    "vit_bias_f16_to_f32",
                    "vit_qk_bias_rope_2d_f32",
                    "vit_attn_bidirectional_f32",
                    "scatter_vision_embeds_f32",
                ][..],
            ),
            (
                "nvfp4_bpsp.hsaco",
                &[
                    "nvfp4_repack_planes_k",
                    "nvfp4_bpsp_gemv_k",
                    "nvfp4_bpsp_gemm_m_k",
                    "ggml_nvfp4_gemv_m_k",
                    "ggml_nvfp4_latent_moe_gu_swiglu_k",
                    "ggml_nvfp4_latent_moe_down_k",
                    "q8_0_latent_down_f32_k",
                    "q8_0_latent_up_combine_k",
                    "edge0_hc_norm_f32_k",
                    "edge0_hc_act_f32_k",
                    "edge0_hc_mix_f32_k",
                    "edge0_gdn_step_full_f32",
                ][..],
            ),
            ("gemm_skinny.hsaco", &["gemm_skinny_bf16", "gemm_skinny_wmma16_bf16"][..]),
            ("gemm_prefill.hsaco", &["gemm_prefill_bf16_wmma"][..]),
            ("flash_attn.hsaco", &["flash_attn_decode_bf16", "flash_attn_verify_mask_bf16"][..]),
            ("ops_fused.hsaco", &["rmsnorm_f32", "residual_rmsnorm_f32", "rope_fp32", "swiglu_f32", "geglu_f32"][..]),
            ("gdn_mamba.hsaco", &["gdn_step_verify_f32"][..]),
            (
                "tile_loaders.hsaco",
                &[
                    "tile_gemm_m8_q8_0_f32",
                    "tile_gemm_m8_q4_k_f32",
                    "tile_gemm_m8_q6_k_f32",
                    "tile_gemm_m8_f16_f32",
                    "tile_gemm_m8_bf16_f32",
                    "tile_gemm_m8_fp8_fn_f32",
                    "tile_gemm_m8_fp8_fnuz_f32",
                    "tile_gemm_m1_q8_0_f32",
                    "tile_gemm_m1_q6_k_f32",
                    "tile_gemm_m1_bf16_f32",
                    "tile_gemm_m2_q8_0_f32",
                    "tile_gemm_m2_q6_k_f32",
                    "tile_gemm_m2_bf16_f32",
                    "tile_gemm_m4_q8_0_f32",
                    "tile_gemm_m4_q6_k_f32",
                    "tile_gemm_m4_bf16_f32",
                    "tile_moe_grouped_q8_0_f32",
                    "tile_moe_grouped_q4_k_f32",
                    "tile_moe_grouped_q6_k_f32",
                    "tile_moe_grouped_f16_f32",
                    "tile_moe_grouped_bf16_f32",
                    "tile_moe_grouped_fp8_fn_f32",
                    "moe_gguf_gate_up_q6_k_f32",
                    "moe_gguf_gate_up_q8_0_f32",
                    "moe_gguf_down_combine_q6_k_f32",
                    "moe_gguf_down_combine_q8_0_f32",
                    "gguf_dequant_f16_k",
                    "gguf_unwht128_f16_m_k",
                    "gguf_hc_inject_m_k",
                ][..],
            ),
            ("verify_sample.hsaco", &["verify_block_greedy_or_stochastic"][..]),
            (
                "exl3_repack.hsaco",
                &[
                    "exl3_repack_tile_k",
                    "exl3_repack_batch_k",
                    "hc_quantize_q8_64_k",
                    "hc_quantize_q8_32_up_packed_k",
                    "build_rademacher128_hint_router_k",
                    "quantize_f16_to_q8_64_i8_k",
                    "hc_quantize_q4_64_k",
                    "hc_quantize_q4_32_up_packed_k",
                ][..],
            ),
            (
                "exl3_wmma_prefill.hsaco",
                &[
                    "hadamard128_in_prefill_f16",
                    "hadamard128_in_packed_f16_k",
                    "hadamard128_in2_f16_k",
                    "hadamard128_in4_f16_k",
                    "exl3_wmma_dense_f32",
                    "exl3_wmma_dense_192_k",
                    "exl3_wmma_dense_w128_k",
                    "exl3_wmma_m16_f32",
                    "moe_bucket_sort_k",
                    "moe_merge_tiles_64_to_192_k",
                    "moe_build_inv_map_k",
                    "moe_prep_xh_f16_k",
                    "moe_prep_xh_packed_f16_k",
                    "moe_prep_xh_row_f16_k",
                    "moe_prep_xh_sorted_p_f16_k",
                    "exl3_wmma_moe_gate_k",
                    "exl3_wmma_moe_up_swiglu_k",
                    "exl3_wmma_moe_down_scatter_k",
                    "exl3_wmma_moe_gate_128_k",
                    "exl3_wmma_moe_up_swiglu_128_k",
                    "exl3_wmma_moe_down_scatter_128_k",
                    "exl3_wmma_moe_gate_up_swiglu_64_k",
                    "exl3_wmma_moe_down_atomic_64_k",
                    "exl3_wmma_moe_fused_gu_64x128_k",
                    "exl3_wmma_moe_fused_gu_192x128_k4_k",
                    "exl3_wmma_moe_gate_192_k",
                    "exl3_wmma_moe_up_swiglu_192_k",
                    "exl3_wmma_moe_down_192_k",
                    "exl3_wmma_moe_down_192_k4_k",
                    "exl3_wmma_moe_pair_192_k4_k",
                    "exl3_wmma_moe_fx_gate_192_k4_k",
                    "exl3_wmma_moe_fx_up_swiglu_192_k4_k",
                    "exl3_wmma_moe_gate_w128_k",
                    "exl3_wmma_moe_up_swiglu_w128_k",
                    "exl3_wmma_moe_down_w128_k",
                    "moe_shared_to_f16_k",
                    "moe_shared_to_acc_f32_k",
                    "moe_hc_inject_prefill_f32",
                    "moe_hc_inject_sum_prefill_f32",
                    "moe_hc_inject_inv_f16_k",
                    "moe_hc_inject_inv_tok_f16_k",
                    "moe_hc_inject_acc_f32_k",
                    "f16_wmma_dense_f32",
                    "hc_dequant_fn_f16_k",
                    "hc_dequant_fn_q4_f16_k",
                    "hc_dequant_fn_fb_f16_k",
                    "hc_ss_down_prefill_f16_wmma_f32",
                    "hc_ss_down_384_f16_wmma_f32",
                    "hc_ss_down_384_fb_f16_wmma_f32",
                    "hc_prep_t_inj_prefill_f32",
                    "hc_dequant_up_f16_k",
                    "hc_dequant_up_q4_f16_k",
                    "hc_dequant_up_fb_f16_k",
                    "hc_dequant_up_fb_q4_f16_k",
                    "hc_up_wmma_mix_prefill_f16_f32",
                    "hc_up_mix_fb_prefill_f16_f32",
                    "hc_up_mix_fb64_prefill_f16_f32",
                    "hc_up_mix_hi_rt2_k",
                    "exl3_dequant_f16_k",
                    "exl3_f16_wmma_dense_f32",
                    "wht128_out_prefill_f32",
                    "wht128_out_hc_tok_f32",
                    "hc_ss_pack21_prefill_f32",
                    "hc_prep_t_inj_s_m_f32",
                    "hc_mix_from_logits_prefill_f32",
                    "moe_shared_swiglu_wht_prefill_k",
                    "moe_shared_inject_prefill_k",
                    "moe_sort_by_count_k",
                    "exl3_dequant_experts_batch_f16_k",
                    "moe_pack_batch_xh_f16_k",
                    "moe_batch_swiglu_wht_f16_k",
                    "moe_batch_down_scatter_k",
                    "exl3_dequant_wht_experts_f16_k",
                    "moe_gather_x_batched_f16_k",
                    "moe_swiglu_batched_f16_k",
                    "moe_scatter_down_batched_f16_k",
                    "moe_shared_swiglu_f16_k",
                    "moe_shared_swiglu_2buf_f16_k",
                    "moe_shared_scale_f16_k",
                    "exl3_wmma_moe_gate_96_k4_k",
                    "exl3_wmma_moe_up_swiglu_96_k4_k",
                    "exl3_wmma_moe_down_96_k4_k",
                    "exl3_wmma_moe_fused_gu_96x128_k4_k",
                    "exl3_wmma_moe_fused_gu_128x128_whtw_k4_k",
                    "exl3_wmma_moe_down_128x128x64_k4_k",
                    "moe_prep_xh_row_tok_f16_k",
                    "moe_prep_xh_slice_f16_k",
                    "exl3_wmma_moe_gate_192_k4_k",
                    "exl3_wmma_moe_up_swiglu_192_k4_k",
                    "exl3_wmma_moe_gate_192_gen_k",
                    "exl3_wmma_moe_up_swiglu_192_gen_k",
                    "exl3_wmma_moe_down_192_gen_k",
                    "exl3_wmma_moe_gate_192_nb_k4_k",
                    "exl3_wmma_moe_up_swiglu_192_nb_k4_k",
                    "exl3_wmma_moe_down_192_nb_k4_k",
                    "exl3_wmma_moe_down_192_atomic_k4_k",
                    "moe_shared_scale_to_f32_k",
                    "moe_hc_inject_acc_hf16_k",
                    "hc_up_mix_fb_d64_k",
                    "hc_up_mix_fb_d64_v2_k",
                    "hc_up_mix_fb_d64_v3_k",
                    "hc_up_mix_fb_d64_v4_k",
                    "hc_up_mix_d256_m32_k",
                    "moe_merge_tiles_96_to_192_k",
                    "exl3_wmma_moe_gate_96_k128_wht_k4_k",
                    "exl3_wmma_moe_up_swiglu_96_k128_wht_k4_k",
                    "hc_inject_f16_tok_k",
                    "moe_hc_inject_inv_tok_hf16_k",
                    "moe_hc_inject_inv_tok_i8_hf16_k",
                    "hc_extract_last_f16_to_f32_k",
                    "hc_unpack_chunk_f16_to_f32_k",
                    "exl3_wmma_moe_gate_128_k4_k",
                    "exl3_wmma_moe_up_swiglu_128_k4_k",
                    "exl3_wmma_moe_down_128_k4_k",
                    "hadamard128_in_iu4_g128_k",
                    "hadamard128_in_iu4_true_g128_k",
                    "hadamard128_in2_iu4_g64_k",
                    "hadamard128_in2_iu4_true_g128_k",
                    "hadamard128_in4_iu4_g64_k",
                    "hadamard128_in4_iu4_true_g128_k",
                    "exl3_dequant_iu4_g128_k",
                    "exl3_dequant_iu4_true_g128_k",
                    "gemm_iu4_128x128x64_g128_wht128_k",
                    "gemm_iu4_128x128x64_g64_nohc_k",
                    "gemm_iu4_128x128x64_g64_hchf16_k",
                    "gemm_iu4_128x128x64_true_g128_wht128_k",
                    "gemm_iu4_64x128x64_g64_wht128_k",
                    "moe_prep_xh_row_tok_iu4_g64_k",
                    "moe_prep_xh_slice_iu4_g64_k",
                    "exl3_dequant_moe_batch_iu4_g64_k",
                    "exl3_wmma_moe_gate_128_iu4_k",
                    "exl3_wmma_moe_up_swiglu_128_iu4_k",
                    "exl3_wmma_moe_down_128_iu4_k",
                    "exl3_wmma_moe_gate_128_td_iu4_k",
                    "exl3_wmma_moe_up_swiglu_128_td_iu4_k",
                    "exl3_wmma_moe_down_128_td_iu4_k",
                    "exl3_wmma_moe_gate_192_td_iu4_k",
                    "exl3_wmma_moe_up_swiglu_192_td_iu4_k",
                    "exl3_wmma_moe_down_192_td_iu4_k",
                    "exl3_wmma_moe_pair_192_td_iu4_k",
                    "exl3_wmma_moe_gate_192_td_iu4_k5_k",
                    "exl3_wmma_moe_up_swiglu_192_td_iu4_k5_k",
                    "exl3_wmma_moe_down_192_td_iu4_k5_k",
                    "exl3_wmma_moe_pair_192_td_iu4_k5_k",
                    "exl3_wmma_moe_gate_192_k128_wht_k4_k",
                    "exl3_wmma_moe_up_swiglu_192_k128_wht_k4_k",
                    "exl3_lm_head_to_q2_128_k",
                    "exl3_lm_head_to_q4_64_k",
                    "exl3_lm_head_rescore_top8_k",
                    "hc_ss_reduce_nblks_k",
                ][..],
            ),
            (
                "gdn_wy_chunk.hsaco",
                &[
                    "gdn_conv_silu_chunk_f32",
                    "gdn_wy_prep_chunk_f32",
                    "gdn_wy_prep_f16_k",
                    "gdn_wy_recur_chunk_f32",
                    "gdn_wy_recur_chunk_f16state_f32",
                    "gdn_wy_recur_chunk_bf16state_f32",
                    "gdn_wy_recur_f16_k",
                    "gdn_wy_recur_f16_bf16state_k",
                    "gdn_rmsnorm_silu_chunk_f32",
                    "gdn_rmsnorm_silu_wht_f16_k",
                    "gdn_rmsnorm_silu_iu4_g64_k",
                    "gdn_prep_qk_ab_f32",
                    "gdn_prep_qk_ab_f16_f32",
                    "gdn_prep_qk_ab_f16in_f32qk_f32",
                    "gdn_scan_prefill_f32",
                    "gdn_scan_prefill_f16state_f32",
                    "gdn_scan_prefill_bf16state_f32",
                    "gdn_scan_prefill_f16io_f32",
                    "gdn_scan_prefill_f16io_f16state_f32",
                    "gdn_scan_prefill_f16io_bf16state_f32",
                    "gdn_scan_prefill_f16io_w32_k",
                    "gdn_scan_prefill_f32qk_f16vo_k",
                    "gdn_scan_prefill_f16io_v2_k",
                    "gdn_scan_prefill_f16io_v2_bf16state_k",
                    "gdn_scan_wmma16_f16io_f32",
                ][..],
            ),
            (
                "fa2_wmma.hsaco",
                &[
                    "qsa_prep_cache_chunk_f32",
                    "qsa_prep_cache_chunk_mrope_f32",
                    "qsa_pool_idx_chunk_f32",
                    "qsa_pool_idx_chunk_mrope_f32",
                    "qsa_indexer_topk_chunk_f32",
                    "fa2_wmma_qsa_prefill_f32",
                    "fa2_wmma_qsa_gqa12_f32",
                    "fa2_wmma_qsa_gqa12_t8_f32",
                    "fa2_wmma_qsa_gqa12_t4_qlds_f32",
                    "fa2_wmma_qsa_gqa12_t16_f32",
                    "fa2_wmma_qsa_gqa12_t8_qreg_f32",
                ][..],
            ),
        ];

        for (file, syms) in spec_modules {
            let p = dir.join(file);
            if p.exists() {
                let bytes = std::fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
                let m = api.load_hsaco(&bytes)?;
                for &sym in syms {
                    let f = api.get_function(m, sym)?;
                    funcs.insert(sym.to_string(), f);
                }
                modules.push(m);
            }
        }

        let xdna_probe = probe_xdna();
        let autotune = AutotuneProfile::load_or_default(&isa.gcn_arch_name);
        let arbiter = RooflineArbiter::new(isa.clone(), xdna_probe.create_hwctx_ok);
        let graphs = Mutex::new(HipGraphCache::new(api.clone()));

        Ok(Arc::new(Self {
            api,
            isa,
            stream,
            aux_stream,
            modules,
            funcs,
            graphs,
            autotune,
            arbiter,
            hipblaslt: Mutex::new(None),
        }))
    }

    pub fn create_lazy_uma_arena(
        &self,
        total_bytes: usize,
        slab_bytes: usize,
        shm_path: Option<&Path>,
    ) -> Result<Arc<LazyUmaArena>, String> {
        let api_reg = self.api.clone();
        let api_unreg = self.api.clone();
        let arena = LazyUmaArena::reserve(
            total_bytes,
            slab_bytes,
            shm_path,
            Box::new(move |ptr, len| {
                api_reg.check(
                    unsafe {
                        (api_reg.hip_host_register)(
                            ptr as *mut c_void,
                            len,
                            HIP_HOST_REGISTER_MAPPED | HIP_HOST_REGISTER_PORTABLE,
                        )
                    },
                    "hipHostRegister(LazyUmaArena slab)",
                )?;
                let mut dptr: *mut c_void = std::ptr::null_mut();
                api_reg.check(
                    unsafe {
                        (api_reg.hip_host_get_device_pointer)(&mut dptr, ptr as *mut c_void, 0)
                    },
                    "hipHostGetDevicePointer(LazyUmaArena slab)",
                )?;
                Ok(dptr as u64)
            }),
            Box::new(move |ptr, _len| {
                let _ = unsafe { (api_unreg.hip_host_unregister)(ptr as *mut c_void) };
            }),
        )?;
        Ok(Arc::new(arena))
    }

    pub fn alloc_registered_host_slab(&self, bytes: usize) -> Result<UmaSlab, String> {
        let len = bytes.max(4096).div_ceil(4096) * 4096;
        let slab = UmaSlab::alloc_anon(len)?;
        let hptr = slab.host_ptr();
        // Fault pages in parallel so THP promotes 2 MiB pages fast before hipHostRegister.
        use rayon::prelude::*;
        let h_addr = hptr as usize;
        let h_len = slab.len();
        let n_pages = h_len.div_ceil(2 * 1024 * 1024);
        (0..n_pages).into_par_iter().for_each(|i| {
            let off = i * 2 * 1024 * 1024;
            if off < h_len {
                unsafe { std::ptr::write_volatile((h_addr + off) as *mut u8, 0u8) };
            }
        });
        self.api.check(
            unsafe {
                (self.api.hip_host_register)(
                    hptr as *mut c_void,
                    slab.len(),
                    HIP_HOST_REGISTER_MAPPED | HIP_HOST_REGISTER_PORTABLE,
                )
            },
            "hipHostRegister(staging)",
        )?;
        let mut dptr: *mut c_void = std::ptr::null_mut();
        self.api.check(
            unsafe {
                (self.api.hip_host_get_device_pointer)(&mut dptr, hptr as *mut c_void, 0)
            },
            "hipHostGetDevicePointer(staging)",
        )?;
        let api_drop = self.api.clone();
        let slab_len = slab.len();
        std::mem::forget(slab);
        unsafe {
            UmaSlab::from_raw(
                hptr,
                dptr as u64,
                slab_len,
                None,
                Box::new(move |p| {
                    let _ = (api_drop.hip_host_unregister)(p as *mut c_void);
                    libc::munmap(p as *mut libc::c_void, slab_len);
                }),
            )
        }
    }

    pub fn sync_aux_stream(&self) -> Result<(), String> {
        self.api.check(
            unsafe { (self.api.hip_stream_synchronize)(self.aux_stream) },
            "hipStreamSynchronize(aux)",
        )
    }

    pub fn create_event(&self) -> Result<HipEvent, String> {
        let mut ev: HipEvent = std::ptr::null_mut();
        self.api
            .check(unsafe { (self.api.hip_event_create)(&mut ev) }, "hipEventCreate")?;
        Ok(ev)
    }

    /// # Safety
    /// `ev` must be a valid `HipEvent` created by this runtime or null.
    pub unsafe fn destroy_event(&self, ev: HipEvent) {
        if !ev.is_null() {
            unsafe {
                (self.api.hip_event_destroy)(ev);
            }
        }
    }

    pub fn record_event(&self, ev: HipEvent, stream: HipStream) -> Result<(), String> {
        self.api
            .check(unsafe { (self.api.hip_event_record)(ev, stream) }, "hipEventRecord")
    }

    pub fn sync_event(&self, ev: HipEvent) -> Result<(), String> {
        self.api.check(
            unsafe { (self.api.hip_event_synchronize)(ev) },
            "hipEventSynchronize",
        )
    }

    pub fn stream_wait_event(&self, stream: HipStream, ev: HipEvent) -> Result<(), String> {
        self.api.check(
            unsafe { (self.api.hip_stream_wait_event)(stream, ev, 0) },
            "hipStreamWaitEvent",
        )
    }

    pub fn launch_exl3_repack_tile(
        &self,
        src_dev: u64,
        dst_dev: u64,
        a_tiles: u32,
        b_tiles: u32,
        k2: u32,
        mode: u32,
        split_k: u32,
        stream: HipStream,
    ) -> Result<(), String> {
        let total = a_tiles * b_tiles;
        if total == 0 {
            return Ok(());
        }
        let mut s_arg = src_dev;
        let mut d_arg = dst_dev;
        let mut a_arg = a_tiles;
        let mut b_arg = b_tiles;
        let mut k_arg = k2;
        let mut m_arg = mode;
        let mut sk_arg = split_k.max(1);
        let mut args = [
            &mut s_arg as *mut _ as *mut c_void,
            &mut d_arg as *mut _ as *mut c_void,
            &mut a_arg as *mut _ as *mut c_void,
            &mut b_arg as *mut _ as *mut c_void,
            &mut k_arg as *mut _ as *mut c_void,
            &mut m_arg as *mut _ as *mut c_void,
            &mut sk_arg as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "exl3_repack_tile_k",
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn launch_exl3_repack_batch(
        &self,
        jobs_dev: u64,
        prefix_tiles_dev: u64,
        n_jobs: u32,
        total_tiles_hint: u32,
        stream: HipStream,
    ) -> Result<(), String> {
        if n_jobs == 0 || total_tiles_hint == 0 {
            return Ok(());
        }
        let mut j_arg = jobs_dev;
        let mut p_arg = prefix_tiles_dev;
        let mut n_arg = n_jobs;
        let mut args = [
            &mut j_arg as *mut _ as *mut c_void,
            &mut p_arg as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
        ];
        let gx = total_tiles_hint.div_ceil(256).clamp(1, 512);
        self.launch_kernel(
            "exl3_repack_batch_k",
            (gx, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn launch_hc_quantize_q8_64(
        &self,
        src_f16_dev: u64,
        hc_norm_f16_dev: u64,
        dst_u8_dev: u64,
        scales_f16_dev: u64,
        rows: i32,
        cols: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut s_arg = src_f16_dev;
        let mut n_arg = hc_norm_f16_dev;
        let mut d_arg = dst_u8_dev;
        let mut sc_arg = scales_f16_dev;
        let mut r_arg = rows;
        let mut c_arg = cols;
        let mut args = [
            &mut s_arg as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
            &mut d_arg as *mut _ as *mut c_void,
            &mut sc_arg as *mut _ as *mut c_void,
            &mut r_arg as *mut _ as *mut c_void,
            &mut c_arg as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "hc_quantize_q8_64_k",
            (rows as u32, (cols as u32) / 64, 1),
            (64, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn launch_hc_quantize_q8_32_up_packed(
        &self,
        src_f16_dev: u64,
        dst_u8_dev: u64,
        scales_f16_dev: u64,
        s_cnt: i32,
        d_dim: i32,
        l_dim: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut s_arg = src_f16_dev;
        let mut d_arg = dst_u8_dev;
        let mut sc_arg = scales_f16_dev;
        let mut sc_cnt = s_cnt;
        let mut d_arg_i = d_dim;
        let mut l_arg_i = l_dim;
        let mut args = [
            &mut s_arg as *mut _ as *mut c_void,
            &mut d_arg as *mut _ as *mut c_void,
            &mut sc_arg as *mut _ as *mut c_void,
            &mut sc_cnt as *mut _ as *mut c_void,
            &mut d_arg_i as *mut _ as *mut c_void,
            &mut l_arg_i as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "hc_quantize_q8_32_up_packed_k",
            (s_cnt as u32, d_dim as u32, (l_dim as u32) / 32),
            (32, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn launch_hc_pack_fn_q8_frag(
        &self,
        src_i8_dev: u64,
        dst_frag_dev: u64,
        row_offset: i32,
        rows: i32,
        total_rows: i32,
        cols: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut s_arg = src_i8_dev;
        let mut d_arg = dst_frag_dev;
        let mut ro_arg = row_offset;
        let mut r_arg = rows;
        let mut tr_arg = total_rows;
        let mut c_arg = cols;
        let mut args = [
            &mut s_arg as *mut _ as *mut c_void,
            &mut d_arg as *mut _ as *mut c_void,
            &mut ro_arg as *mut _ as *mut c_void,
            &mut r_arg as *mut _ as *mut c_void,
            &mut tr_arg as *mut _ as *mut c_void,
            &mut c_arg as *mut _ as *mut c_void,
        ];
        let nt_start = row_offset / 16;
        let nt_end = (row_offset + rows + 15) / 16;
        let grid_y = (nt_end - nt_start).max(1) as u32;
        self.launch_kernel(
            "hc_pack_fn_q8_frag_k",
            ((cols as u32) / 16, grid_y, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn launch_hc_pack_up_q8_frag(
        &self,
        src_packed_dev: u64,
        dst_frag_dev: u64,
        s_cnt: i32,
        d_dim: i32,
        l_dim: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut s_arg = src_packed_dev;
        let mut d_arg = dst_frag_dev;
        let mut sc_cnt = s_cnt;
        let mut d_arg_i = d_dim;
        let mut l_arg_i = l_dim;
        let mut args = [
            &mut s_arg as *mut _ as *mut c_void,
            &mut d_arg as *mut _ as *mut c_void,
            &mut sc_cnt as *mut _ as *mut c_void,
            &mut d_arg_i as *mut _ as *mut c_void,
            &mut l_arg_i as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "hc_pack_up_q8_frag_k",
            ((s_cnt * (d_dim / 16)) as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn launch_build_rademacher128_hint_router(
        &self,
        router_f16_dev: u64,
        dst_i8_dev: u64,
        dst_scales_f16_dev: u64,
        num_experts: i32,
        hidden: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut r_arg = router_f16_dev;
        let mut d_arg = dst_i8_dev;
        let mut sc_arg = dst_scales_f16_dev;
        let mut ne_arg = num_experts;
        let mut h_arg = hidden;
        let mut args = [
            &mut r_arg as *mut _ as *mut c_void,
            &mut d_arg as *mut _ as *mut c_void,
            &mut sc_arg as *mut _ as *mut c_void,
            &mut ne_arg as *mut _ as *mut c_void,
            &mut h_arg as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "build_rademacher128_hint_router_k",
            (num_experts as u32, 1, 1),
            (128, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn alloc_mapped_uma_slab(&self, bytes: usize) -> Result<UmaSlab, String> {
        let len = bytes.max(4096).div_ceil(4096) * 4096;
        let mut hptr: *mut c_void = std::ptr::null_mut();
        self.api.check(
            unsafe { (self.api.hip_host_malloc)(&mut hptr, len, HIP_HOST_MALLOC_MAPPED) },
            "hipHostMalloc(Mapped)",
        )?;
        let mut dptr: *mut c_void = std::ptr::null_mut();
        self.api.check(
            unsafe { (self.api.hip_host_get_device_pointer)(&mut dptr, hptr, 0) },
            "hipHostGetDevicePointer",
        )?;
        let api_drop = self.api.clone();
        unsafe {
            UmaSlab::from_raw(
                hptr as *mut u8,
                dptr as u64,
                len,
                None,
                Box::new(move |p| {
                    let _ = (api_drop.hip_host_free)(p as *mut c_void);
                }),
            )
        }
    }

    pub fn sync_stream_watchdog(&self, timeout: Duration) -> Result<(), String> {
        let mut ev: HipEvent = std::ptr::null_mut();
        self.api
            .check(unsafe { (self.api.hip_event_create)(&mut ev) }, "hipEventCreate")?;
        let rec = unsafe { (self.api.hip_event_record)(ev, self.stream) };
        let res = if rec != 0 {
            self.api.check(rec, "hipEventRecord")
        } else {
            wait_event_with_watchdog(&self.api, ev, timeout)
        };
        unsafe {
            (self.api.hip_event_destroy)(ev);
        }
        res
    }

    pub fn launch_kernel(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
        stream: HipStream,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        let func = *self
            .funcs
            .get(name)
            .ok_or_else(|| format!("HIP kernel not loaded: {name}"))?;
        self.api.check(
            unsafe {
                (self.api.hip_module_launch_kernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    shared_mem,
                    stream,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            name,
        )
    }

    pub fn launch_gemv_m1(
        &self,
        fmt: QuantFormat,
        w_dev: u64,
        x_dev: u64,
        out_dev: u64,
        rows: i32,
        cols: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let (kname, rows_per_wg) = match fmt {
            QuantFormat::F32 => ("gemv_m1_f32", 8),
            QuantFormat::BF16 => ("gemv_m1_bf16", 16),
            QuantFormat::Q8_0 => ("gemv_m1_q8_0", 16),
            QuantFormat::Q4_K => ("gemv_m1_q4_k", 8),
            QuantFormat::Q6_K => ("gemv_m1_q6_k", 8),
            QuantFormat::MXFP4 => ("gemv_m1_mxfp4", 8),
            QuantFormat::FP8E4M3FN | QuantFormat::FP8E4M3FNUZ => ("gemv_m1_fp8", 8),
            other => return Err(format!("GPU gemv_m1 not yet wired for {other:?}")),
        };
        let gx = (rows as u32).div_ceil(rows_per_wg);
        let mut w_arg = w_dev;
        let mut x_arg = x_dev;
        let mut o_arg = out_dev;
        let mut r_arg = rows;
        let mut c_arg = cols;
        if kname == "gemv_m1_fp8" {
            let mut is_uz: i32 = if fmt == QuantFormat::FP8E4M3FNUZ { 1 } else { 0 };
            let mut args = [
                &mut w_arg as *mut _ as *mut c_void,
                &mut x_arg as *mut _ as *mut c_void,
                &mut o_arg as *mut _ as *mut c_void,
                &mut r_arg as *mut _ as *mut c_void,
                &mut c_arg as *mut _ as *mut c_void,
                &mut is_uz as *mut _ as *mut c_void,
            ];
            return self.launch_kernel(kname, (gx, 1, 1), (256, 1, 1), 0, stream, &mut args);
        }
        let mut args = [
            &mut w_arg as *mut _ as *mut c_void,
            &mut x_arg as *mut _ as *mut c_void,
            &mut o_arg as *mut _ as *mut c_void,
            &mut r_arg as *mut _ as *mut c_void,
            &mut c_arg as *mut _ as *mut c_void,
        ];
        self.launch_kernel(kname, (gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    pub fn launch_gemm_skinny_bf16(
        &self,
        w_dev: u64,
        x_dev: u64,
        out_dev: u64,
        m: i32,
        rows: i32,
        cols: i32,
        use_wmma: bool,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut w_arg = w_dev;
        let mut x_arg = x_dev;
        let mut o_arg = out_dev;
        let mut m_arg = m;
        let mut r_arg = rows;
        let mut c_arg = cols;
        let mut args = [
            &mut w_arg as *mut _ as *mut c_void,
            &mut x_arg as *mut _ as *mut c_void,
            &mut o_arg as *mut _ as *mut c_void,
            &mut m_arg as *mut _ as *mut c_void,
            &mut r_arg as *mut _ as *mut c_void,
            &mut c_arg as *mut _ as *mut c_void,
        ];
        if use_wmma {
            let gx = (rows as u32).div_ceil(128);
            self.launch_kernel("gemm_skinny_wmma16_bf16", (gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        } else {
            let gx = (rows as u32).div_ceil(8);
            self.launch_kernel("gemm_skinny_bf16", (gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn launch_swiglu_f32(
        &self,
        gate_dev: u64,
        up_dev: u64,
        out_dev: u64,
        total_elems: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut g_arg = gate_dev;
        let mut u_arg = up_dev;
        let mut o_arg = out_dev;
        let mut n_arg = total_elems;
        let mut args = [
            &mut g_arg as *mut _ as *mut c_void,
            &mut u_arg as *mut _ as *mut c_void,
            &mut o_arg as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
        ];
        let gx = (total_elems as u32).div_ceil(256);
        self.launch_kernel("swiglu_f32", (gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    pub fn sync_stream_fast(&self) -> Result<(), String> {
        self.api
            .check(unsafe { (self.api.hip_stream_synchronize)(self.stream) }, "hipStreamSynchronize")
    }

    pub fn launch_rmsnorm_f32(
        &self,
        x_dev: u64,
        w_dev: u64,
        out_dev: u64,
        rows: i32,
        cols: i32,
        eps: f32,
        unit_offset: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut x_arg = x_dev;
        let mut w_arg = w_dev;
        let mut o_arg = out_dev;
        let mut r_arg = rows;
        let mut c_arg = cols;
        let mut e_arg = eps;
        let mut u_arg = unit_offset;
        let mut args = [
            &mut x_arg as *mut _ as *mut c_void,
            &mut w_arg as *mut _ as *mut c_void,
            &mut o_arg as *mut _ as *mut c_void,
            &mut r_arg as *mut _ as *mut c_void,
            &mut c_arg as *mut _ as *mut c_void,
            &mut e_arg as *mut _ as *mut c_void,
            &mut u_arg as *mut _ as *mut c_void,
        ];
        self.launch_kernel("rmsnorm_f32", (rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    /// Measure real GPU M=1 GEMV LPDDR5X bandwidth (GB/s) + HIP Graph launch latency (us).
    pub fn benchmark_m1_roofline(
        &self,
        fmt: QuantFormat,
        rows: usize,
        cols: usize,
        iters: usize,
    ) -> Result<(f32, f32, f32), String> {
        let row_bytes = match fmt {
            QuantFormat::Q4_K => cols.div_ceil(256) * 144,
            QuantFormat::Q6_K => cols.div_ceil(256) * 210,
            QuantFormat::Q8_0 => cols.div_ceil(32) * 34,
            QuantFormat::BF16 => cols * 2,
            QuantFormat::F32 => cols * 4,
            QuantFormat::FP8E4M3FN | QuantFormat::FP8E4M3FNUZ => cols,
            QuantFormat::MXFP4 => cols.div_ceil(32) * 17,
            _ => cols * 2,
        };
        let w_bytes = rows * row_bytes;
        let w_buf = HipDevBuf::alloc(self.api.clone(), w_bytes)?;
        let x_buf = HipDevBuf::alloc(self.api.clone(), cols * 4)?;
        let o_buf = HipDevBuf::alloc(self.api.clone(), rows * 4)?;

        // Warmup (5 iterations to stabilize GPU DPM clocks)
        for _ in 0..5 {
            self.launch_gemv_m1(fmt, w_buf.ptr, x_buf.ptr, o_buf.ptr, rows as i32, cols as i32, self.stream)?;
        }
        self.sync_stream_watchdog(Duration::from_secs(5))?;

        let mut ev_start: HipEvent = std::ptr::null_mut();
        let mut ev_end: HipEvent = std::ptr::null_mut();
        self.api.check(unsafe { (self.api.hip_event_create)(&mut ev_start) }, "ev_start")?;
        self.api.check(unsafe { (self.api.hip_event_create)(&mut ev_end) }, "ev_end")?;

        // Capture HIP Graph first so timed GPU run measures zero-gap graph execution
        let key = GraphKey {
            batch_tokens: 1,
            proposal_kind: fmt as u16,
            kv_seq_bucket: rows ^ (cols << 16),
        };
        let exec = {
            let mut cache = self.graphs.lock().map_err(|_| "graph mutex poisoned")?;
            cache.get_or_capture(key, self.stream, |st| {
                self.launch_gemv_m1(fmt, w_buf.ptr, x_buf.ptr, o_buf.ptr, rows as i32, cols as i32, st)
            })?
        };

        self.api.check(unsafe { (self.api.hip_event_record)(ev_start, self.stream) }, "rec_start")?;
        let t0 = std::time::Instant::now();
        {
            let cache = self.graphs.lock().map_err(|_| "graph mutex poisoned")?;
            for _ in 0..iters {
                cache.launch(exec, self.stream)?;
            }
        }
        let host_launch_us = (t0.elapsed().as_secs_f64() * 1e6 / iters as f64) as f32;
        self.api.check(unsafe { (self.api.hip_event_record)(ev_end, self.stream) }, "rec_end")?;
        self.api.check(unsafe { (self.api.hip_event_synchronize)(ev_end) }, "sync_end")?;

        let mut elapsed_ms = 0.0f32;
        self.api.check(
            unsafe { (self.api.hip_event_elapsed_time)(&mut elapsed_ms, ev_start, ev_end) },
            "elapsed",
        )?;

        let total_bytes = (w_bytes + cols * 4 + rows * 4) as f64 * (iters as f64);
        let gb_s = (total_bytes / ((elapsed_ms as f64) * 1e6)) as f32;

        unsafe {
            (self.api.hip_event_destroy)(ev_start);
            (self.api.hip_event_destroy)(ev_end);
        }
        let eff_pct = (gb_s / 215.0) * 100.0;
        Ok((gb_s, eff_pct, host_launch_us))
    }

    pub fn choose_exl3_split_k(&self, in_dim: usize, out_dim: usize) -> usize {
        let in_tiles = (in_dim / 16).max(1);
        let out_tiles = (out_dim / 16).max(1);
        let target_waves = (self.isa.cu_count as usize).max(8) * 24;
        target_waves.div_ceil(out_tiles).clamp(1, in_tiles.min(32))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_exl3_matvec_mode(
        &self,
        trellis_packed_dev: u64,
        suh_dev: u64,
        svh_dev: u64,
        x_dev: u64,
        xh_f16_dev: u64,
        partial_out_dev: u64,
        out_dev: u64,
        in_dim: i32,
        out_dim: i32,
        k2: i32,
        cb_id: i32,
        split_k: i32,
        is_front: bool,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut x_arg = x_dev;
        let mut suh_arg = suh_dev;
        let mut xh_arg = xh_f16_dev;
        let mut in_arg = in_dim;
        let mut has_suh: i32 = if suh_dev != 0 { 1 } else { 0 };
        let mut h1_args = [
            &mut x_arg as *mut _ as *mut c_void,
            &mut suh_arg as *mut _ as *mut c_void,
            &mut xh_arg as *mut _ as *mut c_void,
            &mut in_arg as *mut _ as *mut c_void,
            &mut has_suh as *mut _ as *mut c_void,
        ];
        let h1_gx = ((in_dim as u32) / 128).div_ceil(8);
        self.launch_kernel("hadamard128_in_f16", (h1_gx, 1, 1), (256, 1, 1), 0, stream, &mut h1_args)?;
        self.launch_exl3_gemv_and_out_wht(
            trellis_packed_dev, xh_f16_dev, partial_out_dev, svh_dev, out_dev,
            in_dim, out_dim, k2, cb_id, split_k, is_front, true, stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_exl3_gemv_and_out_wht(
        &self,
        trellis_packed_dev: u64,
        xh_f16_dev: u64,
        partial_out_dev: u64,
        svh_dev: u64,
        out_dev: u64,
        in_dim: i32,
        out_dim: i32,
        k2: i32,
        cb_id: i32,
        split_k: i32,
        is_front: bool,
        run_out_wht: bool,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut tr_arg = trellis_packed_dev;
        let mut xh_arg = xh_f16_dev;
        let mut part_arg = partial_out_dev;
        let mut in_arg = in_dim;
        let mut out_arg_dim = out_dim;
        let gm_gx = ((out_dim as u32) / 16).div_ceil(8);
        let sk = (split_k.max(1)) as u32;

        let spec_name = match (k2, cb_id, is_front) {
            (6, 0, false) => Some("exl3_gemv_k3_mul1"),
            (8, 0, false) => Some("exl3_gemv_k4_mul1"),
            (10, 0, false) => Some("exl3_gemv_k5_mul1"),
            (12, 0, false) => Some("exl3_gemv_k6_mul1"),
            (16, 0, false) => Some("exl3_gemv_k8_mul1"),
            (8, 1, false) => Some("exl3_gemv_k4_mul24"),
            (12, 1, false) => Some("exl3_gemv_k6_mul24"),
            (6, 0, true) => Some("exl3_gemv_f_k3_mul1"),
            (8, 0, true) => Some("exl3_gemv_f_k4_mul1"),
            (10, 0, true) => Some("exl3_gemv_f_k5_mul1"),
            (12, 0, true) => Some("exl3_gemv_f_k6_mul1"),
            (16, 0, true) => Some("exl3_gemv_f_k8_mul1"),
            (8, 1, true) => Some("exl3_gemv_f_k4_mul24"),
            (12, 1, true) => Some("exl3_gemv_f_k6_mul24"),
            _ => None,
        };
        if let Some(kname) = spec_name {
            let mut gm_args = [
                &mut tr_arg as *mut _ as *mut c_void,
                &mut xh_arg as *mut _ as *mut c_void,
                &mut part_arg as *mut _ as *mut c_void,
                &mut in_arg as *mut _ as *mut c_void,
                &mut out_arg_dim as *mut _ as *mut c_void,
            ];
            self.launch_kernel(kname, (gm_gx, sk, 1), (256, 1, 1), 0, stream, &mut gm_args)?;
        } else {
            let mut k2_arg = k2;
            let mut cb_arg = cb_id;
            let mut gm_args = [
                &mut tr_arg as *mut _ as *mut c_void,
                &mut xh_arg as *mut _ as *mut c_void,
                &mut part_arg as *mut _ as *mut c_void,
                &mut in_arg as *mut _ as *mut c_void,
                &mut out_arg_dim as *mut _ as *mut c_void,
                &mut k2_arg as *mut _ as *mut c_void,
                &mut cb_arg as *mut _ as *mut c_void,
            ];
            let gkname = if is_front { "exl3_gemv_f_m1_generic" } else { "exl3_gemv_m1_generic" };
            self.launch_kernel(gkname, (gm_gx, sk, 1), (256, 1, 1), 0, stream, &mut gm_args)?;
        }

        if !run_out_wht {
            return Ok(());
        }
        let mut svh_arg = svh_dev;
        let mut final_out_arg = out_dev;
        let mut sk_arg = split_k.max(1);
        let mut has_svh: i32 = if svh_dev != 0 { 1 } else { 0 };
        let mut h2_args = [
            &mut part_arg as *mut _ as *mut c_void,
            &mut svh_arg as *mut _ as *mut c_void,
            &mut final_out_arg as *mut _ as *mut c_void,
            &mut out_arg_dim as *mut _ as *mut c_void,
            &mut sk_arg as *mut _ as *mut c_void,
            &mut has_svh as *mut _ as *mut c_void,
        ];
        let h2_gx = ((out_dim as u32) / 128).div_ceil(8);
        self.launch_kernel("hadamard128_scale_f32", (h2_gx, 1, 1), (256, 1, 1), 0, stream, &mut h2_args)
    }

    pub fn launch_exl3_ring_flow(
        &self,
        jobs_dev: u64,
        items_dev: u64,
        n_items: i32,
        xs_words: i32,
        grid_x: u32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut jp = jobs_dev;
        let mut ip = items_dev;
        let mut ni = n_items;
        let mut xw = xs_words;
        let mut args = [
            &mut jp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut xw as *mut _ as *mut c_void,
        ];
        let smem = (2 * xs_words.max(1) as usize * 4) as u32;
        self.launch_kernel("exl3_ring_flow_f", (grid_x, 1, 1), (320, 1, 1), smem, stream, &mut args)
    }

    pub fn launch_moe_sg_prep_r1(
        &self,
        gu_dev: u64,
        dn_dev: u64,
        expert_ids_dev: u64,
        bases_dev: u64,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut gu = gu_dev;
        let mut dn = dn_dev;
        let mut eids = expert_ids_dev;
        let mut bases = bases_dev;
        let mut args = [
            &mut gu as *mut _ as *mut c_void,
            &mut dn as *mut _ as *mut c_void,
            &mut eids as *mut _ as *mut c_void,
            &mut bases as *mut _ as *mut c_void,
        ];
        self.launch_kernel("moe_sg_prep_r1_f32", (1, 1, 1), (32, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_sg_xh_and_prep_r1(
        &self,
        x_dev: u64,
        expert_ids_dev: u64,
        gu_dev: u64,
        dn_dev: u64,
        bases_dev: u64,
        moe_xh_dev: u64,
        moe_up_xh_dev: u64,
        sh_g_suh_dev: u64,
        sh_u_suh_dev: u64,
        sh_g_xh_dev: u64,
        sh_u_xh_dev: u64,
        hidden: i32,
        top_k: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut xp = x_dev;
        let mut eids = expert_ids_dev;
        let mut gu = gu_dev;
        let mut dn = dn_dev;
        let mut bases = bases_dev;
        let mut mxh = moe_xh_dev;
        let mut muxh = moe_up_xh_dev;
        let mut sgs = sh_g_suh_dev;
        let mut sus = sh_u_suh_dev;
        let mut sgx = sh_g_xh_dev;
        let mut sux = sh_u_xh_dev;
        let mut hd = hidden;
        let mut args = [
            &mut xp as *mut _ as *mut c_void,
            &mut eids as *mut _ as *mut c_void,
            &mut gu as *mut _ as *mut c_void,
            &mut dn as *mut _ as *mut c_void,
            &mut bases as *mut _ as *mut c_void,
            &mut mxh as *mut _ as *mut c_void,
            &mut muxh as *mut _ as *mut c_void,
            &mut sgs as *mut _ as *mut c_void,
            &mut sus as *mut _ as *mut c_void,
            &mut sgx as *mut _ as *mut c_void,
            &mut sux as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "moe_sg_xh_and_prep_r1_f16",
            ((hidden as u32) / 128, (top_k + 1) as u32, 2),
            (32, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn launch_moe_sg_decode_r1(
        &self,
        gu_dev: u64,
        dn_dev: u64,
        ctl_dev: u64,
        n_routed: i32,
        n_shared: i32,
        grid_x: u32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut gu = gu_dev;
        let mut dn = dn_dev;
        let mut ctl = ctl_dev;
        let mut nr = n_routed;
        let mut ns = n_shared;
        let mut args = [
            &mut gu as *mut _ as *mut c_void,
            &mut dn as *mut _ as *mut c_void,
            &mut ctl as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
        ];
        self.launch_kernel("moe_sg_decode_r1_f32", (grid_x, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    pub fn launch_moe_sg_decode_r3(
        &self,
        gu_dev: u64,
        dn_dev: u64,
        ctl_dev: u64,
        n_routed: i32,
        n_shared: i32,
        grid_x: u32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut gu = gu_dev;
        let mut dn = dn_dev;
        let mut ctl = ctl_dev;
        let mut nr = n_routed;
        let mut ns = n_shared;
        let mut args = [
            &mut gu as *mut _ as *mut c_void,
            &mut dn as *mut _ as *mut c_void,
            &mut ctl as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
        ];
        self.launch_kernel("moe_sg_decode_r3_f32", (grid_x, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_sg_decode_r3_dyn(
        &self,
        gu_dev: u64,
        dn_dev: u64,
        ctl_dev: u64,
        active_k_dev: u64,
        max_routed: i32,
        n_shared: i32,
        grid_x: u32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut gu = gu_dev;
        let mut dn = dn_dev;
        let mut ctl = ctl_dev;
        let mut ak = active_k_dev;
        let mut mr = max_routed;
        let mut ns = n_shared;
        let mut args = [
            &mut gu as *mut _ as *mut c_void,
            &mut dn as *mut _ as *mut c_void,
            &mut ctl as *mut _ as *mut c_void,
            &mut ak as *mut _ as *mut c_void,
            &mut mr as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
        ];
        self.launch_kernel("moe_sg_decode_r3_dyn_f32", (grid_x, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    pub fn launch_quantize_q8_64_i8(
        &self,
        src_f16_dev: u64,
        dst_i8_dev: u64,
        scales_f16_dev: u64,
        rows: i32,
        cols: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut s = src_f16_dev;
        let mut d = dst_i8_dev;
        let mut sc = scales_f16_dev;
        let mut r = rows;
        let mut c = cols;
        let mut args = [
            &mut s as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        self.launch_kernel("quantize_f16_to_q8_64_i8_k", (rows as u32, (cols as u32) / 64, 1), (64, 1, 1), 0, stream, &mut args)
    }

    pub fn launch_hc_quantize_q4_64(
        &self,
        src_f16_dev: u64,
        hc_norm_f16_dev: u64,
        dst_u4_dev: u64,
        scales_f16_dev: u64,
        rows: i32,
        cols: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut s = src_f16_dev;
        let mut n = hc_norm_f16_dev;
        let mut d = dst_u4_dev;
        let mut sc = scales_f16_dev;
        let mut r = rows;
        let mut c = cols;
        let mut args = [
            &mut s as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        self.launch_kernel("hc_quantize_q4_64_k", (rows as u32, (cols as u32) / 64, 1), (64, 1, 1), 0, stream, &mut args)
    }

    pub fn launch_hc_quantize_q4_32_up_packed(
        &self,
        src_f16_dev: u64,
        dst_u4_dev: u64,
        scales_f16_dev: u64,
        s_cnt: i32,
        d_dim: i32,
        l_dim: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut sa = src_f16_dev;
        let mut da = dst_u4_dev;
        let mut sc = scales_f16_dev;
        let mut si = s_cnt;
        let mut di = d_dim;
        let mut li = l_dim;
        let mut args = [
            &mut sa as *mut _ as *mut c_void,
            &mut da as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "hc_quantize_q4_32_up_packed_k",
            (s_cnt as u32, d_dim as u32, (l_dim as u32) / 32),
            (32, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn launch_nvfp4_repack_planes(
        &self,
        src_u4_dev: u64,
        plane_h_dev: u64,
        plane_l_dev: u64,
        rows: i32,
        cols: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut src = src_u4_dev;
        let mut ph = plane_h_dev;
        let mut pl = plane_l_dev;
        let mut r = rows;
        let mut c = cols;
        let mut args = [
            &mut src as *mut _ as *mut c_void,
            &mut ph as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "nvfp4_repack_planes_k",
            (((cols as u32) / 8).div_ceil(256), rows as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_nvfp4_bpsp_gemv(
        &self,
        plane_h_dev: u64,
        plane_l_dev: u64,
        scales_e4m3_dev: u64,
        x_dev: u64,
        y_dev: u64,
        rows: i32,
        cols: i32,
        use_plane_l: bool,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut ph = plane_h_dev;
        let mut pl = plane_l_dev;
        let mut sc = scales_e4m3_dev;
        let mut xp = x_dev;
        let mut yp = y_dev;
        let mut r = rows;
        let mut c = cols;
        let mut upl: i32 = if use_plane_l { 1 } else { 0 };
        let mut args = [
            &mut ph as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut upl as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "nvfp4_bpsp_gemv_k",
            ((rows as u32).div_ceil(8), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_ggml_nvfp4_gemv_m(
        &self,
        w_nvfp4_dev: u64,
        x_dev: u64,
        y_dev: u64,
        tensor_scale: f32,
        rows: i32,
        cols: i32,
        m_toks: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut wp = w_nvfp4_dev;
        let mut xp = x_dev;
        let mut yp = y_dev;
        let mut ts = tensor_scale;
        let mut r = rows;
        let mut c = cols;
        let mut mi = m_toks;
        let mut args = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut ts as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "ggml_nvfp4_gemv_m_k",
            ((rows as u32).div_ceil(8), m_toks.max(1) as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_ggml_nvfp4_latent_moe_layer(
        &self,
        layer_experts_dev: u64,
        up_off: u64,
        down_off: u64,
        blob_bytes: u64,
        d_q8_dev: u64,
        u_q8_dev: u64,
        labels_l_dev: u64,
        x_f32_dev: u64,
        expert_ids_dev: u64,
        expert_wts_dev: u64,
        y_sh_opt_dev: u64,
        sh_weight_opt_dev: u64,
        x_lat_dev: u64,
        mid_dev: u64,
        y_lat_dev: u64,
        y_out_dev: u64,
        top_k: i32,
        n_groups: i32,
        ell: i32,
        inter: i32,
        hidden: i32,
        m_toks: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let d_out_rows = n_groups * ell;
        let (mut dp, mut xp, mut xl, mut dr, mut hid, mut mi) =
            (d_q8_dev, x_f32_dev, x_lat_dev, d_out_rows, hidden, m_toks);
        let mut d_args = [
            &mut dp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut xl as *mut _ as *mut c_void,
            &mut dr as *mut _ as *mut c_void,
            &mut hid as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "q8_0_latent_down_f32_k",
            ((d_out_rows as u32).div_ceil(8), m_toks.max(1) as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut d_args,
        )?;

        let routes = (m_toks * top_k).max(1) as u32;
        let (
            mut exp_b,
            mut uo,
            mut bb,
            mut eids,
            mut lbl,
            mut mp,
            mut tk,
            mut ng,
            mut el,
            mut ii,
        ) = (
            layer_experts_dev,
            up_off,
            blob_bytes,
            expert_ids_dev,
            labels_l_dev,
            mid_dev,
            top_k,
            n_groups,
            ell,
            inter,
        );
        let mut gu_args = [
            &mut exp_b as *mut _ as *mut c_void,
            &mut uo as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut eids as *mut _ as *mut c_void,
            &mut lbl as *mut _ as *mut c_void,
            &mut xl as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut ng as *mut _ as *mut c_void,
            &mut el as *mut _ as *mut c_void,
            &mut ii as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "ggml_nvfp4_latent_moe_gu_swiglu_k",
            ((inter as u32).div_ceil(8), routes, 1),
            (256, 1, 1),
            0,
            stream,
            &mut gu_args,
        )?;

        let (mut doff, mut ylp) = (down_off, y_lat_dev);
        let mut dn_args = [
            &mut exp_b as *mut _ as *mut c_void,
            &mut doff as *mut _ as *mut c_void,
            &mut uo as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut eids as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut ylp as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut el as *mut _ as *mut c_void,
            &mut ii as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "ggml_nvfp4_latent_moe_down_k",
            ((ell as u32).div_ceil(8), routes, 1),
            (256, 1, 1),
            0,
            stream,
            &mut dn_args,
        )?;

        let (mut up, mut ewts, mut ysh, mut swp, mut yop) = (
            u_q8_dev,
            expert_wts_dev,
            y_sh_opt_dev,
            sh_weight_opt_dev,
            y_out_dev,
        );
        let mut uc_args = [
            &mut up as *mut _ as *mut c_void,
            &mut ylp as *mut _ as *mut c_void,
            &mut eids as *mut _ as *mut c_void,
            &mut ewts as *mut _ as *mut c_void,
            &mut lbl as *mut _ as *mut c_void,
            &mut ysh as *mut _ as *mut c_void,
            &mut swp as *mut _ as *mut c_void,
            &mut yop as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut ng as *mut _ as *mut c_void,
            &mut el as *mut _ as *mut c_void,
            &mut hid as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "q8_0_latent_up_combine_k",
            ((hidden as u32).div_ceil(8), m_toks.max(1) as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut uc_args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_nvfp4_bpsp_gemm_m(
        &self,
        plane_h_dev: u64,
        plane_l_dev: u64,
        scales_e4m3_dev: u64,
        x_m_dev: u64,
        y_m_dev: u64,
        rows: i32,
        cols: i32,
        use_plane_l: bool,
        m_toks: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut ph = plane_h_dev;
        let mut pl = plane_l_dev;
        let mut sc = scales_e4m3_dev;
        let mut xp = x_m_dev;
        let mut yp = y_m_dev;
        let mut r = rows;
        let mut c = cols;
        let mut upl: i32 = if use_plane_l { 1 } else { 0 };
        let mut mi = m_toks;
        let mut args = [
            &mut ph as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut upl as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "nvfp4_bpsp_gemm_m_k",
            ((rows as u32).div_ceil(8), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_sg_decode_r2(
        &self,
        gu_dev: u64,
        dn_dev: u64,
        ctl_dev: u64,
        expert_weights_dev: u64,
        shared_weight_dev: u64,
        h_out_dev: u64,
        hc_inj_dev: u64,
        hc_streams: i32,
        n_routed: i32,
        n_shared: i32,
        grid_x: u32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut gu = gu_dev;
        let mut dn = dn_dev;
        let mut ctl = ctl_dev;
        let mut ew = expert_weights_dev;
        let mut sw = shared_weight_dev;
        let mut ho = h_out_dev;
        let mut hci = hc_inj_dev;
        let mut hcs = hc_streams;
        let mut nr = n_routed;
        let mut ns = n_shared;
        let mut args = [
            &mut gu as *mut _ as *mut c_void,
            &mut dn as *mut _ as *mut c_void,
            &mut ctl as *mut _ as *mut c_void,
            &mut ew as *mut _ as *mut c_void,
            &mut sw as *mut _ as *mut c_void,
            &mut ho as *mut _ as *mut c_void,
            &mut hci as *mut _ as *mut c_void,
            &mut hcs as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
        ];
        self.launch_kernel("moe_sg_decode_r2_f32", (grid_x, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_gdn_step_v2_nogate(
        &self,
        qkv_conv_dev: u64,
        ab_part_dev: u64,
        a_log_bf16_dev: u64,
        dt_bias_bf16_dev: u64,
        norm_w_bf16_dev: u64,
        state_f32_dev: u64,
        out_f32_dev: u64,
        k_heads: i32,
        v_heads: i32,
        ab_split_k: i32,
        eps: f32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut cq = qkv_conv_dev;
        let mut abp = ab_part_dev;
        let mut alp = a_log_bf16_dev;
        let mut dtp = dt_bias_bf16_dev;
        let mut np = norm_w_bf16_dev;
        let mut sp = state_f32_dev;
        let mut op = out_f32_dev;
        let mut khi = k_heads;
        let mut vhi = v_heads;
        let mut ab_sk = ab_split_k;
        let mut eps_v = eps;
        let mut args = [
            &mut cq as *mut _ as *mut c_void,
            &mut abp as *mut _ as *mut c_void,
            &mut alp as *mut _ as *mut c_void,
            &mut dtp as *mut _ as *mut c_void,
            &mut np as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut khi as *mut _ as *mut c_void,
            &mut vhi as *mut _ as *mut c_void,
            &mut ab_sk as *mut _ as *mut c_void,
            &mut eps_v as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "gdn_step_full_v2_nogate_f32",
            (v_heads as u32, 1, 1),
            (512, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_exl3_matvec(
        &self,
        trellis_col_major_dev: u64,
        suh_dev: u64,
        svh_dev: u64,
        x_dev: u64,
        xh_f16_dev: u64,
        partial_out_dev: u64,
        out_dev: u64,
        in_dim: i32,
        out_dim: i32,
        k2: i32,
        cb_id: i32,
        split_k: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        self.launch_exl3_matvec_mode(
            trellis_col_major_dev, suh_dev, svh_dev, x_dev, xh_f16_dev, partial_out_dev, out_dev,
            in_dim, out_dim, k2, cb_id, split_k, false, stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn benchmark_exl3_m1(
        &self,
        trellis_col_major_dev: u64,
        suh_dev: u64,
        svh_dev: u64,
        in_dim: usize,
        out_dim: usize,
        k2: usize,
        cb_id: i32,
        iters: usize,
    ) -> Result<(f32, f32, f32, usize), String> {
        let split_k = self.choose_exl3_split_k(in_dim, out_dim);
        let x_buf = HipDevBuf::alloc(self.api.clone(), in_dim * 4)?;
        let xh_buf = HipDevBuf::alloc(self.api.clone(), in_dim * 2)?;
        let part_buf = HipDevBuf::alloc(self.api.clone(), split_k * out_dim * 4)?;
        let out_buf = HipDevBuf::alloc(self.api.clone(), out_dim * 4)?;

        for _ in 0..5 {
            self.launch_exl3_matvec(
                trellis_col_major_dev, suh_dev, svh_dev, x_buf.ptr, xh_buf.ptr, part_buf.ptr, out_buf.ptr,
                in_dim as i32, out_dim as i32, k2 as i32, cb_id, split_k as i32, self.stream,
            )?;
        }
        self.sync_stream_watchdog(Duration::from_secs(5))?;

        let key = GraphKey {
            batch_tokens: 1,
            proposal_kind: 0xE4,
            kv_seq_bucket: in_dim ^ (out_dim << 14) ^ (k2 << 24) ^ (split_k << 28),
        };
        let exec = {
            let mut cache = self.graphs.lock().map_err(|_| "graph mutex poisoned")?;
            cache.get_or_capture(key, self.stream, |st| {
                self.launch_exl3_matvec(
                    trellis_col_major_dev, suh_dev, svh_dev, x_buf.ptr, xh_buf.ptr, part_buf.ptr, out_buf.ptr,
                    in_dim as i32, out_dim as i32, k2 as i32, cb_id, split_k as i32, st,
                )
            })?
        };

        let mut ev_start: HipEvent = std::ptr::null_mut();
        let mut ev_end: HipEvent = std::ptr::null_mut();
        self.api.check(unsafe { (self.api.hip_event_create)(&mut ev_start) }, "ev_start")?;
        self.api.check(unsafe { (self.api.hip_event_create)(&mut ev_end) }, "ev_end")?;
        self.api.check(unsafe { (self.api.hip_event_record)(ev_start, self.stream) }, "rec_start")?;
        let t0 = std::time::Instant::now();
        {
            let cache = self.graphs.lock().map_err(|_| "graph mutex poisoned")?;
            for _ in 0..iters {
                cache.launch(exec, self.stream)?;
            }
        }
        let host_launch_us = (t0.elapsed().as_secs_f64() * 1e6 / iters as f64) as f32;
        self.api.check(unsafe { (self.api.hip_event_record)(ev_end, self.stream) }, "rec_end")?;
        self.api.check(unsafe { (self.api.hip_event_synchronize)(ev_end) }, "sync_end")?;

        let mut elapsed_ms = 0.0f32;
        self.api.check(
            unsafe { (self.api.hip_event_elapsed_time)(&mut elapsed_ms, ev_start, ev_end) },
            "elapsed",
        )?;
        unsafe {
            (self.api.hip_event_destroy)(ev_start);
            (self.api.hip_event_destroy)(ev_end);
        }

        let trellis_bytes = (in_dim / 16) * (out_dim / 16) * 16 * k2;
        let total_bytes = (trellis_bytes + in_dim * 6 + out_dim * 6) as f64 * (iters as f64);
        let gb_s = (total_bytes / ((elapsed_ms as f64) * 1e6)) as f32;
        let eff_pct = (gb_s / 215.0) * 100.0;
        Ok((gb_s, eff_pct, host_launch_us, split_k))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_hadamard128_in_m(
        &self,
        src_dev: u64,
        z_gate_opt_dev: u64,
        slots: &[(u64, u64)],
        in_dim: i32,
        m_tokens: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        if slots.is_empty() || slots.len() > 4 || m_tokens == 0 {
            return Err("invalid launch_hadamard128_in_m args".into());
        }
        let mut src = src_dev;
        let mut zg = z_gate_opt_dev;
        let (mut s0, mut d0) = slots[0];
        let (mut s1, mut d1) = slots.get(1).copied().unwrap_or((0, 0));
        let (mut s2, mut d2) = slots.get(2).copied().unwrap_or((0, 0));
        let (mut s3, mut d3) = slots.get(3).copied().unwrap_or((0, 0));
        let mut ni = in_dim;
        let mut args = [
            &mut src as *mut _ as *mut c_void,
            &mut zg as *mut _ as *mut c_void,
            &mut s0 as *mut _ as *mut c_void,
            &mut d0 as *mut _ as *mut c_void,
            &mut s1 as *mut _ as *mut c_void,
            &mut d1 as *mut _ as *mut c_void,
            &mut s2 as *mut _ as *mut c_void,
            &mut d2 as *mut _ as *mut c_void,
            &mut s3 as *mut _ as *mut c_void,
            &mut d3 as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "hadamard128_in_m_f16",
            ((in_dim as u32) / 128, m_tokens as u32, slots.len() as u32),
            (32, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn launch_exl3_ring_flow_m(
        &self,
        jobs_dev: u64,
        items_dev: u64,
        n_items: i32,
        m_tokens: i32,
        grid_x: u32,
        stream: HipStream,
    ) -> Result<(), String> {
        self.launch_exl3_ring_flow_m_k2(jobs_dev, items_dev, n_items, m_tokens, grid_x, 12, stream)
    }

    pub fn launch_exl3_ring_flow_m_k2(
        &self,
        jobs_dev: u64,
        items_dev: u64,
        n_items: i32,
        m_tokens: i32,
        grid_x: u32,
        max_k2: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut jp = jobs_dev;
        let mut ip = items_dev;
        let mut ni = n_items;
        let mut mp = m_tokens;
        let mut args = [
            &mut jp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
        ];
        let use_sg_dense = std::env::var_os("BAREKRNL_SG_DENSE").is_some() && max_k2 <= 12;
        let use_stream = std::env::var_os("BAREKRNL_NO_RING_STREAM").is_none()
            && !use_sg_dense
            && max_k2 <= 12;
        let (kname, bx) = if use_stream {
            let k = if m_tokens <= 4 {
                "exl3_ring_flow_m4_f"
            } else if m_tokens <= 6 {
                "exl3_ring_flow_m6_f"
            } else {
                "exl3_ring_flow_m8_f"
            };
            (k, 320u32)
        } else if use_sg_dense {
            let k = if m_tokens <= 4 {
                "exl3_sg_dense_m4_f"
            } else if m_tokens <= 6 {
                "exl3_sg_dense_m6_f"
            } else {
                "exl3_sg_dense_m8_f"
            };
            (k, 256u32)
        } else {
            let k = if m_tokens <= 4 {
                "exl3_ring_coop_m4_f"
            } else if m_tokens <= 6 {
                "exl3_ring_coop_m6_f"
            } else {
                "exl3_ring_coop_m8_f"
            };
            (k, 256u32)
        };
        self.launch_kernel(kname, (grid_x, 1, 1), (bx, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_exl3_gemm_front8_m(
        &self,
        trellis_f8_dev: u64,
        xh_f16_dev: u64,
        svh_f16_dev: u64,
        y_out_dev: u64,
        in_dim: i32,
        out_dim: i32,
        k2: i32,
        m_tokens: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut tr = trellis_f8_dev;
        let mut xh = xh_f16_dev;
        let mut sv = svh_f16_dev;
        let mut yo = y_out_dev;
        let mut ni = in_dim;
        let mut no = out_dim;
        let mut k = k2;
        let mut mp = m_tokens;
        let mut args = [
            &mut tr as *mut _ as *mut c_void,
            &mut xh as *mut _ as *mut c_void,
            &mut sv as *mut _ as *mut c_void,
            &mut yo as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut no as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "exl3_gemm_front8_m_f32",
            (((out_dim as u32) / 16).div_ceil(8), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_exl3_gemm_front8_splitk(
        &self,
        trellis_f8_dev: u64,
        xh_f16_dev: u64,
        svh_f16_dev: u64,
        y_part_dev: u64,
        y_out_dev: u64,
        in_dim: i32,
        out_dim: i32,
        k2: i32,
        m_tokens: i32,
        split_k: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        if split_k <= 1 || in_dim < 1024 || y_part_dev == 0 {
            return self.launch_exl3_gemm_front8_m(
                trellis_f8_dev,
                xh_f16_dev,
                svh_f16_dev,
                y_out_dev,
                in_dim,
                out_dim,
                k2,
                m_tokens,
                stream,
            );
        }
        let mut tr = trellis_f8_dev;
        let mut xh = xh_f16_dev;
        let mut sv = svh_f16_dev;
        let mut yp = y_part_dev;
        let mut yo = y_out_dev;
        let mut ni = in_dim;
        let mut no = out_dim;
        let mut k = k2;
        let mut mp = m_tokens;
        let mut sk = split_k;
        let mut args = [
            &mut tr as *mut _ as *mut c_void,
            &mut xh as *mut _ as *mut c_void,
            &mut sv as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut no as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut sk as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "exl3_gemm_front8_splitk_f32",
            (((out_dim as u32) / 16).div_ceil(8), split_k as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )?;
        let mut total_elems = m_tokens * out_dim;
        let mut r_args = [
            &mut yp as *mut _ as *mut c_void,
            &mut yo as *mut _ as *mut c_void,
            &mut total_elems as *mut _ as *mut c_void,
            &mut sk as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "reduce_splitk_f32",
            ((total_elems as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut r_args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_group_experts_m(
        &self,
        expert_ids_m_dev: u64,
        active_k_opt_dev: u64,
        m_tokens: i32,
        top_k: i32,
        num_experts: i32,
        metas_out_dev: u64,
        tok_slot_map_dev: u64,
        counts_out_dev: u64,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut eid = expert_ids_m_dev;
        let mut ak = active_k_opt_dev;
        let mut mp = m_tokens;
        let mut tk = top_k;
        let mut ne = num_experts;
        let mut mo = metas_out_dev;
        let mut tsm = tok_slot_map_dev;
        let mut co = counts_out_dev;
        let mut args = [
            &mut eid as *mut _ as *mut c_void,
            &mut ak as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void,
            &mut tsm as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
        ];
        self.launch_kernel("moe_group_experts_m_k", (1, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_group_experts_m64(
        &self,
        expert_ids_m_dev: u64,
        active_k_opt_dev: u64,
        m_tokens: i32,
        top_k: i32,
        num_experts: i32,
        metas_out_dev: u64,
        tok_slot_map_dev: u64,
        counts_out_dev: u64,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut eid = expert_ids_m_dev;
        let mut ak = active_k_opt_dev;
        let mut mp = m_tokens;
        let mut tk = top_k;
        let mut ne = num_experts;
        let mut mo = metas_out_dev;
        let mut tsm = tok_slot_map_dev;
        let mut co = counts_out_dev;
        let mut args = [
            &mut eid as *mut _ as *mut c_void,
            &mut ak as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void,
            &mut tsm as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
        ];
        self.launch_kernel("moe_group_experts_m64_k", (1, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_route_and_group_m(
        &self,
        router_partials_m_dev: u64,
        expert_ids_m_dev: u64,
        expert_weights_m_dev: u64,
        shared_weight_m_dev: u64,
        active_k_m_dev: u64,
        metas_out_dev: u64,
        tok_slot_map_dev: u64,
        counts_out_dev: u64,
        m_tokens: i32,
        num_experts: i32,
        top_k: i32,
        k_min: i32,
        router_split_k: i32,
        tau: f32,
        use_active_k: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut rp = router_partials_m_dev;
        let mut eid = expert_ids_m_dev;
        let mut ewt = expert_weights_m_dev;
        let mut swt = shared_weight_m_dev;
        let mut akm = active_k_m_dev;
        let mut mo = metas_out_dev;
        let mut tsm = tok_slot_map_dev;
        let mut co = counts_out_dev;
        let mut mi = m_tokens;
        let mut ne = num_experts;
        let mut tk = top_k;
        let mut km = k_min;
        let mut rsk = router_split_k;
        let mut t = tau;
        let mut uak = use_active_k;
        let mut args = [
            &mut rp as *mut _ as *mut c_void,
            &mut eid as *mut _ as *mut c_void,
            &mut ewt as *mut _ as *mut c_void,
            &mut swt as *mut _ as *mut c_void,
            &mut akm as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void,
            &mut tsm as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut km as *mut _ as *mut c_void,
            &mut rsk as *mut _ as *mut c_void,
            &mut t as *mut _ as *mut c_void,
            &mut uak as *mut _ as *mut c_void,
        ];
        self.launch_kernel("moe_route_and_group_m_f32", (1, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    pub fn launch_gdn_conv_commit_all(
        &self,
        descs_dev: u64,
        n_layers: i32,
        max_c_dim: usize,
        pos0: i32,
        n_acc: i32,
        branch_start: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut dp = descs_dev;
        let mut nl = n_layers;
        let mut p0 = pos0;
        let mut na = n_acc;
        let mut bs = branch_start;
        let mut args = [
            &mut dp as *mut _ as *mut c_void,
            &mut nl as *mut _ as *mut c_void,
            &mut p0 as *mut _ as *mut c_void,
            &mut na as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
        ];
        let gx = (max_c_dim as u32).div_ceil(256).max(1);
        self.launch_kernel(
            "gdn_conv_commit_all_f32",
            (gx, n_layers as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_sg_xh_and_prep_m(
        &self,
        x_m_dev: u64,
        metas_dev: u64,
        counts_dev: u64,
        gu_dev: u64,
        dn_dev: u64,
        bases_dev: u64,
        sh_g_tiles: u64,
        sh_g_suh: u64,
        sh_g_svh: u64,
        sh_u_tiles: u64,
        sh_u_suh: u64,
        sh_u_svh: u64,
        sh_d_tiles: u64,
        sh_d_suh: u64,
        sh_d_svh: u64,
        moe_xh_dev: u64,
        moe_up_xh_dev: u64,
        moe_mid_xh_dev: u64,
        gate_part_dev: u64,
        up_part_dev: u64,
        down_part_dev: u64,
        hidden: i32,
        inter: i32,
        exp_k2: i32,
        sh_k2: i32,
        max_jobs: u32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut xm = x_m_dev;
        let mut mt = metas_dev;
        let mut ct = counts_dev;
        let mut gu = gu_dev;
        let mut dn = dn_dev;
        let mut bs = bases_dev;
        let (mut sgt, mut sgs, mut sgv) = (sh_g_tiles, sh_g_suh, sh_g_svh);
        let (mut sut, mut sus, mut suv) = (sh_u_tiles, sh_u_suh, sh_u_svh);
        let (mut sdt, mut sds, mut sdv) = (sh_d_tiles, sh_d_suh, sh_d_svh);
        let (mut mxh, mut muxh, mut mmxh) = (moe_xh_dev, moe_up_xh_dev, moe_mid_xh_dev);
        let (mut gp, mut up, mut dp) = (gate_part_dev, up_part_dev, down_part_dev);
        let (mut hd, mut it, mut ek, mut sk) = (hidden, inter, exp_k2, sh_k2);
        let mut args = [
            &mut xm as *mut _ as *mut c_void,
            &mut mt as *mut _ as *mut c_void,
            &mut ct as *mut _ as *mut c_void,
            &mut gu as *mut _ as *mut c_void,
            &mut dn as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut sgt as *mut _ as *mut c_void,
            &mut sgs as *mut _ as *mut c_void,
            &mut sgv as *mut _ as *mut c_void,
            &mut sut as *mut _ as *mut c_void,
            &mut sus as *mut _ as *mut c_void,
            &mut suv as *mut _ as *mut c_void,
            &mut sdt as *mut _ as *mut c_void,
            &mut sds as *mut _ as *mut c_void,
            &mut sdv as *mut _ as *mut c_void,
            &mut mxh as *mut _ as *mut c_void,
            &mut muxh as *mut _ as *mut c_void,
            &mut mmxh as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut up as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut it as *mut _ as *mut c_void,
            &mut ek as *mut _ as *mut c_void,
            &mut sk as *mut _ as *mut c_void,
        ];
        self.launch_kernel(
            "moe_sg_xh_and_prep_m_f16",
            ((hidden as u32) / 128, max_jobs, 2),
            (32, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn launch_moe_sg_decode_m(
        &self,
        gu_dev: u64,
        dn_dev: u64,
        ctl_dev: u64,
        counts_dev: u64,
        m_toks: usize,
        grid_x: u32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut gu = gu_dev;
        let mut dn = dn_dev;
        let mut ctl = ctl_dev;
        let mut ct = counts_dev;
        let mut args = [
            &mut gu as *mut _ as *mut c_void,
            &mut dn as *mut _ as *mut c_void,
            &mut ctl as *mut _ as *mut c_void,
            &mut ct as *mut _ as *mut c_void,
        ];
        let k_name = if m_toks <= 4 {
            "moe_sg_decode_m4_f32"
        } else {
            "moe_sg_decode_m8_f32"
        };
        self.launch_kernel(k_name, (grid_x, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_sg_decode_m_k2(
        &self,
        gu_dev: u64,
        dn_dev: u64,
        ctl_dev: u64,
        counts_dev: u64,
        m_toks: usize,
        routed_k2: i32,
        shared_k2: i32,
        grid_x: u32,
        stream: HipStream,
    ) -> Result<(), String> {
        let mut gu = gu_dev;
        let mut dn = dn_dev;
        let mut ctl = ctl_dev;
        let mut ct = counts_dev;
        let mut args = [
            &mut gu as *mut _ as *mut c_void,
            &mut dn as *mut _ as *mut c_void,
            &mut ctl as *mut _ as *mut c_void,
            &mut ct as *mut _ as *mut c_void,
        ];
        let k_name = if m_toks <= 4
            && routed_k2 == 10
            && shared_k2 == 16
            && std::env::var_os("BAREKRNL_NO_MOE_SG_K5_LDS").is_none()
        {
            "moe_sg_decode_k5_k8_m4_f32"
        } else if m_toks <= 4 {
            "moe_sg_decode_m4_f32"
        } else {
            "moe_sg_decode_m8_f32"
        };
        self.launch_kernel(k_name, (grid_x, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hipblaslt_gemm_f16(
        &self,
        w_f16_dev: u64,
        x_f16_dev: u64,
        y_dev: u64,
        m: i32,
        n: i32,
        k: i32,
        batch: i32,
        stride_a: i64,
        stride_b: i64,
        stride_c: i64,
        out_f32: bool,
        alpha: f32,
        beta: f32,
        stream: HipStream,
    ) -> Result<(), String> {
        if m <= 0 || n <= 0 || k <= 0 || batch <= 0 {
            return Ok(());
        }
        let mut guard = self
            .hipblaslt
            .lock()
            .map_err(|_| "hipblaslt mutex poisoned".to_string())?;
        if guard.is_none() {
            *guard = Some(HipblasLtRunner::new(self.api.clone())?);
        }
        let runner = guard.as_mut().expect("runner initialized");
        let key = HipblasLtKey {
            m,
            n,
            k,
            batch,
            out_f32,
            stride_a: if batch > 1 { stride_a } else { 0 },
            stride_b: if batch > 1 { stride_b } else { 0 },
            stride_c: if batch > 1 { stride_c } else { 0 },
        };
        let lt = runner.lt;
        let handle = runner.handle;
        let ws_ptr = runner.workspace.ptr as *mut c_void;
        let _ = runner.build_plan(key, w_f16_dev, x_f16_dev, y_dev, beta, stream)?;
        let plan = runner.cache.get(&key).expect("plan present");
        let st = unsafe {
            (lt.matmul)(
                handle,
                plan.desc,
                &alpha as *const _ as *const c_void,
                w_f16_dev as *const c_void,
                plan.a_layout,
                x_f16_dev as *const c_void,
                plan.b_layout,
                &beta as *const _ as *const c_void,
                y_dev as *const c_void,
                plan.c_layout,
                y_dev as *mut c_void,
                plan.c_layout,
                &plan.algo,
                ws_ptr,
                plan.ws_bytes,
                stream,
            )
        };
        if st != HIPBLAS_STATUS_SUCCESS {
            return Err(format!(
                "hipblasLtMatmul failed: status={st} m={m} n={n} k={k} batch={batch}"
            ));
        }
        Ok(())
    }
}

impl Drop for HipRuntime {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.hipblaslt.lock() {
            *guard = None;
        }
        for &m in &self.modules {
            unsafe {
                (self.api.hip_module_unload)(m);
            }
        }
        if !self.aux_stream.is_null() {
            unsafe {
                (self.api.hip_stream_destroy)(self.aux_stream);
            }
        }
        if !self.stream.is_null() {
            unsafe {
                (self.api.hip_stream_destroy)(self.stream);
            }
        }
    }
}

impl DeviceBackend for HipRuntime {
    fn kind(&self) -> DeviceKind {
        DeviceKind::HipGpu { arch_gfx: 1151 }
    }

    fn name(&self) -> &str {
        &self.isa.gcn_arch_name
    }

    fn is_available(&self) -> bool {
        !self.funcs.is_empty()
    }

    fn telemetry(&self) -> RooflineTelemetry {
        self.arbiter.snapshot(self.autotune.measured_m1_gb_s, 0.0)
    }

    fn alloc_unified(&self, bytes: usize) -> Result<Arc<dyn UnifiedBuffer>, String> {
        Ok(Arc::new(self.alloc_mapped_uma_slab(bytes)?))
    }
}

fn has_core_hsaco(dir: &Path) -> bool {
    dir.is_dir() && (dir.join("exl3_repack.hsaco").is_file() || dir.join("qwen4_ops.hsaco").is_file())
}

pub fn resolve_hsaco_dir_with(
    hsaco_dir: Option<&Path>,
    env_dir: Option<&str>,
    cwd_candidate: Option<&Path>,
    exe_path: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(d) = hsaco_dir {
        if d.is_dir() {
            return Ok(d.to_path_buf());
        }
        return Err(format!("explicit HSACO directory does not exist: {}", d.display()));
    }
    if let Some(v) = env_dir.filter(|s| !s.is_empty()) {
        let p = PathBuf::from(v);
        if p.is_dir() {
            return Ok(p);
        }
        return Err(format!("BAREKRNL_HSACO_DIR does not exist: {}", p.display()));
    }
    let mut searched = Vec::new();
    let cwd_rel = cwd_candidate.unwrap_or_else(|| Path::new("build/hsaco"));
    searched.push(cwd_rel.to_path_buf());
    if has_core_hsaco(cwd_rel) {
        return Ok(cwd_rel.to_path_buf());
    }
    if let Some(exe) = exe_path
        && let Some(exe_dir) = exe.parent()
    {
        let mut candidates = vec![
            exe_dir.join("hsaco"),
            exe_dir.join("build/hsaco"),
            exe_dir.join("../build/hsaco"),
            exe_dir.join("../../build/hsaco"),
            exe_dir.join("../share/barekrnl/hsaco"),
        ];
        if let Ok(canon) = std::fs::canonicalize(exe)
            && let Some(cdir) = canon.parent()
            && cdir != exe_dir
        {
            candidates.push(cdir.join("hsaco"));
            candidates.push(cdir.join("build/hsaco"));
            candidates.push(cdir.join("../build/hsaco"));
            candidates.push(cdir.join("../../build/hsaco"));
        }
        for c in candidates {
            searched.push(c.clone());
            if has_core_hsaco(&c) {
                return Ok(c);
            }
        }
    }
    if cwd_rel.is_dir() {
        return Ok(cwd_rel.to_path_buf());
    }
    let list: Vec<String> = searched.into_iter().map(|p| p.display().to_string()).collect();
    Err(format!(
        "HSACO directory not found; searched [{}] (set BAREKRNL_HSACO_DIR)",
        list.join(", ")
    ))
}

pub fn resolve_hsaco_dir(hsaco_dir: Option<&Path>) -> Result<PathBuf, String> {
    let env_val = std::env::var("BAREKRNL_HSACO_DIR").ok();
    let exe = std::env::current_exe().ok();
    resolve_hsaco_dir_with(hsaco_dir, env_val.as_deref(), None, exe.as_deref())
}

#[cfg(test)]
mod hsaco_resolve_tests {
    use super::*;

    #[test]
    fn resolves_from_exe_ancestor_when_cwd_lacks_build_hsaco() {
        let base = std::env::temp_dir().join(format!("bk_hsaco_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let hsaco = base.join("build/hsaco");
        let bin_dir = base.join("target/release");
        std::fs::create_dir_all(&hsaco).unwrap();
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::write(hsaco.join("qwen4_ops.hsaco"), b"stub").unwrap();
        let exe = bin_dir.join("barekrnl");
        std::fs::write(&exe, b"bin").unwrap();

        let missing_cwd = base.join("empty/build/hsaco");
        let got = resolve_hsaco_dir_with(None, None, Some(&missing_cwd), Some(&exe)).unwrap();
        assert!(got.ends_with("build/hsaco"));
        assert!(has_core_hsaco(&got));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn errors_clearly_on_missing_explicit_or_unresolvable_hsaco() {
        let missing = PathBuf::from("/tmp/definitely_missing_hsaco_dir_12345");
        let err = resolve_hsaco_dir_with(Some(&missing), None, Some(&missing), None).unwrap_err();
        assert!(err.contains("explicit HSACO directory does not exist"));

        let err2 = resolve_hsaco_dir_with(None, None, Some(&missing), None).unwrap_err();
        assert!(err2.contains("HSACO directory not found"));
    }
}
