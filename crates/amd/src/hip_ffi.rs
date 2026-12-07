use libloading::Library;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::path::PathBuf;
use std::sync::Arc;

pub type HipError = c_int;
pub type HipStream = *mut c_void;
pub type HipEvent = *mut c_void;
pub type HipModule = *mut c_void;
pub type HipFunction = *mut c_void;
pub type HipGraph = *mut c_void;
pub type HipGraphExec = *mut c_void;

pub const HIP_SUCCESS: HipError = 0;
pub const HIP_ERROR_NOT_READY: HipError = 600;
pub const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const HIP_HOST_MALLOC_MAPPED: c_uint = 0x02;
pub const HIP_HOST_REGISTER_PORTABLE: c_uint = 0x01;
pub const HIP_HOST_REGISTER_MAPPED: c_uint = 0x02;
pub const HIP_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;
pub const HIP_STREAM_NON_BLOCKING: c_uint = 0x01;

pub type HipblasLtHandle = *mut c_void;
pub type HipblasLtMatmulDesc = *mut c_void;
pub type HipblasLtMatrixLayout = *mut c_void;
pub type HipblasLtMatmulPref = *mut c_void;
pub type HipblasStatus = c_int;

pub const HIPBLAS_STATUS_SUCCESS: HipblasStatus = 0;
pub const HIP_R_32F: u32 = 0;
pub const HIP_R_16F: u32 = 2;
pub const HIPBLAS_COMPUTE_32F: c_int = 2;
pub const HIPBLAS_OP_N: c_int = 111;
pub const HIPBLAS_OP_T: c_int = 112;
pub const HIPBLASLT_MATMUL_DESC_TRANSA: c_int = 0;
pub const HIPBLASLT_MATMUL_DESC_TRANSB: c_int = 1;
pub const HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT: c_int = 0;
pub const HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: c_int = 1;
pub const HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct HipblasLtMatmulAlgo {
    pub data: [u8; 16],
    pub max_workspace_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct HipblasLtMatmulHeuristicResult {
    pub algo: HipblasLtMatmulAlgo,
    pub workspace_size: usize,
    pub state: HipblasStatus,
    pub waves_count: f32,
    pub reserved: [c_int; 4],
}

#[derive(Clone, Copy)]
pub struct HipblasLtApi {
    pub create: unsafe extern "C" fn(*mut HipblasLtHandle) -> HipblasStatus,
    pub destroy: unsafe extern "C" fn(HipblasLtHandle) -> HipblasStatus,
    pub matmul_desc_create:
        unsafe extern "C" fn(*mut HipblasLtMatmulDesc, c_int, u32) -> HipblasStatus,
    pub matmul_desc_destroy: unsafe extern "C" fn(HipblasLtMatmulDesc) -> HipblasStatus,
    pub matmul_desc_set_attribute:
        unsafe extern "C" fn(HipblasLtMatmulDesc, c_int, *const c_void, usize) -> HipblasStatus,
    pub matrix_layout_create:
        unsafe extern "C" fn(*mut HipblasLtMatrixLayout, u32, u64, u64, i64) -> HipblasStatus,
    pub matrix_layout_destroy: unsafe extern "C" fn(HipblasLtMatrixLayout) -> HipblasStatus,
    pub matrix_layout_set_attribute:
        unsafe extern "C" fn(HipblasLtMatrixLayout, c_int, *const c_void, usize) -> HipblasStatus,
    pub matmul_pref_create: unsafe extern "C" fn(*mut HipblasLtMatmulPref) -> HipblasStatus,
    pub matmul_pref_destroy: unsafe extern "C" fn(HipblasLtMatmulPref) -> HipblasStatus,
    pub matmul_pref_set_attribute:
        unsafe extern "C" fn(HipblasLtMatmulPref, c_int, *const c_void, usize) -> HipblasStatus,
    pub matmul_algo_get_heuristic: unsafe extern "C" fn(
        HipblasLtHandle,
        HipblasLtMatmulDesc,
        HipblasLtMatrixLayout,
        HipblasLtMatrixLayout,
        HipblasLtMatrixLayout,
        HipblasLtMatrixLayout,
        HipblasLtMatmulPref,
        c_int,
        *mut HipblasLtMatmulHeuristicResult,
        *mut c_int,
    ) -> HipblasStatus,
    pub matmul: unsafe extern "C" fn(
        HipblasLtHandle,
        HipblasLtMatmulDesc,
        *const c_void,
        *const c_void,
        HipblasLtMatrixLayout,
        *const c_void,
        HipblasLtMatrixLayout,
        *const c_void,
        *const c_void,
        HipblasLtMatrixLayout,
        *mut c_void,
        HipblasLtMatrixLayout,
        *const HipblasLtMatmulAlgo,
        *mut c_void,
        usize,
        HipStream,
    ) -> HipblasStatus,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HipDevicePropRaw {
    pub bytes: [u8; 2048],
}

pub struct HipApi {
    _hip_lib: Library,
    _hipblaslt_lib: Option<Library>,
    pub hipblaslt: Option<HipblasLtApi>,
    pub hip_get_device_count: unsafe extern "C" fn(*mut c_int) -> HipError,
    pub hip_set_device: unsafe extern "C" fn(c_int) -> HipError,
    pub hip_device_synchronize: unsafe extern "C" fn() -> HipError,
    pub hip_get_error_string: unsafe extern "C" fn(HipError) -> *const c_char,
    pub hip_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> HipError,
    pub hip_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> HipError,
    pub hip_malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError,
    pub hip_free: unsafe extern "C" fn(*mut c_void) -> HipError,
    pub hip_host_malloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> HipError,
    pub hip_host_free: unsafe extern "C" fn(*mut c_void) -> HipError,
    pub hip_host_register: unsafe extern "C" fn(*mut c_void, usize, c_uint) -> HipError,
    pub hip_host_unregister: unsafe extern "C" fn(*mut c_void) -> HipError,
    pub hip_host_get_device_pointer:
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_uint) -> HipError,
    pub hip_memcpy:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> HipError,
    pub hip_memcpy_async:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, HipStream) -> HipError,
    pub hip_memset_async: unsafe extern "C" fn(*mut c_void, c_int, usize, HipStream) -> HipError,
    pub hip_stream_create: unsafe extern "C" fn(*mut HipStream) -> HipError,
    pub hip_stream_create_with_priority:
        unsafe extern "C" fn(*mut HipStream, c_uint, c_int) -> HipError,
    pub hip_device_get_stream_priority_range:
        unsafe extern "C" fn(*mut c_int, *mut c_int) -> HipError,
    pub hip_stream_wait_event: unsafe extern "C" fn(HipStream, HipEvent, c_uint) -> HipError,
    pub hip_stream_destroy: unsafe extern "C" fn(HipStream) -> HipError,
    pub hip_stream_synchronize: unsafe extern "C" fn(HipStream) -> HipError,
    pub hip_event_create: unsafe extern "C" fn(*mut HipEvent) -> HipError,
    pub hip_event_destroy: unsafe extern "C" fn(HipEvent) -> HipError,
    pub hip_event_record: unsafe extern "C" fn(HipEvent, HipStream) -> HipError,
    pub hip_event_query: unsafe extern "C" fn(HipEvent) -> HipError,
    pub hip_event_synchronize: unsafe extern "C" fn(HipEvent) -> HipError,
    pub hip_event_elapsed_time: unsafe extern "C" fn(*mut f32, HipEvent, HipEvent) -> HipError,
    pub hip_module_load_data: unsafe extern "C" fn(*mut HipModule, *const c_void) -> HipError,
    pub hip_module_unload: unsafe extern "C" fn(HipModule) -> HipError,
    pub hip_module_get_function:
        unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> HipError,
    pub hip_module_launch_kernel: unsafe extern "C" fn(
        HipFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        HipStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> HipError,
    pub hip_stream_begin_capture: unsafe extern "C" fn(HipStream, c_int) -> HipError,
    pub hip_stream_end_capture: unsafe extern "C" fn(HipStream, *mut HipGraph) -> HipError,
    pub hip_graph_instantiate: unsafe extern "C" fn(
        *mut HipGraphExec,
        HipGraph,
        *mut c_void,
        *mut c_char,
        usize,
    ) -> HipError,
    pub hip_graph_launch: unsafe extern "C" fn(HipGraphExec, HipStream) -> HipError,
    pub hip_graph_exec_destroy: unsafe extern "C" fn(HipGraphExec) -> HipError,
    pub hip_graph_destroy: unsafe extern "C" fn(HipGraph) -> HipError,
}

unsafe impl Send for HipApi {}
unsafe impl Sync for HipApi {}

fn search_lib_candidates(name: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(dir) = std::env::var("BAREKRNL_HIP_LIB_DIR") {
        out.push(PathBuf::from(dir).join(name));
    }
    out.push(PathBuf::from("/var/lib/kisport/crucible/toolchain/therock-10.1.0/lib").join(name));
    out.push(PathBuf::from("/opt/rocm/lib").join(name));
    out.push(PathBuf::from("/opt/rocm/lib64").join(name));
    out.push(PathBuf::from(name));
    out
}

impl HipApi {
    pub fn load() -> Result<Arc<Self>, String> {
        let mut loaded = None;
        let mut last_err = String::new();
        for cand in search_lib_candidates("libamdhip64.so") {
            match unsafe { Library::new(&cand) } {
                Ok(lib) => {
                    loaded = Some(lib);
                    break;
                }
                Err(e) => {
                    last_err = format!("{}: {e}", cand.display());
                }
            }
        }
        let hip_lib = loaded.ok_or_else(|| format!("dlopen libamdhip64.so failed: {last_err}"))?;

        let hipblaslt_lib = if cfg!(feature = "hipblaslt-opt") {
            search_lib_candidates("libhipblaslt.so")
                .into_iter()
                .find_map(|p| unsafe { Library::new(&p).ok() })
        } else {
            None
        };

        let hipblaslt = hipblaslt_lib.as_ref().and_then(|lib| unsafe {
            Some(HipblasLtApi {
                create: *lib.get(b"hipblasLtCreate\0").ok()?,
                destroy: *lib.get(b"hipblasLtDestroy\0").ok()?,
                matmul_desc_create: *lib.get(b"hipblasLtMatmulDescCreate\0").ok()?,
                matmul_desc_destroy: *lib.get(b"hipblasLtMatmulDescDestroy\0").ok()?,
                matmul_desc_set_attribute: *lib.get(b"hipblasLtMatmulDescSetAttribute\0").ok()?,
                matrix_layout_create: *lib.get(b"hipblasLtMatrixLayoutCreate\0").ok()?,
                matrix_layout_destroy: *lib.get(b"hipblasLtMatrixLayoutDestroy\0").ok()?,
                matrix_layout_set_attribute: *lib
                    .get(b"hipblasLtMatrixLayoutSetAttribute\0")
                    .ok()?,
                matmul_pref_create: *lib.get(b"hipblasLtMatmulPreferenceCreate\0").ok()?,
                matmul_pref_destroy: *lib.get(b"hipblasLtMatmulPreferenceDestroy\0").ok()?,
                matmul_pref_set_attribute: *lib
                    .get(b"hipblasLtMatmulPreferenceSetAttribute\0")
                    .ok()?,
                matmul_algo_get_heuristic: *lib
                    .get(b"hipblasLtMatmulAlgoGetHeuristic\0")
                    .ok()?,
                matmul: *lib.get(b"hipblasLtMatmul\0").ok()?,
            })
        });

        unsafe {
            macro_rules! sym {
                ($name:literal) => {
                    *hip_lib
                        .get($name)
                        .map_err(|e| format!("missing HIP symbol {}: {e}", std::str::from_utf8_unchecked($name)))?
                };
            }
            Ok(Arc::new(Self {
                hip_get_device_count: sym!(b"hipGetDeviceCount\0"),
                hip_set_device: sym!(b"hipSetDevice\0"),
                hip_device_synchronize: sym!(b"hipDeviceSynchronize\0"),
                hip_get_error_string: sym!(b"hipGetErrorString\0"),
                hip_device_get_name: sym!(b"hipDeviceGetName\0"),
                hip_device_get_attribute: sym!(b"hipDeviceGetAttribute\0"),
                hip_malloc: sym!(b"hipMalloc\0"),
                hip_free: sym!(b"hipFree\0"),
                hip_host_malloc: sym!(b"hipHostMalloc\0"),
                hip_host_free: sym!(b"hipHostFree\0"),
                hip_host_register: sym!(b"hipHostRegister\0"),
                hip_host_unregister: sym!(b"hipHostUnregister\0"),
                hip_host_get_device_pointer: sym!(b"hipHostGetDevicePointer\0"),
                hip_memcpy: sym!(b"hipMemcpy\0"),
                hip_memcpy_async: sym!(b"hipMemcpyAsync\0"),
                hip_memset_async: sym!(b"hipMemsetAsync\0"),
                hip_stream_create: sym!(b"hipStreamCreate\0"),
                hip_stream_create_with_priority: sym!(b"hipStreamCreateWithPriority\0"),
                hip_device_get_stream_priority_range: sym!(b"hipDeviceGetStreamPriorityRange\0"),
                hip_stream_wait_event: sym!(b"hipStreamWaitEvent\0"),
                hip_stream_destroy: sym!(b"hipStreamDestroy\0"),
                hip_stream_synchronize: sym!(b"hipStreamSynchronize\0"),
                hip_event_create: sym!(b"hipEventCreate\0"),
                hip_event_destroy: sym!(b"hipEventDestroy\0"),
                hip_event_record: sym!(b"hipEventRecord\0"),
                hip_event_query: sym!(b"hipEventQuery\0"),
                hip_event_synchronize: sym!(b"hipEventSynchronize\0"),
                hip_event_elapsed_time: sym!(b"hipEventElapsedTime\0"),
                hip_module_load_data: sym!(b"hipModuleLoadData\0"),
                hip_module_unload: sym!(b"hipModuleUnload\0"),
                hip_module_get_function: sym!(b"hipModuleGetFunction\0"),
                hip_module_launch_kernel: sym!(b"hipModuleLaunchKernel\0"),
                hip_stream_begin_capture: sym!(b"hipStreamBeginCapture\0"),
                hip_stream_end_capture: sym!(b"hipStreamEndCapture\0"),
                hip_graph_instantiate: sym!(b"hipGraphInstantiate\0"),
                hip_graph_launch: sym!(b"hipGraphLaunch\0"),
                hip_graph_exec_destroy: sym!(b"hipGraphExecDestroy\0"),
                hip_graph_destroy: sym!(b"hipGraphDestroy\0"),
                _hip_lib: hip_lib,
                _hipblaslt_lib: hipblaslt_lib,
                hipblaslt,
            }))
        }
    }

    pub fn has_hipblaslt(&self) -> bool {
        self.hipblaslt.is_some()
    }

    pub fn check(&self, err: HipError, ctx: &str) -> Result<(), String> {
        if err == HIP_SUCCESS {
            Ok(())
        } else {
            let msg = unsafe {
                let ptr = (self.hip_get_error_string)(err);
                if ptr.is_null() {
                    "unknown HIP error".to_string()
                } else {
                    CStr::from_ptr(ptr).to_string_lossy().into_owned()
                }
            };
            Err(format!("HIP error at {ctx}: ({err}) {msg}"))
        }
    }

    pub fn device_count(&self) -> Result<i32, String> {
        let mut n = 0;
        self.check(unsafe { (self.hip_get_device_count)(&mut n) }, "hipGetDeviceCount")?;
        Ok(n)
    }

    pub fn device_name(&self, dev: i32) -> Result<String, String> {
        let mut buf = [0u8; 256];
        self.check(
            unsafe { (self.hip_device_get_name)(buf.as_mut_ptr() as *mut c_char, 256, dev) },
            "hipDeviceGetName",
        )?;
        let cstr = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) };
        Ok(cstr.to_string_lossy().into_owned())
    }

    pub fn multiprocessor_count(&self, dev: i32) -> i32 {
        // hipDeviceAttributeMultiprocessorCount = 65 in ROCm hip_runtime_api.h
        let mut cu = 0;
        let rc = unsafe { (self.hip_device_get_attribute)(&mut cu, 65, dev) };
        if rc == HIP_SUCCESS && cu > 0 { cu } else { 40 }
    }

    pub fn load_hsaco(&self, bytes: &[u8]) -> Result<HipModule, String> {
        let mut m: HipModule = std::ptr::null_mut();
        self.check(
            unsafe { (self.hip_module_load_data)(&mut m, bytes.as_ptr() as *const c_void) },
            "hipModuleLoadData",
        )?;
        Ok(m)
    }

    pub fn get_function(&self, module: HipModule, name: &str) -> Result<HipFunction, String> {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        let mut f: HipFunction = std::ptr::null_mut();
        self.check(
            unsafe { (self.hip_module_get_function)(&mut f, module, cname.as_ptr()) },
            name,
        )?;
        Ok(f)
    }
}
