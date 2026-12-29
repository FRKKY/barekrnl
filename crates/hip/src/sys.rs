//! Raw HIP runtime declarations: only the subset Gufo uses.

use std::ffi::{c_char, c_void};

pub type HipError = i32;
pub type HipStream = *mut c_void;
pub type HipEvent = *mut c_void;
pub type HipGraph = *mut c_void;
pub type HipGraphExec = *mut c_void;
pub type HipGraphNode = *mut c_void;
pub type HipMemPool = *mut c_void;
pub type HipFunction = *mut c_void;

pub const HIP_SUCCESS: HipError = 0;
pub const HIP_ERROR_INVALID_VALUE: HipError = 1;
/// `hipErrorNotMapped`.
pub const HIP_ERROR_NOT_MAPPED: HipError = 211;
pub const HIP_ERROR_NOT_READY: HipError = 600;
pub const HIP_STREAM_NON_BLOCKING: u32 = 0x1;
pub const HIP_EVENT_DEFAULT: u32 = 0x0;
pub const HIP_EVENT_DISABLE_TIMING: u32 = 0x2;
/// `hipEventReleaseToSystem`: a completed event makes the work before it
/// visible system-wide (host reads of pinned pages after waiting on it).
pub const HIP_EVENT_RELEASE_TO_SYSTEM: u32 = 0x8000_0000;
pub const HIP_HOST_MALLOC_DEFAULT: u32 = 0x0;
pub const HIP_HOST_MALLOC_MAPPED: u32 = 0x2;
pub const HIP_MEM_ATTACH_GLOBAL: u32 = 0x1;
pub const HIP_MEM_ADVISE_SET_PREFERRED_LOCATION: i32 = 3;
pub const HIP_MEM_ADVISE_SET_COARSE_GRAIN: i32 = 100;
pub const HIP_CPU_DEVICE_ID: i32 = -1;
pub const HIP_HOST_REGISTER_MAPPED: u32 = 0x2;
pub const HIP_HOST_REGISTER_READ_ONLY: u32 = 0x08;
pub const HIP_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;
/// `hipMemcpyDefault`: the runtime tells host from device by the pointers.
pub const HIP_MEMCPY_DEFAULT: i32 = 4;
pub const HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL: i32 = 1;
/// `hipStreamCaptureStatusActive`.
pub const HIP_STREAM_CAPTURE_STATUS_ACTIVE: i32 = 1;
pub const HIP_MEM_POOL_ATTR_RELEASE_THRESHOLD: i32 = 0x4;
pub const HIP_MEM_POOL_ATTR_RESERVED_MEM_CURRENT: i32 = 0x5;

/// `hipMemGenericAllocationHandle_t`: a physical allocation of the virtual
/// memory management API.
pub type HipMemHandle = *mut c_void;
/// `hipDeviceAttributeVirtualMemoryManagementSupported`.
pub const HIP_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: i32 = 89;
/// `hipMemAllocationTypePinned`.
pub const HIP_MEM_ALLOCATION_TYPE_PINNED: i32 = 0x1;
/// `hipMemHandleTypeNone`.
pub const HIP_MEM_HANDLE_TYPE_NONE: i32 = 0x0;
/// `hipMemHandleTypePosixFileDescriptor`: pages exportable as a file
/// descriptor (a Linux dma-buf).
pub const HIP_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR: i32 = 0x1;
/// `hipMemLocationTypeDevice`.
pub const HIP_MEM_LOCATION_TYPE_DEVICE: i32 = 0x1;
/// `hipMemAccessFlagsProtReadWrite`.
pub const HIP_MEM_ACCESS_FLAGS_PROT_READ_WRITE: i32 = 3;
/// `hipMemAllocationGranularityMinimum`.
pub const HIP_MEM_ALLOCATION_GRANULARITY_MINIMUM: i32 = 0x0;

/// `hipMemLocation`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HipMemLocation {
    pub kind: i32,
    pub id: i32,
}

/// `allocFlags` of `hipMemAllocationProp`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HipMemAllocFlags {
    pub compression_type: u8,
    pub gpu_direct_rdma_capable: u8,
    pub usage: u16,
    /// Must be zero on CUDA; padding in HIP's struct.
    pub reserved: [u8; 4],
}

// What the driver reads ends on CUDA's reserved bytes, with no padding left.
const _: () = assert!(size_of::<HipMemAllocationProp>() == 32);

/// `hipMemAllocationProp` (the union of `requestedHandleType` and
/// `requestedHandleTypes` is one `int`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HipMemAllocationProp {
    pub kind: i32,
    pub requested_handle_types: i32,
    pub location: HipMemLocation,
    pub win32_handle_meta_data: *mut c_void,
    pub alloc_flags: HipMemAllocFlags,
}

/// `hipMemAccessDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HipMemAccessDesc {
    pub location: HipMemLocation,
    pub flags: i32,
}

// The layouts of hip_runtime_api.h of the qualified ROCm release.
const _: () = assert!(size_of::<HipMemAllocationProp>() == 32);
const _: () = assert!(std::mem::offset_of!(HipMemAllocationProp, location) == 8);
const _: () = assert!(std::mem::offset_of!(HipMemAllocationProp, win32_handle_meta_data) == 16);
const _: () = assert!(std::mem::offset_of!(HipMemAllocationProp, alloc_flags) == 24);
const _: () = assert!(size_of::<HipMemAccessDesc>() == 12);

// SAFETY: signatures match hip_runtime_api.h of the qualified ROCm release.
unsafe extern "C" {
    pub fn hipGetErrorString(error: HipError) -> *const c_char;
    pub fn hipGetErrorName(error: HipError) -> *const c_char;
    pub fn hipGetDeviceCount(count: *mut i32) -> HipError;
    pub fn hipDeviceGetPCIBusId(pci_bus_id: *mut c_char, len: i32, device: i32) -> HipError;
    pub fn hipRuntimeGetVersion(version: *mut i32) -> HipError;
    pub fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> HipError;
    pub fn hipGetFuncBySymbol(function: *mut HipFunction, symbol: *const c_void) -> HipError;

    pub fn hipStreamCreateWithFlags(stream: *mut HipStream, flags: u32) -> HipError;
    pub fn hipStreamCreateWithPriority(
        stream: *mut HipStream,
        flags: u32,
        priority: i32,
    ) -> HipError;
    pub fn hipStreamDestroy(stream: HipStream) -> HipError;
    pub fn hipStreamSynchronize(stream: HipStream) -> HipError;
    pub fn hipStreamQuery(stream: HipStream) -> HipError;
    pub fn hipGetLastError() -> HipError;
    pub fn hipDeviceSynchronize() -> HipError;

    pub fn hipEventCreateWithFlags(event: *mut HipEvent, flags: u32) -> HipError;
    pub fn hipEventDestroy(event: HipEvent) -> HipError;
    pub fn hipEventRecord(event: HipEvent, stream: HipStream) -> HipError;
    pub fn hipStreamWaitEvent(stream: HipStream, event: HipEvent, flags: u32) -> HipError;
    pub fn hipEventSynchronize(event: HipEvent) -> HipError;
    pub fn hipEventQuery(event: HipEvent) -> HipError;
    pub fn hipEventElapsedTime(ms: *mut f32, start: HipEvent, stop: HipEvent) -> HipError;

    pub fn hipStreamBeginCapture(stream: HipStream, mode: i32) -> HipError;
    pub fn hipStreamEndCapture(stream: HipStream, graph: *mut HipGraph) -> HipError;
    pub fn hipStreamIsCapturing(stream: HipStream, status: *mut i32) -> HipError;
    pub fn hipGraphInstantiate(
        exec: *mut HipGraphExec,
        graph: HipGraph,
        error_node: *mut HipGraphNode,
        log: *mut c_char,
        log_size: usize,
    ) -> HipError;
    pub fn hipGraphDestroy(graph: HipGraph) -> HipError;
    pub fn hipGraphExecDestroy(exec: HipGraphExec) -> HipError;
    pub fn hipGraphLaunch(exec: HipGraphExec, stream: HipStream) -> HipError;

    pub fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> HipError;
    pub fn hipMallocManaged(ptr: *mut *mut c_void, size: usize, flags: u32) -> HipError;
    pub fn hipMemAdvise(ptr: *const c_void, count: usize, advice: i32, device: i32) -> HipError;
    pub fn hipMemPrefetchAsync(
        ptr: *const c_void,
        count: usize,
        device: i32,
        stream: HipStream,
    ) -> HipError;
    pub fn hipFree(ptr: *mut c_void) -> HipError;
    pub fn hipMallocAsync(ptr: *mut *mut c_void, size: usize, stream: HipStream) -> HipError;
    pub fn hipFreeAsync(ptr: *mut c_void, stream: HipStream) -> HipError;
    pub fn hipDeviceGetDefaultMemPool(pool: *mut HipMemPool, device: i32) -> HipError;
    pub fn hipMemPoolSetAttribute(pool: HipMemPool, attr: i32, value: *mut c_void) -> HipError;
    pub fn hipMemPoolGetAttribute(pool: HipMemPool, attr: i32, value: *mut c_void) -> HipError;
    pub fn hipMemsetAsync(dst: *mut c_void, value: i32, size: usize, stream: HipStream)
    -> HipError;
    pub fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> HipError;
    pub fn hipHostFree(ptr: *mut c_void) -> HipError;
    pub fn hipHostRegister(ptr: *mut c_void, size: usize, flags: u32) -> HipError;
    pub fn hipHostUnregister(ptr: *mut c_void) -> HipError;
    pub fn hipHostGetDevicePointer(
        device: *mut *mut c_void,
        host: *mut c_void,
        flags: u32,
    ) -> HipError;
    pub fn hipMemcpy2DAsync(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
        kind: i32,
        stream: HipStream,
    ) -> HipError;
    pub fn hipMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        kind: i32,
        stream: HipStream,
    ) -> HipError;
    pub fn hipMemcpyWithStream(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        kind: i32,
        stream: HipStream,
    ) -> HipError;
}

// Virtual memory management, for demand-mapped state (`vmm`).
// SAFETY: signatures match hip_runtime_api.h of the qualified ROCm release.
unsafe extern "C" {
    pub fn hipDeviceGetAttribute(value: *mut i32, attribute: i32, device: i32) -> HipError;
    pub fn hipMemGetAllocationGranularity(
        granularity: *mut usize,
        prop: *const HipMemAllocationProp,
        option: i32,
    ) -> HipError;
    pub fn hipMemAddressReserve(
        ptr: *mut *mut c_void,
        size: usize,
        alignment: usize,
        addr: *mut c_void,
        flags: u64,
    ) -> HipError;
    pub fn hipMemAddressFree(ptr: *mut c_void, size: usize) -> HipError;
    pub fn hipMemCreate(
        handle: *mut HipMemHandle,
        size: usize,
        prop: *const HipMemAllocationProp,
        flags: u64,
    ) -> HipError;
    pub fn hipMemRelease(handle: HipMemHandle) -> HipError;
    pub fn hipMemMap(
        ptr: *mut c_void,
        size: usize,
        offset: usize,
        handle: HipMemHandle,
        flags: u64,
    ) -> HipError;
    pub fn hipMemUnmap(ptr: *mut c_void, size: usize) -> HipError;
    pub fn hipMemGetAccess(
        flags: *mut u64,
        location: *const HipMemLocation,
        ptr: *mut c_void,
    ) -> HipError;
    pub fn hipMemSetAccess(
        ptr: *mut c_void,
        size: usize,
        desc: *const HipMemAccessDesc,
        count: usize,
    ) -> HipError;
    /// With `hipMemHandleTypePosixFileDescriptor`, writes a new file
    /// descriptor (`int`) the caller owns to `shareable`.
    pub fn hipMemExportToShareableHandle(
        shareable: *mut c_void,
        handle: HipMemHandle,
        handle_type: i32,
        flags: u64,
    ) -> HipError;
}
