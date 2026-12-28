//! Safe HIP runtime layer, which holds the hand-written `unsafe` host code of
//! the HIP calls (gufo-ffmpeg holds that of the FFmpeg calls; see
//! `tools/ci/check-unsafe.py`).
//!
//! Invariants enforced for every caller:
//! * device allocations belong to a [`Stream`] and are freed in its order
//!   (`hipFreeAsync`), so dropping a buffer never races a kernel on that
//!   stream and never stalls the device;
//! * a launch or copy can only name buffers of its own stream
//!   ([`LaunchError::ForeignStream`]); only the blocking
//!   [`Stream::copy_across`] reads another stream's buffer, and returns after
//!   the copy has finished;
//! * one kernel cannot receive the same buffer as input and output: views are
//!   borrowed from their buffer, so `&` and `&mut` cannot coexist;
//! * pinned host memory cannot be touched while an asynchronous copy is in
//!   flight ([`PinnedBuffer`]);
//! * after a sticky device fault the stream refuses further work.
//!
//! Not enforced: indexing inside kernels, and ordering between streams. Those
//! stay kernel contracts, covered by numerical tests.
//!
//! One kernel cannot see the same buffer as input and output:
//!
//! ```compile_fail,E0502
//! use barekrnl_hip::{DeviceSlice, DeviceSliceMut, Stream};
//! fn kernel(_input: DeviceSlice<'_, f32>, _output: DeviceSliceMut<'_, f32>) {}
//! let stream = Stream::new().unwrap();
//! let mut buffer = stream.alloc::<f32>(16).unwrap();
//! kernel(buffer.as_slice(), buffer.as_mut_slice());
//! ```
//!
//! A view cannot outlive a reallocation of what it points to:
//!
//! ```compile_fail,E0506
//! use barekrnl_hip::Stream;
//! let stream = Stream::new().unwrap();
//! let mut buffer = stream.alloc::<f32>(16).unwrap();
//! let view = buffer.as_slice();
//! buffer = stream.alloc::<f32>(32).unwrap();
//! let _ = view.len();
//! ```
//!
//! Pinned memory cannot be read while a copy into it is being set up:
//!
//! ```compile_fail,E0502
//! use barekrnl_hip::{PinnedBuffer, Stream};
//! let stream = Stream::new().unwrap();
//! let device = stream.alloc::<f32>(16).unwrap();
//! let mut pinned = PinnedBuffer::<f32>::zeroed(16).unwrap();
//! let early = pinned.host().unwrap();
//! stream.download_async(device.as_slice(), &mut pinned).unwrap();
//! let _ = early[0];
//! ```

//! Immutable tensors can be read on any stream but never written:
//!
//! ```compile_fail,E0308
//! use barekrnl_hip::{DeviceSliceMut, Stream};
//! fn kernel(_output: DeviceSliceMut<'_, f32>) {}
//! let stream = Stream::new().unwrap();
//! let weights = stream.alloc::<f32>(16).unwrap().freeze(&stream).unwrap();
//! kernel(weights.view());
//! ```

pub mod blas;
mod code_objects;
mod deferred;
mod device;
mod error;
#[cfg(test)]
mod fault;
mod graph;
mod host;
pub mod launch;
pub mod lendable;
mod mapped;
mod build_info {
    include!(concat!(env!("OUT_DIR"), "/build_info.rs"));
}
mod memory;
mod probe;
mod queues;
mod record;
pub mod scratch_arena;
mod slots;
mod stream;
pub mod sys;
mod table;
pub mod vmm;
mod weights;

pub use barekrnl_formats::GgmlType;
pub use build_info::{BUILD_HIP_VERSION, BUILD_ROCM_ROOT, BUILD_ROCM_VERSION};
pub use code_objects::{CodeObjectAnchor, CodeObjectLoad, load_code_objects};
pub use deferred::collect as collect_deferred_frees;
pub use device::{
    DeviceProperties, MemoryType, PointerAttributes, device_count, device_pci_bus_id,
    device_properties, error_name, error_string,
};
pub use error::{ErrorKind, HipError, LaunchError};
pub use graph::{Graph, GraphCache, GraphRun, MismatchPolicy};
pub use host::{HostMemory, Residency};
pub use launch::Launch;
pub use mapped::{MappedFile, advise_random_access, huge_page_buffer};
pub use memory::{
    Allocation, AllocationEvents, Bf16, Derivation, DeviceBuffer, DeviceCopy, DeviceIndexPair,
    DeviceIndices, DeviceSlice, DeviceSliceMut, DeviceTensor, F16, IndexSlice, IndexSliceMut,
    IndexSpec, IndexTensor, PinnedBuffer, QuantSlice, QuantTensor, SharedBytes,
    thread_allocation_events,
};
pub use probe::{DeviceProbe, DeviceProbeStatus, exit_immediately};
pub use queues::cap_hardware_queues;
pub use slots::{
    SLOT_ENTRY_BYTES, Slot, SlotBatch, SlotCaches, SlotEntries, SlotExtents, SlotNeeds,
    SlotSessions, SlotStep, SlotTable, SlotViews,
};
pub use stream::{
    DISPATCH_RESERVE, Event, Fork, PinnedDownload, Stream, StreamFence, cap_reported_device_free,
    device_memory, device_memory_raw, heap_fits_above_reserve, runtime_version,
};
pub use table::RowTable;
pub use weights::{FileRange, FileUpload, LoadedWeights, Pending, Placement, WeightLoader};
