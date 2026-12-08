#![allow(clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]

pub mod causal_loader;
pub mod gpu_runner;
pub mod hip_ffi;
pub mod hip_graph;
pub mod isa;
pub mod power;
pub mod quant_backend;
pub mod qwen4_addons;
pub mod qwen4_dflash;
pub mod qwen4_model;
pub mod qwen4_vision;
pub mod roofline;
pub mod xdna;

pub use gpu_runner::{
    Exl3GemvItem, Exl3LinJob, Exl3RepackJob, HipDevBuf, HipRuntime, MoeBatchJobMeta, SgExpertBases,
    SgLinJob,
};
pub use isa::{AmdIsaFamily, IsaCapabilities};
pub use power::GpuPptSteerer;
pub use quant_backend::{
    DenseLinearWeight, Exl3Backend, Exl3LinearWeight, GgufBackend, GroupedMoEWeight, QuantBackend,
    QuantWeight, SafeTensorsBackend, TileDenseWeight, TileGroupedMoEWeight, backend_for_kind,
};
pub use roofline::RooflineArbiter;
pub use xdna::{XdnaDevice, XdnaProbeReport, probe_xdna};
