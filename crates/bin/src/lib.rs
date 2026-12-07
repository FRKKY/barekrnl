#![allow(clippy::collapsible_if, clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]

pub mod c_abi;
pub mod calibrate;
pub mod edge0_runner;
pub mod engine;
pub mod graph_runner;
pub mod qwen4_prefill;
pub mod qwen4_runner;
pub mod qwen4_spec;
#[cfg(feature = "serve")]
pub mod qwen4_cohort;
#[cfg(feature = "serve")]
pub mod scheduler;
#[cfg(feature = "serve")]
pub mod server;

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
