//! NemoChonk Nano 95B-A7B, also called Mistral 5 (`gguf:nemochonk`): a hybrid
//! of Gated DeltaProduct and sparse multi-query attention blocks with a
//! latent mixture of MXFP4 experts and an MTP sidecar. Ported from Gufo
//! v0.44.0's `src/models/nemochonk_nano`; comments that cite a C++ file mean
//! that tree.

#![forbid(unsafe_code)]

pub mod config;
mod device_weights;
pub mod engine;
mod error;
pub mod gguf_files;
mod state_layout;
pub mod text;
pub mod weights;

pub use error::{Error, Result};
