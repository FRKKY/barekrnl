//! Muse Glimmer 1.5 INT4 kernels (`crates/glimmer/hip`). The launchers are
//! generated from `launch.toml`; the generated FFI calls are the crate's only
//! `unsafe`.

#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod generated {
    include!(concat!(env!("OUT_DIR"), "/launch.rs"));
}

pub use generated::*;
