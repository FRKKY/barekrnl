//! Muse Glimmer 1.5 30B from Meta's INT4 safetensors.

pub mod config;
pub mod draft;
pub mod engine;
pub mod tensors;

pub type Result<T> = std::result::Result<T, String>;
