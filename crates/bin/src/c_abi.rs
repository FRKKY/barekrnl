use crate::engine::{GenerationRequest, InferenceEngine};
use barekrnl_core::traits::KvDTypePolicy;
use barekrnl_decode::SamplingParams;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;
use std::sync::Arc;

#[repr(C)]
pub struct BarekrnlHandle {
    engine: Arc<InferenceEngine>,
}

#[unsafe(no_mangle)]
pub extern "C" fn barekrnl_init(
    model_path: *const c_char,
    use_hip: c_int,
    strict_kv: c_int,
) -> *mut BarekrnlHandle {
    if model_path.is_null() {
        return std::ptr::null_mut();
    }
    let path_str = unsafe { CStr::from_ptr(model_path) }.to_string_lossy();
    let policy = if strict_kv != 0 {
        KvDTypePolicy::StrictBF16
    } else {
        KvDTypePolicy::AutoQ8Above16K
    };
    match InferenceEngine::load(Path::new(path_str.as_ref()), None, use_hip != 0, policy, false) {
        Ok(engine) => Box::into_raw(Box::new(BarekrnlHandle { engine })),
        Err(_) => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn barekrnl_generate_text(
    handle: *mut BarekrnlHandle,
    prompt: *const c_char,
    max_tokens: usize,
    temperature: f32,
) -> *mut c_char {
    if handle.is_null() || prompt.is_null() {
        return std::ptr::null_mut();
    }
    let h = unsafe { &*handle };
    let prompt_str = unsafe { CStr::from_ptr(prompt) }.to_string_lossy();
    let m = h.engine.model.current();
    let prompt_tokens = m.tokenizer.encode(&prompt_str, false);
    let req = GenerationRequest {
        prompt_tokens,
        max_tokens,
        sampling: SamplingParams {
            temperature,
            ..SamplingParams::default()
        },
        stop_sequences: Vec::new(),
        enable_thinking: false,
        json_schema: None,
        logprobs: false,
        top_logprobs: 0,
        dump_layer_stats: false,
        spec_kind: None,
    };
    let mut out_bytes = Vec::new();
    match h.engine.generate(&req, |tok| {
        out_bytes.extend_from_slice(&tok.bytes);
        true
    }) {
        Ok(_) => CString::new(String::from_utf8_lossy(&out_bytes).into_owned())
            .map(|c| c.into_raw())
            .unwrap_or(std::ptr::null_mut()),
        Err(_) => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn barekrnl_free_str(s: *mut c_char) {
    if !s.is_null() {
        unsafe {
            drop(CString::from_raw(s));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn barekrnl_free(handle: *mut BarekrnlHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle as *mut c_void as *mut BarekrnlHandle));
        }
    }
}
