//! Loading kernel code objects before their first launch.
//!
//! Each kernel source (translation unit) carries its own code object, which
//! HIP registers at process start and loads onto the device at the first
//! `hipLaunchKernel`, `hipGetFuncBySymbol` or `hipFuncGetAttributes` of any
//! of its kernels (deferred loading). Left to the first launch, that load
//! lands in the first request. barekrnl-kernel-build gives every source of a
//! kernel crate an empty anchor kernel and an accessor returning its host
//! handle; the crate's generated `load_code_objects()` passes the accessors
//! to [`load_code_objects`], and a model loader runs it on a helper thread
//! while it parses the model file ([`CodeObjectLoad`]). Beside the weight
//! upload the same loads take far longer (Gemma 4: 2.4 s instead of 72 ms),
//! as they wait for the upload's mapping work.
//!
//! `hipGetFuncBySymbol` takes the path of a first launch without launching:
//! HIP holds its registry lock only while it parses the fat binary and
//! builds the module under that module's own lock, so launches of loaded
//! kernels and copies on other threads go on meanwhile, and a launch of the
//! same module waits for the load instead of repeating it.

use std::ffi::c_void;
use std::thread::{self, JoinHandle};

use crate::error::{HipError, check};
use crate::stream::require_build_runtime;
use crate::sys;

/// The accessor barekrnl-kernel-build generates for a kernel source: returns
/// the host handle of the source's anchor kernel.
pub type CodeObjectAnchor = extern "C" fn() -> *const c_void;

/// Loads the code object of every anchor's translation unit onto the current
/// device (the device every gufo stream uses), one at a time; an already
/// loaded one costs a lookup. Called by the generated `load_code_objects()`
/// of a kernel crate.
pub fn load_code_objects(anchors: &[CodeObjectAnchor]) -> Result<(), HipError> {
    require_build_runtime()?;
    for anchor in anchors {
        let mut function: sys::HipFunction = std::ptr::null_mut();
        // SAFETY: `function` is a valid out-pointer. HIP only looks the handle
        // up among the registered kernels; an unknown one is an error, never
        // dereferenced.
        let status = unsafe { sys::hipGetFuncBySymbol(&mut function, anchor()) };
        check(status, "hipGetFuncBySymbol")?;
    }
    Ok(())
}

/// Code objects loading on a helper thread, started at the beginning of a
/// model's load so that they finish while the model file is parsed.
///
/// Dropping it waits for the helper too: a load that fails after the start
/// (a missing or rejected model file) must not leave HIP initializing on the
/// helper while the process exits, which faults the GPU.
#[must_use = "wait for the loads before the model serves"]
pub struct CodeObjectLoad {
    loader: Option<JoinHandle<Result<(), HipError>>>,
}

impl CodeObjectLoad {
    /// Runs `load` (one or more kernel crates' `load_code_objects`) on a
    /// helper thread. When no thread can be started, the code objects load
    /// at their first launch, as without this.
    pub fn start<F>(load: F) -> Self
    where
        F: FnOnce() -> Result<(), HipError> + Send + 'static,
    {
        let loader = thread::Builder::new()
            .name("code-objects".into())
            .spawn(load)
            .ok();
        Self { loader }
    }

    /// Waits until the code objects are loaded.
    pub fn wait(mut self) -> Result<(), HipError> {
        match self.loader.take().map(JoinHandle::join) {
            None => Ok(()),
            Some(Ok(result)) => result,
            Some(Err(_)) => Err(HipError::refused("loading kernel code objects panicked")),
        }
    }
}

impl Drop for CodeObjectLoad {
    fn drop(&mut self) {
        if let Some(loader) = self.loader.take() {
            // The result no longer matters to a load that ended without
            // waiting; only the helper's end does.
            let _ = loader.join();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use super::*;

    #[test]
    fn dropping_a_load_waits_for_its_helper() {
        let done = Arc::new(AtomicBool::new(false));
        let load = CodeObjectLoad::start({
            let done = done.clone();
            move || {
                thread::sleep(Duration::from_millis(50));
                done.store(true, Ordering::SeqCst);
                Ok(())
            }
        });
        drop(load);
        assert!(done.load(Ordering::SeqCst));
    }
}

#[cfg(all(test, feature = "gpu"))]
#[allow(clippy::unwrap_used)]
mod gpu_tests {
    use super::*;

    extern "C" fn not_a_kernel() -> *const c_void {
        static BYTE: u8 = 0;
        std::ptr::from_ref(&BYTE).cast()
    }

    #[test]
    fn an_unknown_handle_is_an_error_and_no_anchor_is_nothing_to_load() {
        let error = load_code_objects(&[not_a_kernel]).unwrap_err();
        assert_eq!(error.operation, "hipGetFuncBySymbol");
        assert_eq!(error.kind, crate::ErrorKind::Runtime);
        load_code_objects(&[]).unwrap();
        CodeObjectLoad::start(|| load_code_objects(&[]))
            .wait()
            .unwrap();
        assert!(
            CodeObjectLoad::start(|| load_code_objects(&[not_a_kernel]))
                .wait()
                .is_err()
        );
    }
}
