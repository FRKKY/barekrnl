//! Whether this process's HIP context still runs work. A GPU reset (for
//! example `amdgpu` recovering from a MES hang) invalidates the context for
//! good: every later work unit fails, and only a new process recovers.

use std::ffi::c_void;
use std::sync::Mutex;

use crate::error::{HipError, check};
use crate::stream::{any_poisoned, require_build_runtime};
use crate::sys;

/// One word of the probe buffer: the probe copies the first into the second.
const WORD_BYTES: usize = size_of::<u32>();

/// One [`DeviceProbe::poll`] result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceProbeStatus {
    Usable,
    /// The probe may be queued behind long kernels on the shared hardware
    /// queues; poll again.
    Pending,
    /// A hard HIP error, or a live stream that an earlier sticky fault left
    /// refusing all work: only a new process recovers.
    Lost,
}

/// An eight-byte device buffer and a private stream, allocated with the
/// model so probing a lost context needs no allocation. Context loss is
/// sticky: after a reset even this four-byte device-to-device copy fails with
/// a hard error.
pub struct DeviceProbe {
    probe: Mutex<Probe>,
}

struct Probe {
    stream: sys::HipStream,
    buffer: *mut c_void,
    /// A copy was submitted and has not completed yet.
    pending: bool,
}

// SAFETY: the stream and buffer are process-global HIP handles, used only
// under the mutex.
unsafe impl Send for Probe {}

impl DeviceProbe {
    pub fn new() -> Result<Self, HipError> {
        require_build_runtime()?;
        let mut stream = std::ptr::null_mut();
        // SAFETY: `stream` is a valid out-pointer.
        let status =
            unsafe { sys::hipStreamCreateWithFlags(&mut stream, sys::HIP_STREAM_NON_BLOCKING) };
        check(status, "hipStreamCreateWithFlags")?;
        // A plain allocation, as Gufo's probe: `hipMallocAsync` would map a
        // chunk of the stream-ordered pool for these eight bytes.
        let mut buffer = std::ptr::null_mut();
        // SAFETY: valid out-pointer.
        let status = unsafe { sys::hipMalloc(&mut buffer, 2 * WORD_BYTES) };
        if let Err(error) = check(status, "hipMalloc") {
            // SAFETY: the stream was created above and holds no work.
            unsafe { sys::hipStreamDestroy(stream) };
            return Err(error);
        }
        Ok(Self {
            probe: Mutex::new(Probe {
                stream,
                buffer,
                pending: false,
            }),
        })
    }

    /// Submits a copy unless one is outstanding, then reports its state
    /// without waiting. While a stream is poisoned the context counts as
    /// lost without a copy: its owner would fail every later request on a
    /// device that still answers. Gufo's streams keep no such state, so its
    /// server carries on after a fault whose probe succeeds.
    pub fn poll(&self) -> DeviceProbeStatus {
        if any_poisoned() {
            return DeviceProbeStatus::Lost;
        }
        let mut probe = self.probe.lock().unwrap_or_else(|e| e.into_inner());
        if !probe.pending {
            // A device-to-device copy, not a memset: on Windows, HIP stages
            // every memset pattern through a CPU map of a transfer buffer and
            // writes through the result unchecked, so a failed map (after a
            // GPU reset or resume) crashes the process instead of returning
            // an error (Gufo #2130, #2131).
            //
            // SAFETY: plain runtime calls on live handles; the buffer holds
            // two words, the copy's source and destination, which only this
            // stream uses. A failed work unit leaves its error on the thread,
            // cleared first so it is not read as the probe's.
            let submitted = unsafe {
                sys::hipGetLastError();
                sys::hipMemcpyAsync(
                    probe.buffer.cast::<u8>().add(WORD_BYTES).cast(),
                    probe.buffer,
                    WORD_BYTES,
                    sys::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    probe.stream,
                ) == sys::HIP_SUCCESS
                    && sys::hipGetLastError() == sys::HIP_SUCCESS
            };
            if !submitted {
                return DeviceProbeStatus::Lost;
            }
            probe.pending = true;
        }
        // SAFETY: live stream.
        match unsafe { sys::hipStreamQuery(probe.stream) } {
            sys::HIP_ERROR_NOT_READY => DeviceProbeStatus::Pending,
            status => {
                probe.pending = false;
                if status == sys::HIP_SUCCESS {
                    DeviceProbeStatus::Usable
                } else {
                    DeviceProbeStatus::Lost
                }
            }
        }
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        // SAFETY: both handles were created in `new` and are not used
        // afterwards; Gufo's probe frees them the same way. Teardown errors
        // are moot.
        unsafe {
            sys::hipFree(self.buffer);
            sys::hipStreamDestroy(self.stream);
        }
    }
}

/// Ends the process with `status` at once, without exit handlers or static
/// destructors: HIP teardown can block on a lost device, and the kernel
/// reclaims the process's resources.
pub fn exit_immediately(status: i32) -> ! {
    // SAFETY: `_exit` takes no pointers and does not return.
    unsafe { libc::_exit(status) }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use crate::{Stream, fault};

    fn settled(probe: &DeviceProbe) -> DeviceProbeStatus {
        loop {
            match probe.poll() {
                DeviceProbeStatus::Pending => std::thread::yield_now(),
                status => break status,
            }
        }
    }

    #[test]
    fn probe_reports_a_usable_device() {
        let _faults = fault::sticky();
        let probe = DeviceProbe::new().expect("probe");
        assert_eq!(settled(&probe), DeviceProbeStatus::Usable);
        // A completed probe submits a fresh copy on the next poll.
        assert_ne!(probe.poll(), DeviceProbeStatus::Lost);
    }

    #[test]
    fn a_poisoned_stream_counts_as_a_lost_context_while_it_lives() {
        let _faults = fault::sticky();
        let probe = DeviceProbe::new().expect("probe");
        let (other, faulted) = (
            Stream::new().expect("stream"),
            Stream::new().expect("stream"),
        );
        // An error of the call alone leaves the stream usable.
        fault::inject("hipStreamSynchronize", 1);
        assert!(faulted.synchronize().is_err());
        assert_eq!(settled(&probe), DeviceProbeStatus::Usable);
        fault::inject("hipStreamSynchronize", 719);
        assert!(faulted.synchronize().is_err());
        assert_eq!(probe.poll(), DeviceProbeStatus::Lost);
        other.synchronize().expect("other streams still run");
        // Its owner rebuilt, the device is usable again.
        drop(faulted);
        assert_eq!(settled(&probe), DeviceProbeStatus::Usable);
    }
}
