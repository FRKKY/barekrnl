//! The HIP runtime's hardware compute queue pool, sized by
//! `GPU_MAX_HW_QUEUES` before the runtime starts.

use crate::error::HipError;

const QUEUE_CAP_ENVIRONMENT: &str = "GPU_MAX_HW_QUEUES";

/// Threads of this process (`/proc/self/status`), when readable.
fn thread_count() -> Option<usize> {
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("Threads:"))?
        .trim()
        .parse()
        .ok()
}

/// Whether the environment's `GPU_MAX_HW_QUEUES` is an operator's setting:
/// set and not empty. An empty value is no setting, and the planned cap
/// replaces it (Gufo #1893).
fn operator_set(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|value| !value.is_empty())
}

/// Exports `GPU_MAX_HW_QUEUES=cap` unless the environment already sets it
/// (an operator's value is never replaced; an empty one is no value); true
/// when it was exported. The runtime reads the variable once, grows its
/// queue pool to the cap and releases nothing for the life of the process,
/// so this must run before the first HIP call. Environment writes race with
/// readers on other threads, so it is refused unless this is the process's
/// only thread.
pub fn cap_hardware_queues(cap: u32) -> Result<bool, HipError> {
    if operator_set(std::env::var_os(QUEUE_CAP_ENVIRONMENT).as_deref()) {
        return Ok(false);
    }
    if thread_count() != Some(1) {
        return Err(HipError::refused(
            "GPU_MAX_HW_QUEUES can only be set while the process has one thread",
        ));
    }
    // SAFETY: this is the process's only thread (checked above), so no other
    // thread can read or write the environment concurrently.
    unsafe { std::env::set_var(QUEUE_CAP_ENVIRONMENT, cap.to_string()) };
    Ok(true)
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use super::operator_set;

    /// An empty `GPU_MAX_HW_QUEUES` is no operator setting: the planned cap
    /// is exported over it (`gpu_queues_test.cpp`
    /// `EmptyOperatorValueIsIgnored`, Gufo #1893).
    #[test]
    fn empty_operator_value_is_replaced() {
        assert!(!operator_set(None));
        assert!(!operator_set(Some(OsStr::new(""))));
        assert!(operator_set(Some(OsStr::new("4"))));
        assert!(operator_set(Some(OsStr::new("0"))));
    }
}
