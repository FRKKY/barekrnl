//! Why an engine call failed.

use barekrnl_hip::{HipError, Launch, LaunchError};

/// A cancelled prefill (`PrefillCancelled`) leaves the session's state partly
/// written: the caller resets or restores it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Cancelled,
    /// An argument the engine refuses (`std::invalid_argument`,
    /// `std::logic_error`).
    Invalid(String),
    Failed(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("generation cancelled"),
            Self::Invalid(why) | Self::Failed(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for Error {}

impl From<LaunchError> for Error {
    fn from(e: LaunchError) -> Self {
        Self::Failed(format!("nemochonk: {e}"))
    }
}

impl From<HipError> for Error {
    fn from(e: HipError) -> Self {
        Self::Failed(format!("nemochonk: {e}"))
    }
}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn fail<T>(why: &str) -> Result<T> {
    Err(Error::Failed(format!("nemochonk: {why}")))
}

pub(crate) fn invalid<T>(why: &str) -> Result<T> {
    Err(Error::Invalid(format!("nemochonk: {why}")))
}

/// Requires a launcher to have queued its work.
pub(crate) fn launched(result: std::result::Result<Launch, LaunchError>) -> Result<()> {
    match result? {
        Launch::Launched => Ok(()),
        Launch::Unsupported => fail("a kernel does not support its shape"),
    }
}
