//! Launch recording for graph capture and validation.
//!
//! While a stream records, every generated launch wrapper reports its
//! arguments here after its checks. During capture the recorder retains the
//! allocation behind every buffer argument and stores the launch sequence.
//! During validation the wrapper does not launch; its arguments are compared
//! with the captured sequence instead. Each launch is recorded with the
//! stream it went to: a fork shares the recording with its side stream
//! ([`crate::Stream::fork`]), whose fork and join are recorded as markers.

use std::collections::HashSet;
use std::sync::Arc;

use crate::error::{HipError, LaunchError};
use crate::launch::Launch;
use crate::memory::Allocation;
use crate::stream::StreamInner;

/// One launch argument as the recorder sees it.
pub struct Arg<'a> {
    name: &'static str,
    value: u64,
    extent: u64,
    allocation: Option<&'a Arc<Allocation>>,
}

impl<'a> Arg<'a> {
    /// A buffer argument: its allocation (retained by capture), device address
    /// and length. `None` for an absent optional buffer.
    pub fn buffer(
        name: &'static str,
        allocation: Option<&'a Arc<Allocation>>,
        address: usize,
        len: usize,
    ) -> Self {
        Self {
            name,
            value: address as u64,
            extent: len as u64,
            allocation,
        }
    }

    /// A scalar argument by its bit pattern.
    pub fn scalar(name: &'static str, bits: u64) -> Self {
        Self {
            name,
            value: bits,
            extent: 0,
            allocation: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LaunchRecord {
    launcher: &'static str,
    stream: u64,
    arguments: Vec<(&'static str, u64, u64)>,
    result: Launch,
}

pub(crate) enum Recorder {
    Capture {
        /// The stream the capture began on, which every replay runs on.
        origin: u64,
        launches: Vec<LaunchRecord>,
        retained: Vec<Arc<Allocation>>,
        seen: HashSet<u64>,
        /// Streams a fork joined to the capture: they capture until the
        /// capture ends.
        joined: Vec<Arc<StreamInner>>,
    },
    Validate {
        expected: Arc<[LaunchRecord]>,
        cursor: usize,
        /// The first mismatch: every later record and the end of the
        /// validation report it.
        failed: Option<LaunchError>,
    },
}

/// What a finished capture keeps.
pub(crate) struct Captured {
    pub(crate) launches: Arc<[LaunchRecord]>,
    pub(crate) retained: Vec<Arc<Allocation>>,
    pub(crate) joined: Vec<Arc<StreamInner>>,
}

impl Recorder {
    pub(crate) fn capture(origin: u64) -> Self {
        Self::Capture {
            origin,
            launches: Vec::new(),
            retained: Vec::new(),
            seen: HashSet::new(),
            joined: Vec::new(),
        }
    }

    pub(crate) fn validate(expected: Arc<[LaunchRecord]>) -> Self {
        Self::Validate {
            expected,
            cursor: 0,
            failed: None,
        }
    }

    /// Whether this records a replay's validation, not a capture.
    pub(crate) fn validates(&self) -> bool {
        matches!(self, Self::Validate { .. })
    }

    /// `Ok(None)`: launch on `stream` as usual. `Ok(Some(result))`:
    /// validation, do not launch and return the result the capture saw.
    pub(crate) fn record(
        &mut self,
        launcher: &'static str,
        stream: u64,
        args: &[Arg<'_>],
    ) -> Result<Option<Launch>, LaunchError> {
        match self {
            Self::Capture {
                origin,
                launches,
                retained,
                seen,
                ..
            } => {
                // Replays run every launch in the order of the capture's
                // stream, while memory of a fork's side stream is freed in
                // the side's order: a launch on the side may take only
                // memory of the capture's stream (handed over or lent) and
                // immutable memory.
                if stream != *origin
                    && args
                        .iter()
                        .filter_map(|arg| arg.allocation)
                        .any(|allocation| {
                            allocation.home_stream().is_some_and(|home| home != *origin)
                        })
                {
                    return Err(HipError::capture_violation(
                        "memory of a forked stream in a graph capture",
                    )
                    .into());
                }
                for allocation in args.iter().filter_map(|arg| arg.allocation) {
                    if seen.insert(allocation.id()) {
                        retained.push(Arc::clone(allocation));
                    }
                }
                launches.push(LaunchRecord {
                    launcher,
                    stream,
                    arguments: args.iter().map(|a| (a.name, a.value, a.extent)).collect(),
                    result: Launch::Launched,
                });
                Ok(None)
            }
            Self::Validate {
                expected,
                cursor,
                failed,
            } => {
                if let Some(error) = failed {
                    return Err(error.clone());
                }
                let launch = *cursor;
                let mismatch = |argument| LaunchError::GraphMismatch {
                    launch,
                    launcher,
                    argument,
                };
                let verdict = match expected.get(launch) {
                    None => Err(mismatch("<extra launch>")),
                    Some(record)
                        if record.launcher != launcher || record.arguments.len() != args.len() =>
                    {
                        Err(mismatch("<different launcher>"))
                    }
                    Some(record) if record.stream != stream => Err(mismatch("<different stream>")),
                    Some(record) => record
                        .arguments
                        .iter()
                        .zip(args)
                        .find(|&(&(name, value, extent), arg)| {
                            name != arg.name || value != arg.value || extent != arg.extent
                        })
                        .map_or(Ok(record.result), |(_, arg)| Err(mismatch(arg.name))),
                };
                match verdict {
                    Ok(result) => {
                        *cursor += 1;
                        Ok(Some(result))
                    }
                    Err(error) => {
                        *failed = Some(error.clone());
                        Err(error)
                    }
                }
            }
        }
    }

    /// The launcher's actual result for the launch recorded last.
    pub(crate) fn set_result(&mut self, result: Launch) {
        if let Self::Capture { launches, .. } = self
            && let Some(last) = launches.last_mut()
        {
            last.result = result;
        }
    }

    /// Notes that a fork joined `side` to this capture.
    pub(crate) fn join_capture(&mut self, side: &Arc<StreamInner>) {
        if let Self::Capture { joined, .. } = self
            && !joined.iter().any(|s| Arc::ptr_eq(s, side))
        {
            joined.push(Arc::clone(side));
        }
    }

    /// The streams a fork joined to this capture.
    pub(crate) fn joined(&self) -> &[Arc<StreamInner>] {
        match self {
            Self::Capture { joined, .. } => joined,
            Self::Validate { .. } => &[],
        }
    }

    pub(crate) fn into_captured(self) -> Option<Captured> {
        match self {
            Self::Capture {
                launches,
                retained,
                joined,
                ..
            } => Some(Captured {
                launches: launches.into(),
                retained,
                joined,
            }),
            Self::Validate { .. } => None,
        }
    }

    /// Validation must have replayed exactly the captured launches.
    pub(crate) fn finish_validation(&self) -> Result<(), LaunchError> {
        if let Self::Validate {
            expected,
            cursor,
            failed,
        } = self
        {
            if let Some(error) = failed {
                return Err(error.clone());
            }
            if let Some(missing) = expected.get(*cursor) {
                return Err(LaunchError::GraphMismatch {
                    launch: *cursor,
                    launcher: missing.launcher,
                    argument: "<missing launch>",
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capture(args: &[Arg<'_>]) -> Arc<[LaunchRecord]> {
        let mut recorder = Recorder::capture(1);
        assert_eq!(recorder.record("LaunchOp", 1, args).unwrap(), None);
        recorder.set_result(Launch::Unsupported);
        recorder.into_captured().unwrap().launches
    }

    #[test]
    fn validation_replays_results_and_names_the_first_changed_argument() {
        let captured = capture(&[Arg::scalar("pos", 7), Arg::scalar("dim", 128)]);
        let mut same = Recorder::validate(Arc::clone(&captured));
        let replayed = same.record(
            "LaunchOp",
            1,
            &[Arg::scalar("pos", 7), Arg::scalar("dim", 128)],
        );
        assert_eq!(replayed.unwrap(), Some(Launch::Unsupported));
        assert!(same.finish_validation().is_ok());

        let mut frozen = Recorder::validate(Arc::clone(&captured));
        let error = frozen
            .record(
                "LaunchOp",
                1,
                &[Arg::scalar("pos", 8), Arg::scalar("dim", 128)],
            )
            .unwrap_err();
        assert_eq!(
            error,
            LaunchError::GraphMismatch {
                launch: 0,
                launcher: "LaunchOp",
                argument: "pos"
            }
        );

        // The same launch on another stream (a fork's side) differs too.
        let mut moved = Recorder::validate(Arc::clone(&captured));
        let error = moved
            .record(
                "LaunchOp",
                2,
                &[Arg::scalar("pos", 7), Arg::scalar("dim", 128)],
            )
            .unwrap_err();
        assert_eq!(
            error,
            LaunchError::GraphMismatch {
                launch: 0,
                launcher: "LaunchOp",
                argument: "<different stream>"
            }
        );
    }

    #[test]
    fn validation_rejects_extra_and_missing_launches() {
        let captured = capture(&[Arg::scalar("n", 1)]);
        let mut extra = Recorder::validate(Arc::clone(&captured));
        extra.record("LaunchOp", 1, &[Arg::scalar("n", 1)]).unwrap();
        let error = extra
            .record("LaunchOp", 1, &[Arg::scalar("n", 1)])
            .unwrap_err();
        assert!(matches!(
            error,
            LaunchError::GraphMismatch {
                argument: "<extra launch>",
                ..
            }
        ));

        let missing = Recorder::validate(Arc::clone(&captured));
        assert!(matches!(
            missing.finish_validation(),
            Err(LaunchError::GraphMismatch {
                argument: "<missing launch>",
                ..
            })
        ));

        // A mismatch nobody returned (a fork's marker) stays reported.
        let mut marked = Recorder::validate(captured);
        let first = marked
            .record("<join>", 1, &[Arg::scalar("side", 2)])
            .unwrap_err();
        assert_eq!(
            marked.record("LaunchOp", 1, &[Arg::scalar("n", 1)]),
            Err(first.clone())
        );
        assert_eq!(marked.finish_validation(), Err(first));
    }
}
