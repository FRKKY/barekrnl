//! Runs the extent probes generated from launch.toml:
//! cargo test -p barekrnl-glimmer-kernels --features gpu

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use barekrnl_glimmer_kernels as k;
use barekrnl_hip::Stream;

#[test]
fn every_launch_stays_within_its_declared_extents() {
    let stream = Stream::new().unwrap();
    let violations = k::probes::all(&stream).unwrap();
    assert!(violations.is_empty(), "{violations:#?}");
}
