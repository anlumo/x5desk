//! Live output: FLV and an RTMP publisher, the frame protocol for our OBS plugin, DMA-BUF export of render
//! targets and the PipeWire camera node.
// wgpu's types nest deeper than 128 when checked for Send / Sync (rust-lang/rust#159228)
#![recursion_limit = "256"]

mod amf;
#[cfg(target_os = "linux")]
pub mod dmabuf;
pub mod flv;
#[cfg(target_os = "linux")]
pub mod obs;
#[cfg(target_os = "linux")]
pub mod pw;
pub mod rtmp;
#[cfg(not(target_os = "linux"))]
mod stub;
#[cfg(not(target_os = "linux"))]
pub use stub::{dmabuf, obs, pw, unsupported};
#[cfg(all(test, target_os = "linux"))]
mod tests;
