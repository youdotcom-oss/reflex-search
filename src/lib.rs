//! `reflex-search` — Drop-in Rust SDK and C-ABI shared library (`libreflex_search`) for You.com
//! `you-search`, `you-extract`, and stateless System-1 `you-calibrate` (`v0.5.0`).

pub mod adapter;
pub mod bm25;
pub mod consolidated;
pub mod evidence;
pub mod ffi;
pub mod harness;
pub mod judge;
pub mod page_cache;
mod passages;
pub mod pipeline;
#[cfg(feature = "runtime")]
pub mod runtime;
pub mod s1_engine;
pub mod schemas;
pub mod search;
pub mod skills;
pub mod ssrf;
pub mod tool_specs;
pub mod usage;
pub mod weights;
