//! `reflex-search` — Sans-I/O Rust SDK and C-ABI shared library (`libreflex_search`) for You.com Reflex Search,
//! Extract, and Stateless System-1 Adapter Calibration (`v0.4.6`).

pub mod adapter;
pub mod bm25;
pub mod ffi;
pub mod judge;
pub mod page_cache;
pub mod pipeline;
pub mod s1_engine;
pub mod schemas;
pub mod search;
pub mod skills;
pub mod ssrf;
pub mod tool_specs;
pub mod usage;
pub mod weights;
