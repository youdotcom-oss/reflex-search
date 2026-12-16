//! In-process CPU System 1 encoder for `youdotcom/reflex-search` (`google/embeddinggemma-2` text backbone + LoRA + RLCD heads).
#![allow(
    dead_code,
    clippy::chunks_exact_to_as_chunks,
    clippy::needless_range_loop,
    clippy::type_complexity
)]

pub mod model;
pub mod s1;
pub mod sched;
pub mod simd;
#[cfg(target_arch = "aarch64")]
pub mod sme;
pub mod tensors;
pub mod tokenizer;

pub use model::StateEncoding;
pub use model::d0_forward::BlockLayout;
pub use model::{S1StageStats, reset_s1_stage_stats, take_s1_stage_stats};
pub use s1::S1Engine;
