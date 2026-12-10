//! Standalone `stdio` MCP server binary for `you-search`, `you-extract`, and `you-calibrate`
//! powered by `youdotcom-reflex-search` (`v0.5.0`).
//!
//! All diagnostic output is written exclusively to `stderr` so `stdout` remains
//! a clean JSON-RPC 2.0 stream for MCP clients.

use anyhow::Result;
use reflex_mcp_stdio::s1_engine::S1Engine;
use reflex_mcp_stdio::server::{ReflexConfig, ReflexMcpServer};
use reflex_search::runtime::ensure_weights_in_dir;
use rmcp::{ServiceExt, transport::stdio};
use std::path::PathBuf;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<()> {
    let config = ReflexConfig::from_env();
    let disable_s1 = std::env::var("REFLEX_DISABLE_S1")
        .map(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let s1_engine = if disable_s1 {
        eprintln!("[reflex-mcp] REFLEX_DISABLE_S1=1 set; running with deterministic RRF fallback.");
        None
    } else {
        let explicit_dir = std::env::var("S1_ARTIFACT_DIR")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let resolved_dir = if let Some(ref dir) = explicit_dir
            && dir.join("model.safetensors").exists()
            && dir.join("heads.safetensors").exists()
        {
            Ok(dir.clone())
        } else {
            ensure_weights_in_dir(explicit_dir.as_deref(), None).await
        };
        match resolved_dir {
            Ok(dir) => match S1Engine::load(&dir) {
                Ok(eng) => {
                    eprintln!(
                        "[reflex-mcp] loaded reflex-search v0.4.7 CPU engine from {}",
                        dir.display()
                    );
                    Some(Arc::new(eng))
                }
                Err(err) => {
                    eprintln!(
                        "[reflex-mcp] warning: failed to load S1Engine ({err:#}); using RRF fallback."
                    );
                    None
                }
            },
            Err(err) => {
                eprintln!(
                    "[reflex-mcp] warning: failed to resolve v0.4.7 weights ({err:#}); using RRF fallback."
                );
                None
            }
        }
    };

    let server = ReflexMcpServer::new(config, s1_engine);
    let service = server.serve(stdio()).await?;
    service.waiting().await?;
    Ok(())
}
