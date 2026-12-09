//! Standalone `stdio` MCP server binary for `reflex-search` and `reflex-extract` (`v0.4.6`).
//!
//! All diagnostic output is written exclusively to `stderr` so `stdout` remains
//! a clean JSON-RPC 2.0 stream for MCP clients.

use anyhow::{Context, Result, ensure};
use reflex_mcp_stdio::s1_engine::S1Engine;
use reflex_mcp_stdio::server::{ReflexConfig, ReflexMcpServer};
use reflex_mcp_stdio::weights::{
    finalize_downloaded_artifact_part, plan_artifact_downloads, verify_artifact_dir,
};
use rmcp::{ServiceExt, transport::stdio};
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

async fn ensure_weights(explicit_dir: Option<PathBuf>) -> Result<PathBuf> {
    let (target_dir, missing) = plan_artifact_downloads(explicit_dir)?;
    if missing.is_empty() {
        return Ok(target_dir);
    }
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()?;
    for dl in &missing {
        eprintln!(
            "[reflex-mcp] downloading {} from Hugging Face ({})...",
            dl.name, dl.revision
        );
        let mut resp = client
            .get(&dl.url)
            .send()
            .await
            .with_context(|| format!("GET {}", dl.url))?;
        ensure!(
            resp.status().is_success(),
            "failed to download {}: HTTP {}",
            dl.url,
            resp.status()
        );
        let mut out_file = File::create(&dl.part_path)
            .with_context(|| format!("create {}", dl.part_path.display()))?;
        while let Some(chunk) = resp.chunk().await? {
            out_file.write_all(&chunk)?;
        }
        out_file.flush()?;
        drop(out_file);
        finalize_downloaded_artifact_part(dl)?;
    }
    verify_artifact_dir(&target_dir)?;
    Ok(target_dir)
}

#[tokio::main]
async fn main() -> Result<()> {
    let config = ReflexConfig::from_env();
    let disable_s1 = std::env::var("REFLEX_DISABLE_S1")
        .map(|v| v == "1" || v.eq_ignore_case_like_bool())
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
        match ensure_weights(explicit_dir).await {
            Ok(dir) => match S1Engine::load(&dir) {
                Ok(eng) => {
                    eprintln!(
                        "[reflex-mcp] loaded reflex-search v0.4.6 CPU engine from {}",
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
                    "[reflex-mcp] warning: failed to resolve v0.4.6 weights ({err:#}); using RRF fallback."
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

trait BoolEnvExt {
    fn eq_ignore_case_like_bool(&self) -> bool;
}

impl BoolEnvExt for str {
    fn eq_ignore_case_like_bool(&self) -> bool {
        self.eq_ignore_ascii_case("true")
    }
}
