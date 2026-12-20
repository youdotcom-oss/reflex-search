//! Standalone stdio transport. Keep stdout exclusively for JSON-RPC.

use anyhow::Result;
use reflex_mcp_stdio::server::ReflexMcpServer;
use reflex_search::runtime::{ReflexRuntime, RuntimeConfig};
use rmcp::{ServiceExt, transport::stdio};

#[tokio::main]
async fn main() -> Result<()> {
    let settings = RuntimeConfig {
        timeout_ms: 110_000,
        ..RuntimeConfig::from_env_with_client_info(concat!(
            "reflex-mcp-stdio/",
            env!("CARGO_PKG_VERSION")
        ))
    };
    let runtime = if settings.disable_s1 {
        eprintln!("[reflex-mcp] REFLEX_DISABLE_S1 set; neural inference disabled.");
        ReflexRuntime::new(settings)?
    } else if settings.model_dir.as_ref().is_some_and(|dir| {
        dir.join("model.safetensors").exists() && dir.join("heads.safetensors").exists()
    }) {
        ReflexRuntime::start_resident(settings).await?
    } else {
        ReflexRuntime::from_config_or_download(settings).await?
    };
    let server = ReflexMcpServer { runtime };
    server.serve(stdio()).await?.waiting().await?;
    Ok(())
}
