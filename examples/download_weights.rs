use reflex_search::runtime::ensure_weights_in_dir;
use std::path::PathBuf;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let dir = std::env::var_os("S1_ARTIFACT_DIR").map(PathBuf::from);
    let verified = ensure_weights_in_dir(dir.as_deref(), None).await?;
    println!("Verified Reflex Search checkpoint: {}", verified.display());
    Ok(())
}
