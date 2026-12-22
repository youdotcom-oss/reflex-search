//! Sans-I/O checkpoint manifest, SHA-256 verification, and download planner
//! for `youdotcom/reflex-search` (Apache-2.0 weights on Hugging Face).

use anyhow::{Context, Result, bail, ensure};
#[cfg(target_arch = "aarch64")]
use artifact_sha2::{Digest, Sha256};
use serde::{Deserialize, Serialize};
#[cfg(not(target_arch = "aarch64"))]
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

pub(crate) const REFLEX_MODEL_ID: &str = "reflex-search-1.0.0";
const MODEL_CACHE_VERSION: &str = "v1.0.0";
pub const REFLEX_MODEL_REPO: &str = "youdotcom/reflex-search";
pub const REFLEX_MODEL_REV: &str = "7c4f3887fbc89b14acdd39c3499d70559c6ea142";

/// Canonical 10-file `youdotcom/reflex-search` manifest and SHA-256 digests.
pub const REFLEX_FILES: &[(&str, &str)] = &[
    (
        "model.safetensors",
        "8206ed235a4c5441afedacdeea628a372519895cf3521ce7b5702a83f909afb9",
    ),
    (
        "heads.safetensors",
        "f204df8a208b68c2344e8f4df5fa51d39e2d6af322f75b1a951fcad1a7935584",
    ),
    (
        "tokenizer.json",
        "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4",
    ),
    (
        "heads.json",
        "c38525a928fd82e31be7f214c9bf2d5549f9efac7aee7d8724f8c032de14f5c3",
    ),
    (
        "config.json",
        "4be118a72a0d66d1459bb157086dc16fe0317b87ccb2d2f93b1d5dee8c873f90",
    ),
    (
        "calibration.json",
        "2ac5cab83cefc4e733313eb701fd0c90678cd767c8dc720955b74dc6dfde09cc",
    ),
    (
        "cons.json",
        "bee1ba25b3da20c5ce559956afd6386c4c0882e29082a4ec20978fded6926ea2",
    ),
    (
        "cons_heads.safetensors",
        "d7d73215f9282964bc8a0c6886a000e934ae9ba2ffd1cf9f22dc2a6ca9ea5cb2",
    ),
    (
        "lora2.json",
        "3f1bca49653c008fa077ce8edc149baf63a2a617e7d2f44f154b76ac9020b5c2",
    ),
    (
        "lora2.safetensors",
        "0613b79f80961fc4160f6a26e75f90265b716b2169ef88161475bcb11982876c",
    ),
];

pub fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

// Only the matching inference export from examples/compact_int8.rs is accepted.
const COMPACT_INT8_SHA256: &str =
    "e2562e8fa75c69880bd39c6751d606950ba6714d2a10d09a46f4961f9780890f";

fn matches_digest(name: &str, actual: &str, expected: &str) -> bool {
    actual == expected || (name == "model.safetensors" && actual == COMPACT_INT8_SHA256)
}

/// Verifies all ten files, including the adapter catalog, by digest.
pub fn verify_artifact_dir(dir: &Path) -> Result<()> {
    for &(name, expected_sha) in REFLEX_FILES {
        let p = dir.join(name);
        ensure!(p.exists(), "missing artifact file {}", p.display());
        let actual = sha256_file_hex(&p)?;
        if !matches_digest(name, &actual, expected_sha) {
            bail!(
                "SHA256 mismatch on {}: actual={actual} expected={expected_sha}",
                p.display()
            );
        }
    }
    Ok(())
}

pub fn default_artifact_cache_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg)
            .join("youdotcom")
            .join("reflex-search")
            .join(MODEL_CACHE_VERSION);
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".cache")
            .join("youdotcom")
            .join("reflex-search")
            .join(MODEL_CACHE_VERSION);
    }
    std::env::temp_dir()
        .join("youdotcom")
        .join("reflex-search")
        .join(MODEL_CACHE_VERSION)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedArtifactDownload {
    pub name: &'static str,
    pub revision: &'static str,
    pub url: String,
    pub expected_sha256: &'static str,
    pub dest_path: PathBuf,
    pub part_path: PathBuf,
}

/// Sans-I/O planner returning the resolved artifact directory and any missing/mismatched files
/// that a transport caller (`reqwest`, `fetch`, `urllib`) should download from Hugging Face.
pub fn plan_artifact_downloads(
    explicit_dir: Option<PathBuf>,
) -> Result<(PathBuf, Vec<PlannedArtifactDownload>)> {
    let target_dir = explicit_dir.unwrap_or_else(default_artifact_cache_dir);
    std::fs::create_dir_all(&target_dir)
        .with_context(|| format!("create {}", target_dir.display()))?;

    let base_url = format!("https://huggingface.co/{REFLEX_MODEL_REPO}/resolve/{REFLEX_MODEL_REV}");
    let mut missing = Vec::new();
    for &(name, expected_sha) in REFLEX_FILES {
        let dest_path = target_dir.join(name);
        if dest_path.exists()
            && let Ok(actual) = sha256_file_hex(&dest_path)
            && matches_digest(name, &actual, expected_sha)
        {
            continue;
        }
        missing.push(PlannedArtifactDownload {
            name,
            revision: REFLEX_MODEL_REV,
            url: format!("{base_url}/{name}"),
            expected_sha256: expected_sha,
            dest_path,
            part_path: target_dir.join(format!("{name}.part")),
        });
    }
    Ok((target_dir, missing))
}

/// Verifies the SHA-256 of a downloaded `.part` file and atomically promotes it to `dest_path`.
pub fn finalize_downloaded_artifact_part(dl: &PlannedArtifactDownload) -> Result<()> {
    let actual = sha256_file_hex(&dl.part_path)?;
    if actual != dl.expected_sha256 {
        let _ = std::fs::remove_file(&dl.part_path);
        bail!(
            "SHA256 mismatch downloading {}: actual={actual} expected={}",
            dl.url,
            dl.expected_sha256
        );
    }
    std::fs::rename(&dl.part_path, &dl.dest_path)?;
    Ok(())
}
