//! Sans-I/O checkpoint manifest, SHA-256 verification, and download planner
//! for `youdotcom/reflex-search` (`v0.4.7`, Apache-2.0 weights on Hugging Face).

use crate::adapter::ReflexAdapterWirePayload;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

pub const REFLEX_MODEL_REPO: &str = "youdotcom/reflex-search";
pub const REFLEX_MODEL_REV: &str = "2ef7ba54e798781772537c886786d1b2a411fbcf";

/// Canonical 6-file `youdotcom/reflex-search` (`v0.4.7`) manifest and SHA-256 digests.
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
        "5300f6c3476d1477dc376e5ac770a1d7d4279a0002acf157979cde9d5c82caae",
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

pub fn is_valid_calibration_file(path: &Path) -> bool {
    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    let Ok(v) = serde_json::from_slice::<Value>(&bytes) else {
        return false;
    };
    if !matches!(
        v.get("version").and_then(Value::as_str),
        Some("0.4.7" | "0.4.6")
    ) {
        return false;
    }
    let Some(map) = v.get("model_adapters").and_then(Value::as_object) else {
        return false;
    };
    !map.is_empty()
        && map
            .values()
            .all(|entry| serde_json::from_value::<ReflexAdapterWirePayload>(entry.clone()).is_ok())
}

/// Verifies a `youdotcom/reflex-search` (`v0.4.6`) checkpoint directory, enforcing exact SHA-256
/// digests on `model.safetensors`, `heads.safetensors`, `tokenizer.json`, `heads.json`, and `config.json`,
/// plus schema/digest validation on `calibration.json` (allowing custom user `calibration.json` overrides).
pub fn verify_artifact_dir(dir: &Path) -> Result<()> {
    for &(name, expected_sha) in REFLEX_FILES {
        let p = dir.join(name);
        ensure!(p.exists(), "missing artifact file {}", p.display());
        if name == "calibration.json" && is_valid_calibration_file(&p) {
            continue;
        }
        let actual = sha256_file_hex(&p)?;
        if actual != expected_sha {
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
            .join("v0.4.7");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".cache")
            .join("youdotcom")
            .join("reflex-search")
            .join("v0.4.7");
    }
    std::env::temp_dir()
        .join("youdotcom")
        .join("reflex-search")
        .join("v0.4.7")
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
/// that a transport caller (`reqwest`, `fetch`, `urllib`) should download from Hugging Face (`v0.4.6`).
pub fn plan_artifact_downloads(
    explicit_dir: Option<PathBuf>,
) -> Result<(PathBuf, Vec<PlannedArtifactDownload>)> {
    let target_dir = explicit_dir.unwrap_or_else(default_artifact_cache_dir);
    std::fs::create_dir_all(&target_dir)
        .with_context(|| format!("create {}", target_dir.display()))?;

    if verify_artifact_dir(&target_dir).is_ok() {
        return Ok((target_dir, Vec::new()));
    }

    let base_url = format!("https://huggingface.co/{REFLEX_MODEL_REPO}/resolve/{REFLEX_MODEL_REV}");
    let mut missing = Vec::new();
    for &(name, expected_sha) in REFLEX_FILES {
        let dest_path = target_dir.join(name);
        if dest_path.exists()
            && let Ok(actual) = sha256_file_hex(&dest_path)
            && actual == expected_sha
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
