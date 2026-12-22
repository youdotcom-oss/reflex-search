//! Offline conversion of the pinned BF16 source into the SDK's INT8 inference bundle.
//!
//! `cargo run --release --locked --example compact_int8 -- ORIGINAL NEW_DIRECTORY`
//!
//! Point `S1_ARTIFACT_DIR` at the new directory before starting a resident runtime. Ship
//! only one bundle in the serving image. Older SDKs need the original. Conversion stores
//! the same codes and scales as INT8 inference, not a reversible copy of the BF16 weights.
//! Both input and output are verified against compiled digests. Do not mutate mapped files.
use anyhow::{Result, ensure};
use reflex_search::s1_engine::simd::bf16_to_f32;
use reflex_search::weights::{REFLEX_FILES, verify_artifact_dir};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, io::Write, path::Path};

#[derive(Deserialize, Serialize)]
struct Tensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

fn convert(source: &Path, dest: &Path) -> Result<()> {
    verify_artifact_dir(source)?;
    let bytes = fs::read(source.join("model.safetensors"))?;
    // Only the immutable original may be converted. Never quantize an already compact model.
    let source_digest = format!("{:x}", Sha256::digest(&bytes));
    ensure!(
        REFLEX_FILES.contains(&("model.safetensors", source_digest.as_str())),
        "expected original v1.0.0 checkpoint"
    );
    let end = 8 + u64::from_le_bytes(bytes[..8].try_into()?) as usize;
    let mut header: serde_json::Value = serde_json::from_slice(&bytes[8..end])?;
    header.as_object_mut().unwrap().remove("__metadata__");
    let input: BTreeMap<String, Tensor> = serde_json::from_value(header)?;
    let mut output = BTreeMap::new();
    let mut data = Vec::new();
    let mut count = 0;
    for (name, mut tensor) in input {
        let [start, stop] = tensor.data_offsets;
        let raw = &bytes[end + start..end + stop];
        let offset = data.len();
        if let [n, k] = tensor.shape[..]
            && !matches!(
                name.as_str(),
                "language_model.embed_tokens.weight" | "language_model.embedding_projection.weight"
            )
        {
            ensure!(tensor.dtype == "BF16");
            let mut scales = Vec::with_capacity(n * 4);
            for row in raw.chunks_exact(k * 2) {
                let values = row
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| bf16_to_f32(u16::from_le_bytes(b)));
                let peak = values.clone().map(f32::abs).fold(0., f32::max);
                let scale = if peak > 0. { peak / 127. } else { 1. };
                scales.extend_from_slice(&scale.to_le_bytes());
                data.extend(
                    values.map(|x| (x / scale).round_ties_even().clamp(-127., 127.) as i8 as u8),
                );
            }
            tensor.dtype = "I8".into();
            output.insert(
                format!("{name}.scale"),
                Tensor {
                    dtype: "F32".into(),
                    shape: vec![n],
                    data_offsets: [data.len(), data.len() + scales.len()],
                },
            );
            tensor.data_offsets = [offset, data.len()];
            data.extend(scales);
            count += 1;
        } else {
            data.extend_from_slice(raw);
            tensor.data_offsets = [offset, data.len()];
        }
        output.insert(name, tensor);
    }
    ensure!(count == 217);
    let mut encoded = serde_json::to_vec(&output)?;
    encoded.resize(encoded.len().next_multiple_of(8), b' ');
    fs::create_dir(dest)?;
    let mut file = fs::File::create_new(dest.join("model.safetensors"))?;
    file.write_all(&(encoded.len() as u64).to_le_bytes())?;
    file.write_all(&encoded)?;
    file.write_all(&data)?;
    drop(file);
    for &(name, _) in REFLEX_FILES {
        if name != "model.safetensors" {
            fs::copy(source.join(name), dest.join(name))?;
        }
    }
    verify_artifact_dir(dest)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    ensure!(args.len() == 3, "usage: compact_int8 SOURCE NEW_DIRECTORY");
    convert(Path::new(&args[1]), Path::new(&args[2]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use reflex_search::{s1_engine::S1Engine, weights::plan_artifact_downloads};

    #[test]
    fn compact_preserves_encoder_and_needs_no_download() -> Result<()> {
        let Some(source) = std::env::var_os("S1_ARTIFACT_DIR") else {
            return Ok(());
        };
        let source = Path::new(&source);
        let dest = std::env::temp_dir().join(format!("reflex-int8-{}", std::process::id()));
        convert(source, &dest)?;
        assert!(
            fs::metadata(dest.join("model.safetensors"))?.len() + 135_000_000
                < fs::metadata(source.join("model.safetensors"))?.len()
        );
        assert!(plan_artifact_downloads(Some(dest.clone()))?.1.is_empty());
        let pairs = [(
            "extracted_doc".to_owned(),
            "A report on quarterly revenue.".to_owned(),
        )];
        let expected = S1Engine::load(source)?.encode_states_z(&pairs);
        assert_eq!(expected.len(), 1);
        assert_eq!(expected, S1Engine::load(&dest)?.encode_states_z(&pairs));
        let model = dest.join("model.safetensors");
        let mut file = fs::OpenOptions::new().append(true).open(model)?;
        file.write_all(&[0])?;
        drop(file);
        let error = verify_artifact_dir(&dest).unwrap_err();
        assert!(error.to_string().contains("SHA256 mismatch"));
        let (_, repairs) = plan_artifact_downloads(Some(dest.clone()))?;
        assert_eq!(repairs.len(), 1);
        assert_eq!(repairs[0].name, "model.safetensors");
        fs::remove_dir_all(dest)?;
        Ok(())
    }
}
