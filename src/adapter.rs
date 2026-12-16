//! Stateless ~3-5 KB HMAC-SHA256 `rxa1` adapter codec, OOD-guarded `st.z` shifter,
//! built-in per-model MCP Resources, and 5-fold CV + 95% Wilson calibrator (1:1 parity with TypeScript).

pub(crate) mod d0;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, bail, ensure};
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD as B64_STD, URL_SAFE_NO_PAD as B64_URL};
use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::Sha256;

pub const CURRENT_ENCODER_FINGERPRINT: &str =
    "d0:ff11bc62d92dbdb7557aee8b2419f9c02b0567734073861b4da5a8424392f78f";

pub fn expected_fingerprint_for_artifact(artifact_cal: Option<&serde_json::Value>) -> &str {
    artifact_cal
        .and_then(|cal| cal.get("encoder_fingerprint"))
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(CURRENT_ENCODER_FINGERPRINT)
}

const TOKEN_PREFIX: &str = "rxa1";
const MAX_ADAPTER_TOKEN_BYTES: usize = 6_144;
const STATE_DIM: usize = 768;
/// Fallback HMAC key used only for local single-user development when `REFLEX_ADAPTER_HMAC_SECRET` is unset.
/// Production multi-tenant deployments MUST set a private `REFLEX_ADAPTER_HMAC_SECRET`.
pub const LOCAL_UNSIGNED_DEV_HMAC_KEY: &str = "reflex-adapter-local-dev-hmac-2026";

type HmacSha256 = Hmac<Sha256>;

/// Resolves the HMAC-SHA256 signing secret from `REFLEX_ADAPTER_HMAC_SECRET` (falling back to
/// `LOCAL_UNSIGNED_DEV_HMAC_KEY` only for local single-user development).
pub fn resolve_adapter_hmac_secret() -> String {
    std::env::var("REFLEX_ADAPTER_HMAC_SECRET")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| LOCAL_UNSIGNED_DEV_HMAC_KEY.to_string())
}

pub fn resolve_adapter_active_kid() -> String {
    std::env::var("REFLEX_ADAPTER_KID")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "k1".to_string())
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QuantizedVecWire {
    #[serde(default, skip_serializing_if = "String::is_empty", alias = "q")]
    pub q_i8: String,
    #[serde(alias = "s")]
    pub scale: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WireHeadShift {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_b: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temp_scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub w_f16: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub q_i8: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub q_scale: Option<f64>,
}

/// Bounded policy override fields packed into a calibrated `rxa1.*` adapter token.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AdapterPolicyWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covered_branch: Option<[u8; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub early_worth_milli: Option<[u16; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focused_read_cap: Option<u8>,
    /// Maximum parallel sub-queries allowed on `round >= 2` when `perceived_difficulty` is `"hard"` (`4..12`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub round2_hard_ceiling: Option<u8>,
    /// Maximum `recommended_extract_urls` emitted on `round >= 3` (`0..3`) to curb or encourage late-turn reading.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub round3_max_extract_urls: Option<u8>,
    /// BM25 score ratio (`0.35..0.85`, default `0.58`) required to unlock a second disjoint window on non-`"hard"` extracts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bm25_secondary_peak_ratio: Option<f64>,
    /// Minimum `intent_match_score` (`0.50..0.85`, default `0.65`) required for a bare root homepage (`https://domain/`) to pass `meets_intent`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bare_root_min_score: Option<f64>,
    /// Per-model `intent_match_score` floor (`0.38..0.62`) required for non-root extracted documents to pass `meets_intent`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc_meets_intent_floor: Option<f64>,
    /// Earliest search round (`1..10`) at which Gate 2 may transition non-empty returns from `"read"` to `"answer"` or `"stop"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_answer_round: Option<u8>,
    /// Search round (`4..9`) at which broad multi-facet searches begin tapering from `"read"` to `"answer"` when coverage suffices.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub broad_taper_round: Option<u8>,
    /// Per-model Round-1 `P(highlights_sufficient)` floor (`0.50..1.00`) required before Gate 2 may emit `"answer"` on Turn 1 via the sufficiency probe. `1.0` disables the Round-1 probe path entirely for this model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r1_highlight_floor: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflexAdapterWirePayload {
    pub v: u8,
    pub encoder_fingerprint: String,
    pub kid: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset_slug: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nn_floor: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub centroids_f16: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub centroids_i8: Option<Vec<QuantizedVecWire>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worth_reading: Option<WireHeadShift>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extract_relevance: Option<WireHeadShift>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_step_stop: Option<WireHeadShift>,
    /// Set-shape detector shift: applied to the intent/summary state `z` to estimate `P(set-shaped intent)`
    /// (answer is an exhaustive set of items or their count). Language-agnostic: fitted on the multilingual
    /// `embeddinggemma-2` geometry rather than lexical cues. `None` preserves legacy behavior (no detection).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub set_shape: Option<WireHeadShift>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub policy: Option<AdapterPolicyWire>,
}

#[derive(Debug, Clone)]
pub struct ParsedHeadShift {
    pub delta_b: f64,
    pub temp_scale: f64,
    pub w: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Default)]
pub struct ParsedAdapterPolicy {
    pub covered_branch: Option<[u8; 2]>,
    pub early_worth_milli: Option<[u16; 3]>,
    pub focused_read_cap: Option<u8>,
    pub round2_hard_ceiling: Option<usize>,
    pub round3_max_extract_urls: Option<usize>,
    pub bm25_secondary_peak_ratio: Option<f64>,
    pub bare_root_min_score: Option<f64>,
    pub doc_meets_intent_floor: Option<f64>,
    pub min_answer_round: Option<u8>,
    pub broad_taper_round: Option<u8>,
    pub r1_highlight_floor: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct VerifiedReflexAdapter {
    pub kid: String,
    pub encoder_fingerprint: String,
    pub preset_slug: String,
    pub nn_floor: f64,
    pub centroids: Vec<Vec<f32>>,
    pub worth_reading: Option<ParsedHeadShift>,
    pub extract_relevance: Option<ParsedHeadShift>,
    pub next_step_stop: Option<ParsedHeadShift>,
    pub set_shape: Option<ParsedHeadShift>,
    pub policy: ParsedAdapterPolicy,
}

impl VerifiedReflexAdapter {
    /// Returns `true` when this adapter carries no model-specific decision shifts and no policy
    /// overrides (`identity`). The shared `set_shape` detector is intent-level infrastructure
    /// (merged from consensus for every caller) and does not make an adapter non-identity.
    pub fn is_identity(&self) -> bool {
        self.policy.focused_read_cap.is_none()
            && self.policy.early_worth_milli.is_none()
            && self.policy.covered_branch.is_none()
            && self.worth_reading.is_none()
            && self.extract_relevance.is_none()
            && self.next_step_stop.is_none()
            && self.policy.round2_hard_ceiling.is_none()
            && self.policy.round3_max_extract_urls.is_none()
            && self.policy.bm25_secondary_peak_ratio.is_none()
            && self.policy.bare_root_min_score.is_none()
            && self.policy.doc_meets_intent_floor.is_none()
            && self.policy.min_answer_round.is_none()
            && self.policy.broad_taper_round.is_none()
            && self.policy.r1_highlight_floor.is_none()
    }
}

fn f32_to_f16_bits(val: f32) -> u16 {
    if val.is_nan() {
        return 0x7e00;
    }
    let sign = if val.is_sign_negative() { 0x8000u16 } else { 0 };
    let abs = val.abs() as f64;
    if !abs.is_finite() {
        return sign | 0x7c00;
    }
    if abs == 0.0 {
        return sign;
    }
    if abs >= 65504.0 {
        return sign | 0x7bff;
    }
    if abs < 2f64.powi(-14) {
        let sub = (abs / 2f64.powi(-24)).round() as u16;
        return sign | (sub & 0x03ff);
    }
    let exp = abs.log2().floor() as i32;
    let mant = ((abs / 2f64.powi(exp) - 1.0) * 1024.0).round() as i32;
    if mant >= 1024 {
        let next_exp = exp + 1;
        if next_exp > 15 {
            return sign | 0x7bff;
        }
        return sign | (((next_exp + 15) as u16) << 10);
    }
    sign | (((exp + 15) as u16) << 10) | ((mant as u16) & 0x03ff)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = if (bits & 0x8000) == 0 {
        1.0f64
    } else {
        -1.0f64
    };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x03ff) as f64;
    if exp == 0 {
        if frac == 0.0 {
            return (sign * 0.0) as f32;
        }
        return (sign * 2f64.powi(-14) * (frac / 1024.0)) as f32;
    }
    if exp == 0x1f {
        return if frac == 0.0 {
            (sign * f64::INFINITY) as f32
        } else {
            f32::NAN
        };
    }
    (sign * 2f64.powi(exp - 15) * (1.0 + frac / 1024.0)) as f32
}

pub fn encode_float16_vec(vec: &[f32]) -> String {
    let mut buf = Vec::with_capacity(vec.len() * 2);
    for &v in vec {
        buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    B64_STD.encode(buf)
}

pub fn decode_float16_vec(b64: &str, expected_dim: usize) -> Result<Vec<f32>> {
    let bytes = B64_STD.decode(b64.trim()).context("invalid fp16 base64")?;
    ensure!(
        bytes.len() == expected_dim * 2,
        "expected {} fp16 bytes, got {}",
        expected_dim * 2,
        bytes.len()
    );
    let mut out = Vec::with_capacity(expected_dim);
    for &chunk in bytes.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(chunk);
        out.push(f16_bits_to_f32(bits));
    }
    Ok(out)
}

pub fn encode_int8_vec(vec: &[f32]) -> (String, f64) {
    let max_abs = vec.iter().map(|&v| (v as f64).abs()).fold(0.0f64, f64::max);
    let scale = if max_abs > 1e-9 { max_abs / 127.0 } else { 0.0 };
    let rounded_scale = (scale * 1_000_000.0).round() / 1_000_000.0;
    let mut bytes = Vec::with_capacity(vec.len());
    for &v in vec {
        let q = if rounded_scale > 0.0 {
            ((v as f64) / rounded_scale).round().clamp(-127.0, 127.0) as i8
        } else {
            0i8
        };
        bytes.push(q as u8);
    }
    (B64_STD.encode(bytes), rounded_scale)
}

pub fn decode_int8_vec(b64: &str, scale: f64, expected_dim: usize) -> Result<Vec<f32>> {
    let bytes = B64_STD.decode(b64.trim()).context("invalid int8 base64")?;
    ensure!(
        bytes.len() == expected_dim,
        "expected {} int8 bytes, got {}",
        expected_dim,
        bytes.len()
    );
    let s = scale.clamp(0.0, 10.0) as f32;
    Ok(bytes.into_iter().map(|b| ((b as i8) as f32) * s).collect())
}

fn clamp_vec_norm(mut vec: Vec<f32>, max_l2: f64) -> Vec<f32> {
    let sq: f64 = vec.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let norm = sq.sqrt();
    if norm > max_l2 && norm > 0.0 {
        let scale = (max_l2 / norm) as f32;
        for x in &mut vec {
            *x *= scale;
        }
    }
    vec
}

fn parse_head_shift(raw: Option<&WireHeadShift>) -> Result<Option<ParsedHeadShift>> {
    let Some(r) = raw else { return Ok(None) };
    let delta_b = r.delta_b.unwrap_or(0.0).clamp(-0.6, 0.6);
    let temp_scale = r.temp_scale.unwrap_or(1.0).clamp(0.65, 1.65);
    let w = if let (Some(q), Some(sc)) = (&r.q_i8, r.q_scale) {
        Some(clamp_vec_norm(decode_int8_vec(q, sc, STATE_DIM)?, 1.25))
    } else if let Some(s) = &r.w_f16 {
        Some(clamp_vec_norm(decode_float16_vec(s, STATE_DIM)?, 1.25))
    } else {
        None
    };
    Ok(Some(ParsedHeadShift {
        delta_b,
        temp_scale,
        w,
    }))
}

fn parse_wire_payload(wire: ReflexAdapterWirePayload) -> Result<VerifiedReflexAdapter> {
    let mut centroids = Vec::new();
    if let Some(c_i8) = wire.centroids_i8 {
        for item in c_i8.into_iter().take(8) {
            centroids.push(decode_int8_vec(&item.q_i8, item.scale, STATE_DIM)?);
        }
    } else {
        for c_b64 in wire.centroids_f16.unwrap_or_default().into_iter().take(8) {
            centroids.push(decode_float16_vec(&c_b64, STATE_DIM)?);
        }
    }
    let p = wire.policy.unwrap_or_default();
    let focused_read_cap = p.focused_read_cap;
    if let Some(cap) = focused_read_cap {
        ensure!(
            wire.encoder_fingerprint.starts_with("d0:") && (1..=2).contains(&cap),
            "invalid D0 focused read policy"
        );
    }
    let early_worth_milli = p.early_worth_milli;
    if let Some(cuts) = early_worth_milli {
        ensure!(
            wire.encoder_fingerprint.starts_with("d0:")
                && cuts.iter().all(|v| (350..=850).contains(v))
                && focused_read_cap.is_none(),
            "invalid personalized read floors"
        );
    }
    let covered_branch = p.covered_branch;
    if let Some(modes) = covered_branch {
        ensure!(
            wire.encoder_fingerprint.starts_with("d0:")
                && modes != [0, 0]
                && modes.iter().all(|v| *v <= 2),
            "invalid branch policy"
        );
    }
    let policy = ParsedAdapterPolicy {
        covered_branch,
        early_worth_milli,
        focused_read_cap,
        round2_hard_ceiling: p.round2_hard_ceiling.map(|v| (v as usize).clamp(4, 12)),
        round3_max_extract_urls: p.round3_max_extract_urls.map(|v| (v as usize).min(3)),
        bm25_secondary_peak_ratio: p.bm25_secondary_peak_ratio.map(|v| v.clamp(0.35, 0.85)),
        bare_root_min_score: p.bare_root_min_score.map(|v| v.clamp(0.50, 0.85)),
        doc_meets_intent_floor: p.doc_meets_intent_floor.map(|v| v.clamp(0.38, 0.62)),
        min_answer_round: p.min_answer_round.map(|v| v.clamp(1, 10)),
        broad_taper_round: p.broad_taper_round.map(|v| v.clamp(4, 9)),
        r1_highlight_floor: p.r1_highlight_floor.map(|v| v.clamp(0.50, 1.00)),
    };
    Ok(VerifiedReflexAdapter {
        kid: if wire.kid.is_empty() {
            "k1".to_string()
        } else {
            wire.kid
        },
        encoder_fingerprint: wire.encoder_fingerprint,
        preset_slug: wire.preset_slug.unwrap_or_else(|| "custom".to_string()),
        nn_floor: wire.nn_floor.unwrap_or(0.0).clamp(0.0, 0.99),
        centroids,
        worth_reading: parse_head_shift(wire.worth_reading.as_ref())?,
        extract_relevance: parse_head_shift(wire.extract_relevance.as_ref())?,
        next_step_stop: parse_head_shift(wire.next_step_stop.as_ref())?,
        set_shape: parse_head_shift(wire.set_shape.as_ref())?,
        policy,
    })
}

fn pack_wire_for_deflate(payload: &ReflexAdapterWirePayload) -> Result<Vec<u8>> {
    let mut compact = payload.clone();
    let mut raw_blob: Vec<u8> = Vec::new();
    let mut next_slot = 0usize;

    if let Some(cs) = &mut compact.centroids_i8 {
        for item in cs.iter_mut() {
            if !item.q_i8.is_empty() {
                let bytes = B64_STD.decode(item.q_i8.trim()).context("centroid q_i8")?;
                ensure!(bytes.len() == STATE_DIM, "centroid int8 dim mismatch");
                raw_blob.extend_from_slice(&bytes);
                item.q_i8 = format!("@{next_slot}");
                next_slot += 1;
            }
        }
    }
    for shift in [
        &mut compact.worth_reading,
        &mut compact.extract_relevance,
        &mut compact.next_step_stop,
        &mut compact.set_shape,
    ]
    .into_iter()
    .flatten()
    {
        if let Some(q_b64) = shift.q_i8.take() {
            let bytes = B64_STD.decode(q_b64.trim()).context("head q_i8")?;
            ensure!(bytes.len() == STATE_DIM, "head int8 dim mismatch");
            raw_blob.extend_from_slice(&bytes);
            shift.q_i8 = Some(format!("@{next_slot}"));
            next_slot += 1;
        }
    }

    let mut framed = serde_json::to_vec(&compact)?;
    if !raw_blob.is_empty() {
        framed.push(0u8);
        framed.extend_from_slice(&raw_blob);
    }
    Ok(framed)
}

fn unpack_inflated_wire(inflated: &[u8]) -> Result<ReflexAdapterWirePayload> {
    let (json_slice, blob_slice) = match inflated.iter().position(|&b| b == 0) {
        Some(pos) => (&inflated[..pos], &inflated[pos + 1..]),
        None => (inflated, &[][..]),
    };
    let mut wire: ReflexAdapterWirePayload = serde_json::from_slice(json_slice)?;
    if !blob_slice.is_empty() {
        if let Some(cs) = &mut wire.centroids_i8 {
            for item in cs.iter_mut() {
                if let Some(rest) = item.q_i8.strip_prefix('@') {
                    let slot: usize = rest.parse().context("invalid centroid @slot")?;
                    let start = slot.saturating_mul(STATE_DIM);
                    let end = start.saturating_add(STATE_DIM);
                    ensure!(end <= blob_slice.len(), "truncated centroid int8 trailer");
                    item.q_i8 = B64_STD.encode(&blob_slice[start..end]);
                }
            }
        }
        for shift in [
            &mut wire.worth_reading,
            &mut wire.extract_relevance,
            &mut wire.next_step_stop,
            &mut wire.set_shape,
        ]
        .into_iter()
        .flatten()
        {
            if let Some(rest) = shift.q_i8.as_deref().and_then(|s| s.strip_prefix('@')) {
                let slot: usize = rest.parse().context("invalid head @slot")?;
                let start = slot.saturating_mul(STATE_DIM);
                let end = start.saturating_add(STATE_DIM);
                ensure!(end <= blob_slice.len(), "truncated head int8 trailer");
                shift.q_i8 = Some(B64_STD.encode(&blob_slice[start..end]));
            }
        }
    }
    Ok(wire)
}

pub fn decode_reflex_adapter_token_wire(token: &str) -> Result<ReflexAdapterWirePayload> {
    let parts: Vec<&str> = token.trim().split('.').collect();
    ensure!(
        parts.len() == 3 && parts[0] == TOKEN_PREFIX,
        "invalid rxa1 token"
    );
    let comp = B64_URL.decode(parts[1])?;
    let mut dec = DeflateDecoder::new(&comp[..]);
    let mut inflated = Vec::new();
    dec.read_to_end(&mut inflated)?;
    unpack_inflated_wire(&inflated)
}

pub fn sign_reflex_adapter_token(
    payload: &ReflexAdapterWirePayload,
    secret: &str,
) -> Result<String> {
    let framed_bytes = pack_wire_for_deflate(payload)?;
    let mut enc = DeflateEncoder::new(Vec::new(), Compression::best());
    enc.write_all(&framed_bytes)?;
    let compressed = enc.finish()?;
    let payload_b64 = B64_URL.encode(compressed);
    let signing_input = format!("{TOKEN_PREFIX}.{payload_b64}");

    let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).context("HMAC key")?;
    mac.update(signing_input.as_bytes());
    let sig = B64_URL.encode(mac.finalize().into_bytes());
    let token = format!("{signing_input}.{sig}");
    if token.len() > MAX_ADAPTER_TOKEN_BYTES {
        bail!("Signed adapter token exceeds {MAX_ADAPTER_TOKEN_BYTES} byte header limit");
    }
    Ok(token)
}

#[derive(Debug)]
pub enum VerifyAdapterOutcome {
    Ok(Box<VerifiedReflexAdapter>),
    Invalid { stale: bool, reason: String },
}

fn verified_token_cache() -> &'static Mutex<HashMap<String, VerifiedReflexAdapter>> {
    static CACHE: OnceLock<Mutex<HashMap<String, VerifiedReflexAdapter>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::with_capacity(64)))
}

pub fn verify_reflex_adapter_token(
    token: &str,
    secret: &str,
    active_kid: &str,
) -> VerifyAdapterOutcome {
    verify_reflex_adapter_token_for_fingerprint(
        token,
        secret,
        active_kid,
        CURRENT_ENCODER_FINGERPRINT,
    )
}

pub fn verify_reflex_adapter_token_for_fingerprint(
    token: &str,
    secret: &str,
    active_kid: &str,
    expected_fingerprint: &str,
) -> VerifyAdapterOutcome {
    let trimmed = token.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_ADAPTER_TOKEN_BYTES {
        return VerifyAdapterOutcome::Invalid {
            stale: false,
            reason: "Empty or oversized adapter token".to_string(),
        };
    }
    let parts: Vec<&str> = trimmed.split('.').collect();
    if parts.len() != 3 || parts[0] != TOKEN_PREFIX || parts[1].is_empty() || parts[2].is_empty() {
        return VerifyAdapterOutcome::Invalid {
            stale: false,
            reason: "Invalid rxa1 token envelope".to_string(),
        };
    }
    let Ok(sig_bytes) = B64_URL.decode(parts[2]) else {
        return VerifyAdapterOutcome::Invalid {
            stale: false,
            reason: "Invalid base64url HMAC signature".to_string(),
        };
    };
    let signing_input = format!("{}.{}", parts[0], parts[1]);
    let Ok(mut mac) = HmacSha256::new_from_slice(secret.as_bytes()) else {
        return VerifyAdapterOutcome::Invalid {
            stale: false,
            reason: "Invalid HMAC key".to_string(),
        };
    };
    mac.update(signing_input.as_bytes());
    if mac.verify_slice(&sig_bytes).is_err() {
        return VerifyAdapterOutcome::Invalid {
            stale: false,
            reason: "Invalid adapter HMAC signature".to_string(),
        };
    }

    let cache_key = format!("{expected_fingerprint}:{active_kid}:{trimmed}");
    if let Ok(guard) = verified_token_cache().lock()
        && let Some(hit) = guard.get(&cache_key)
    {
        return VerifyAdapterOutcome::Ok(Box::new(hit.clone()));
    }
    let Ok(comp_bytes) = B64_URL.decode(parts[1]) else {
        return VerifyAdapterOutcome::Invalid {
            stale: false,
            reason: "Malformed base64url payload".to_string(),
        };
    };
    let mut dec = DeflateDecoder::new(&comp_bytes[..]);
    let mut inflated = Vec::new();
    if dec.read_to_end(&mut inflated).is_err() {
        return VerifyAdapterOutcome::Invalid {
            stale: false,
            reason: "Deflate decompression failed".to_string(),
        };
    }
    let Ok(wire) = unpack_inflated_wire(&inflated) else {
        return VerifyAdapterOutcome::Invalid {
            stale: false,
            reason: "Malformed adapter JSON or int8 trailer".to_string(),
        };
    };
    if wire.v != 1 {
        return VerifyAdapterOutcome::Invalid {
            stale: true,
            reason: format!("Unsupported adapter version {}", wire.v),
        };
    }
    if wire.kid != active_kid || wire.encoder_fingerprint != expected_fingerprint {
        return VerifyAdapterOutcome::Invalid {
            stale: true,
            reason: format!(
                "Stale adapter fingerprint ({}, expected {}) or kid ({})",
                wire.encoder_fingerprint, expected_fingerprint, wire.kid
            ),
        };
    }
    match parse_wire_payload(wire) {
        Ok(parsed) => {
            if let Ok(mut guard) = verified_token_cache().lock() {
                if guard.len() >= 64 {
                    guard.clear();
                }
                guard.insert(cache_key, parsed.clone());
            }
            VerifyAdapterOutcome::Ok(Box::new(parsed))
        }
        Err(e) => VerifyAdapterOutcome::Invalid {
            stale: false,
            reason: format!("Malformed adapter vectors: {e}"),
        },
    }
}

fn dot768(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .take(STATE_DIM)
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}

pub fn is_state_in_adapter_domain(
    state_z: Option<&[f32]>,
    adapter: &VerifiedReflexAdapter,
) -> bool {
    if adapter.centroids.is_empty() || adapter.nn_floor <= 0.0 {
        return true;
    }
    let Some(z) = state_z.filter(|v| v.len() >= STATE_DIM) else {
        return false;
    };
    let best_cos = adapter
        .centroids
        .iter()
        .map(|c| dot768(c, z))
        .fold(f64::NEG_INFINITY, f64::max);
    best_cos >= adapter.nn_floor
}

/// Probability that the research intent is **set-shaped** (its answer is an exhaustive set of items or
/// their count), from the fitted `set_shape` directional head over the frozen intent/summary state `z`.
///
/// Returns `None` when no `set_shape` head is installed (legacy behavior: caller falls back to its own
/// heuristic/classifier). Language-agnostic: the head is a linear probe on multilingual
/// `embeddinggemma-2` geometry, not on lexical cues. `p_base` should be the caller's prior
/// (e.g. `0.5` for a neutral prior, or a base-rate prior); the head applies its zero-centered
/// residual with `delta_b == 0` exactly like the per-model decision heads.
pub fn set_shape_probability(
    p_base: f64,
    state_z: Option<&[f32]>,
    adapter: Option<&VerifiedReflexAdapter>,
) -> Option<f64> {
    let ad = adapter?;
    let _ = ad.set_shape.as_ref()?;
    Some(apply_adapter_prob_shift(
        p_base,
        state_z,
        ad.set_shape.as_ref(),
        Some(ad),
    ))
}

/// Whether the intent is set-shaped at the given probability threshold (default operating point `0.5`).
pub fn is_set_shaped(
    p_base: f64,
    state_z: Option<&[f32]>,
    adapter: Option<&VerifiedReflexAdapter>,
    threshold: f64,
) -> Option<bool> {
    set_shape_probability(p_base, state_z, adapter).map(|p| p >= threshold)
}

/// Calibrated Round-1 `P(highlights_sufficient | summary_z)` (`0..1`) over the `768`-d Gate-2
/// summary embedding (`0.0 ms` extra encoder latency).
///
pub fn r1_highlights_sufficient_prob(
    state_z: Option<&[f32]>,
    artifact_cal: Option<&serde_json::Value>,
) -> Option<f64> {
    if std::env::var("REFLEX_DISABLE_R1_PROBE")
        .ok()
        .is_some_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"))
    {
        return None;
    }
    let z = state_z?;
    if z.len() < STATE_DIM {
        return None;
    }

    if let Some(cfg) = artifact_cal.and_then(|c| c.get("r1_highlights_sufficient")) {
        if cfg.as_bool() == Some(false) {
            return None;
        }
        let w_i8 = cfg.get("w_i8").and_then(serde_json::Value::as_str)?;
        let scale = cfg.get("w_scale").and_then(serde_json::Value::as_f64)?;
        let bias = cfg
            .get("bias")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        let w = decode_int8_vec(w_i8, scale, STATE_DIM).ok()?;
        let logit = (dot768(&w, z) + bias).clamp(-14.0, 14.0);
        return Some(1.0 / (1.0 + (-logit).exp()));
    }

    None
}

pub fn apply_adapter_prob_shift(
    p_base: f64,
    state_z: Option<&[f32]>,
    shift: Option<&ParsedHeadShift>,
    adapter: Option<&VerifiedReflexAdapter>,
) -> f64 {
    let (Some(sh), Some(ad)) = (shift, adapter) else {
        return p_base;
    };
    if !is_state_in_adapter_domain(state_z, ad) {
        return p_base;
    }
    let p_clamped = p_base.clamp(1e-6, 1.0 - 1e-6);
    let logit_base = (p_clamped / (1.0 - p_clamped)).ln();
    let linear_term = match (&sh.w, state_z) {
        (Some(w), Some(z)) if z.len() >= STATE_DIM => dot768(w, z),
        _ => 0.0,
    };
    let logit_adj = ((logit_base + sh.delta_b + linear_term) / sh.temp_scale).clamp(-14.0, 14.0);
    1.0 / (1.0 + (-logit_adj).exp())
}

struct ModelCatalogEntry {
    slug: &'static str,
    display_name: &'static str,
    aliases: &'static [&'static str],
    summary: &'static str,
}

const MODEL_CATALOG: &[ModelCatalogEntry] = &[
    ModelCatalogEntry {
        slug: "mercury-3",
        display_name: "Mercury 3",
        aliases: &["inception/mercury-3"],
        summary: "mercury-3: D0 caller preset.",
    },
    ModelCatalogEntry {
        slug: "muse-wonder-1.0",
        display_name: "Muse Wonder 1.0",
        aliases: &["muse-wonder", "meta/muse-wonder"],
        summary: "muse-wonder-1.0: D0 identity.",
    },
    ModelCatalogEntry {
        slug: "muse-ember-1.0",
        display_name: "Muse Ember 1.0",
        aliases: &["muse-ember", "meta/muse-ember"],
        summary: "muse-ember-1.0: D0 identity.",
    },
    ModelCatalogEntry {
        slug: "muse-spark-1.3",
        display_name: "Muse Spark 1.3",
        aliases: &["muse-spark", "meta/muse-spark-1.3"],
        summary: "muse-spark-1.3: D0 identity.",
    },
    ModelCatalogEntry {
        slug: "deepseek-v4.1-flash",
        display_name: "DeepSeek V4.1 Flash",
        aliases: &["deepseek/deepseek-v4.1-flash"],
        summary: "deepseek-v4.1-flash: D0 caller preset.",
    },
    ModelCatalogEntry {
        slug: "deepseek-v4-pro",
        display_name: "DeepSeek V4 Pro",
        aliases: &["deepseek/deepseek-v4-pro"],
        summary: "deepseek-v4-pro: D0 caller preset.",
    },
    ModelCatalogEntry {
        slug: "qwen4-max",
        display_name: "Qwen4 Max",
        aliases: &["qwen/qwen4-max"],
        summary: "qwen4-max: D0 caller preset.",
    },
    ModelCatalogEntry {
        slug: "qwen3.8-max",
        display_name: "Qwen3.8 Max",
        aliases: &["qwen/qwen3.8-max-0902"],
        summary: "qwen3.8-max: D0 caller preset.",
    },
    ModelCatalogEntry {
        slug: "qwen3.8-flash",
        display_name: "Qwen3.8 Flash",
        aliases: &["qwen/qwen3.8-flash", "qwen3.8-27b"],
        summary: "qwen3.8-flash: D0 caller preset.",
    },
    ModelCatalogEntry {
        slug: "kimi-k3.1-pro",
        display_name: "Kimi K3.1 Pro",
        aliases: &["moonshotai/kimi-k3.1-pro"],
        summary: "kimi-k3.1-pro: D0 caller preset.",
    },
    ModelCatalogEntry {
        slug: "kimi-k3",
        display_name: "Kimi K3",
        aliases: &["moonshotai/kimi-k3"],
        summary: "kimi-k3: D0 caller preset.",
    },
    ModelCatalogEntry {
        slug: "glm-5.4",
        display_name: "GLM 5.4",
        aliases: &["z-ai/glm-5.4"],
        summary: "glm-5.4: D0 caller preset.",
    },
    ModelCatalogEntry {
        slug: "glm-5.3",
        display_name: "GLM 5.3",
        aliases: &["z-ai/glm-5.3"],
        summary: "glm-5.3: D0 caller preset.",
    },
    ModelCatalogEntry {
        slug: "glm-5.3-flash",
        display_name: "GLM 5.3 Flash",
        aliases: &["z-ai/glm-5.3-flash"],
        summary: "glm-5.3-flash: D0 caller preset.",
    },
    ModelCatalogEntry {
        slug: "beam-501b-a23b",
        display_name: "Beam 501B-A23B",
        aliases: &["reflection/beam-1.0-501b-a23b"],
        summary: "beam-501b-a23b: D0 caller preset.",
    },
    ModelCatalogEntry {
        slug: "minimax-m3",
        display_name: "MiniMax M3",
        aliases: &["minimax/minimax-m3"],
        summary: "minimax-m3: D0 caller preset.",
    },
    ModelCatalogEntry {
        slug: "gpt-oss-120b",
        display_name: "GPT-OSS 120B",
        aliases: &["openai/gpt-oss-120b"],
        summary: "gpt-oss-120b: D0 identity.",
    },
];

fn find_preset(slug_or_alias: &str) -> Option<&'static ModelCatalogEntry> {
    let raw = slug_or_alias.trim().to_ascii_lowercase();
    let key = raw
        .strip_prefix("youdotcom/")
        .or_else(|| raw.strip_prefix("you/"))
        .unwrap_or(&raw);
    MODEL_CATALOG.iter().find(|p| {
        p.slug.eq_ignore_ascii_case(key) || p.aliases.iter().any(|a| a.eq_ignore_ascii_case(key))
    })
}

fn preset_to_wire(p: &ModelCatalogEntry, kid: &str) -> ReflexAdapterWirePayload {
    make_identity_wire(p.slug, CURRENT_ENCODER_FINGERPRINT, kid)
}

fn make_identity_wire(slug: &str, expected_fp: &str, kid: &str) -> ReflexAdapterWirePayload {
    ReflexAdapterWirePayload {
        v: 1,
        encoder_fingerprint: expected_fp.to_string(),
        kid: kid.to_string(),
        preset_slug: Some(slug.to_string()),
        nn_floor: None,
        centroids_f16: None,
        centroids_i8: None,
        worth_reading: None,
        extract_relevance: None,
        next_step_stop: None,
        set_shape: None,
        policy: None,
    }
}

pub fn resolve_builtin_preset(slug_or_alias: &str) -> Option<VerifiedReflexAdapter> {
    let kid = resolve_adapter_active_kid();
    if slug_or_alias.trim().eq_ignore_ascii_case("identity") {
        return parse_wire_payload(make_identity_wire(
            "identity",
            CURRENT_ENCODER_FINGERPRINT,
            &kid,
        ))
        .ok();
    }
    if let Some(p) = find_preset(slug_or_alias) {
        return parse_wire_payload(preset_to_wire(p, &kid)).ok();
    }
    None
}

pub fn parse_wire_payload_value(val: &serde_json::Value) -> Option<VerifiedReflexAdapter> {
    let wire: ReflexAdapterWirePayload = serde_json::from_value(val.clone()).ok()?;
    if wire.encoder_fingerprint != CURRENT_ENCODER_FINGERPRINT {
        return None;
    }
    parse_wire_payload(wire).ok()
}

#[derive(Clone, Debug)]
pub struct ResolvedInboundAdapter {
    pub adapter: Option<VerifiedReflexAdapter>,
    pub explicit: bool,
    pub stale: bool,
    pub warning: Option<String>,
}

pub fn resolve_artifact_model_adapter(
    artifact_cal: Option<&serde_json::Value>,
    slug_or_alias: &str,
) -> Option<VerifiedReflexAdapter> {
    if slug_or_alias.trim().eq_ignore_ascii_case("identity") {
        let fp = expected_fingerprint_for_artifact(artifact_cal);
        return parse_wire_payload(make_identity_wire("identity", fp, "k1")).ok();
    }
    let cal = artifact_cal?;
    let map = cal.get("model_adapters")?.as_object()?;
    let canonical = find_preset(slug_or_alias)
        .map(|p| p.slug)
        .unwrap_or_else(|| slug_or_alias.trim());
    if let Some(v) = map
        .get(canonical)
        .or_else(|| map.get(&slug_or_alias.trim().to_ascii_lowercase()))
    {
        return parse_wire_payload_value(v);
    }
    None
}

/// Attach the consensus `set_shape` detector head to an explicit adapter that lacks one.
///
/// Set-shape detection is a property of the *intent*, not of the caller model, so it must remain
/// available when a per-model adapter (including identity payloads) is selected explicitly.
/// Without this merge, every explicit-model call would silently lose the detector.
fn with_consensus_set_shape(
    mut adapter: VerifiedReflexAdapter,
    artifact_cal: Option<&serde_json::Value>,
) -> VerifiedReflexAdapter {
    if adapter.set_shape.is_none()
        && let Some(cons) = resolve_artifact_consensus_adapter(artifact_cal)
        && cons.set_shape.is_some()
    {
        // Preserve the explicit adapter's OOD domain; only borrow the detector head.
        // If the explicit adapter has no centroids, adopt the consensus domain so the
        // head's OOD gate still applies.
        if adapter.centroids.is_empty() {
            adapter.centroids = cons.centroids.clone();
            adapter.nn_floor = cons.nn_floor;
        }
        adapter.set_shape = cons.set_shape;
    }
    adapter
}

pub fn resolve_artifact_consensus_adapter(
    artifact_cal: Option<&serde_json::Value>,
) -> Option<VerifiedReflexAdapter> {
    if std::env::var("REFLEX_DEFAULT_ADAPTER").as_deref() == Ok("none") {
        return None;
    }
    let cal = artifact_cal?;
    let cs = cal.get("consensus_shift")?;
    parse_wire_payload_value(cs)
}

pub fn resolve_inbound_reflex_adapter(
    env_token: Option<&str>,
    env_preset: Option<&str>,
    input_adapter: Option<&str>,
    secret: &str,
    active_kid: &str,
) -> ResolvedInboundAdapter {
    resolve_inbound_reflex_adapter_with_artifact(
        None,
        None,
        env_token,
        env_preset,
        input_adapter,
        secret,
        active_kid,
    )
}

pub fn resolve_inbound_reflex_adapter_with_artifact(
    artifact_cal: Option<&serde_json::Value>,
    caller_model: Option<&str>,
    env_token: Option<&str>,
    env_preset: Option<&str>,
    input_adapter: Option<&str>,
    secret: &str,
    active_kid: &str,
) -> ResolvedInboundAdapter {
    let expected_fp = CURRENT_ENCODER_FINGERPRINT;
    let candidate = env_token
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| input_adapter.map(str::trim).filter(|s| !s.is_empty()));

    if let Some(cand) = candidate {
        if cand.starts_with("rxa1.") {
            return match verify_reflex_adapter_token_for_fingerprint(
                cand,
                secret,
                active_kid,
                expected_fp,
            ) {
                VerifyAdapterOutcome::Ok(ad) => ResolvedInboundAdapter {
                    adapter: Some(with_consensus_set_shape(*ad, artifact_cal)),
                    explicit: true,
                    stale: false,
                    warning: None,
                },
                VerifyAdapterOutcome::Invalid { stale, reason } => ResolvedInboundAdapter {
                    adapter: resolve_artifact_consensus_adapter(artifact_cal),
                    explicit: false,
                    stale,
                    warning: Some(format!(
                        "Ignored X-YDC-Adapter ({reason}); fell back to universal base heads."
                    )),
                },
            };
        }
        if let Some(by_art) = resolve_artifact_model_adapter(artifact_cal, cand)
            .or_else(|| resolve_builtin_preset(cand))
        {
            return ResolvedInboundAdapter {
                adapter: Some(with_consensus_set_shape(by_art, artifact_cal)),
                explicit: true,
                stale: false,
                warning: None,
            };
        }
        return ResolvedInboundAdapter {
            adapter: resolve_artifact_consensus_adapter(artifact_cal),
            explicit: false,
            stale: false,
            warning: Some(format!(
                "Unknown adapter preset '{cand}'; fell back to universal base heads."
            )),
        };
    }

    let model_or_preset = env_preset
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| caller_model.map(str::trim).filter(|s| !s.is_empty()));
    if let Some(preset_str) = model_or_preset {
        if let Some(by_preset) = resolve_artifact_model_adapter(artifact_cal, preset_str)
            .or_else(|| resolve_builtin_preset(preset_str))
        {
            return ResolvedInboundAdapter {
                adapter: Some(with_consensus_set_shape(by_preset, artifact_cal)),
                explicit: true,
                stale: false,
                warning: None,
            };
        }
        if caller_model.is_none() {
            return ResolvedInboundAdapter {
                adapter: resolve_artifact_consensus_adapter(artifact_cal),
                explicit: false,
                stale: false,
                warning: Some(format!(
                    "Unknown X-YDC-Adapter-Preset '{preset_str}'; fell back to universal base heads."
                )),
            };
        }
    }

    ResolvedInboundAdapter {
        adapter: resolve_artifact_consensus_adapter(artifact_cal),
        explicit: false,
        stale: false,
        warning: None,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterResourceDescriptor {
    pub uri: String,
    pub name: String,
    pub title: String,
    pub description: String,
    pub mime_type: &'static str,
}

pub fn list_reflex_adapter_resources() -> Vec<AdapterResourceDescriptor> {
    let mut out = Vec::with_capacity(1 + MODEL_CATALOG.len());
    out.push(AdapterResourceDescriptor {
        uri: "reflex://adapters/catalog".to_string(),
        name: "reflex-adapters-catalog".to_string(),
        title: "Reflex Per-Model Adapter Catalog".to_string(),
        description: "Index of pre-calibrated ~3-5 KB stateless ZDR adapters for Reflex callers."
            .to_string(),
        mime_type: "application/json",
    });
    for p in MODEL_CATALOG {
        out.push(AdapterResourceDescriptor {
            uri: format!("reflex://adapters/model/{}", p.slug),
            name: format!("reflex-adapter-{}", p.slug),
            title: format!("Reflex Adapter — {}", p.display_name),
            description: p.summary.to_string(),
            mime_type: "application/json",
        });
    }
    out
}

pub fn read_reflex_adapter_resource(
    uri: &str,
    secret: &str,
    kid: &str,
) -> Option<(String, &'static str, String)> {
    read_reflex_adapter_resource_with_artifact(None, uri, secret, kid)
}

pub fn read_reflex_adapter_resource_with_artifact(
    artifact_cal: Option<&serde_json::Value>,
    uri: &str,
    secret: &str,
    kid: &str,
) -> Option<(String, &'static str, String)> {
    let active_fp = CURRENT_ENCODER_FINGERPRINT;
    if artifact_cal.is_some_and(|cal| {
        cal["encoder_fingerprint"] != active_fp
            || cal["model_adapters"]
                .as_object()
                .is_some_and(|m| m.values().any(|w| w["encoder_fingerprint"] != active_fp))
    }) {
        return None;
    }
    let art_models = artifact_cal
        .and_then(|c| c.get("model_adapters"))
        .and_then(serde_json::Value::as_object);

    if uri == "reflex://adapters/catalog" {
        let cal_version = artifact_cal
            .and_then(|c| c.get("version"))
            .and_then(serde_json::Value::as_str);
        let models: Vec<serde_json::Value> = MODEL_CATALOG
            .iter()
            .map(|p| {
                let mut w = art_models
                    .and_then(|m| m.get(p.slug))
                    .and_then(|v| {
                        serde_json::from_value::<ReflexAdapterWirePayload>(v.clone()).ok()
                    })
                    .unwrap_or_else(|| preset_to_wire(p, kid));
                w.kid = kid.to_string();
                w.encoder_fingerprint = active_fp.to_string();
                let is_identity = w.worth_reading.is_none()
                    && w.extract_relevance.is_none()
                    && w.next_step_stop.is_none()
                    && w.policy.is_none();
                json!({
                    "slug": p.slug,
                    "uri": format!("reflex://adapters/model/{}", p.slug),
                    "display_name": p.display_name,
                    "aliases": p.aliases,
                    "summary": p.summary,
                    "identity": is_identity,
                    "policy": w.policy,
                })
            })
            .collect();
        let body = serde_json::to_string_pretty(&json!({
            "calibration_version": cal_version,
            "encoder_fingerprint": active_fp,
            "kid": kid,
            "usage": {
                "preset_header": "X-YDC-Adapter-Preset: <slug>",
                "signed_token_header": "X-YDC-Adapter: <adapter_token>",
            },
            "models": models,
        }))
        .ok()?;
        return Some((uri.to_string(), "application/json", body));
    }

    let slug = uri.strip_prefix("reflex://adapters/model/")?.trim();
    if slug.eq_ignore_ascii_case("identity") {
        let wire = make_identity_wire("identity", active_fp, kid);
        let token = sign_reflex_adapter_token(&wire, secret).ok()?;
        let body = serde_json::to_string_pretty(&json!({
            "uri": "reflex://adapters/model/identity",
            "slug": "identity",
            "display_name": "Identity (Unshifted Default Reflex Heads)",
            "aliases": ["identity"],
            "summary": "Pure pass-through to the default D0 Reflex decision heads and harness (zero probability shift, zero policy overrides; default for unknown models).",
            "identity": true,
            "encoder_fingerprint": active_fp,
            "kid": kid,
            "byte_length": token.len(),
            "policy": serde_json::Value::Null,
            "adapter_token": token,
            "mcp_headers_example": {
                "X-YDC-Adapter": token,
                "X-YDC-Adapter-Preset": "identity",
            }
        }))
        .ok()?;
        return Some((
            "reflex://adapters/model/identity".to_string(),
            "application/json",
            body,
        ));
    }
    let p = find_preset(slug);
    let canonical_slug = p.map_or(slug, |pr| pr.slug);
    let mut wire = art_models
        .and_then(|m| m.get(canonical_slug))
        .and_then(|v| serde_json::from_value::<ReflexAdapterWirePayload>(v.clone()).ok())
        .or_else(|| p.map(|pr| preset_to_wire(pr, kid)))?;
    wire.kid = kid.to_string();
    wire.encoder_fingerprint = active_fp.to_string();
    let is_identity = wire.worth_reading.is_none()
        && wire.extract_relevance.is_none()
        && wire.next_step_stop.is_none()
        && wire.policy.is_none();
    let token = sign_reflex_adapter_token(&wire, secret).ok()?;
    let canonical_uri = format!("reflex://adapters/model/{canonical_slug}");
    let body = serde_json::to_string_pretty(&json!({
        "uri": canonical_uri,
        "slug": canonical_slug,
        "display_name": p.map_or(canonical_slug, |pr| pr.display_name),
        "aliases": p.map_or(&[][..], |pr| pr.aliases),
        "summary": p.map_or("Artifact-calibrated model adapter", |pr| pr.summary),
        "identity": is_identity,
        "encoder_fingerprint": active_fp,
        "kid": kid,
        "byte_length": token.len(),
        "policy": wire.policy,
        "adapter_token": token,
        "mcp_headers_example": {
            "X-YDC-Adapter": token,
            "X-YDC-Adapter-Preset": canonical_slug,
        }
    }))
    .ok()?;
    Some((canonical_uri, "application/json", body))
}

#[derive(Debug, Clone)]
pub struct EncodedCalibrationCase {
    pub z: Vec<f32>,
    pub p_base: f64,
    pub outcome: bool,
    pub weight: f64,
    pub group_id: Option<String>,
}

fn dot768_f64(a: &[f64], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .take(STATE_DIM)
        .map(|(&x, &y)| x * (y as f64))
        .sum()
}

fn fit_directional_logistic_residual(train: &[&EncodedCalibrationCase]) -> Vec<f32> {
    let mut w = vec![0.0f32; STATE_DIM];
    let n = train.len().max(1) as f64;
    let lambda_b = 1.5f64;
    let base_logits: Vec<f64> = train
        .iter()
        .map(|c| {
            let p = c.p_base.clamp(1e-5, 1.0 - 1e-5);
            (p / (1.0 - p)).ln()
        })
        .collect();

    let mut z_bar = vec![0.0f32; STATE_DIM];
    let mut wt_sum = 0.0f64;
    for c in train {
        let wt = c.weight.clamp(0.1, 5.0);
        wt_sum += wt;
        for (zb, &zv) in z_bar.iter_mut().zip(&c.z) {
            *zb += (wt * (zv as f64)) as f32;
        }
    }
    if wt_sum > 0.0 {
        for zb in &mut z_bar {
            *zb = ((*zb as f64) / wt_sum) as f32;
        }
    }
    let z_bar_sq = dot768(&z_bar, &z_bar);
    let perp_var = (1.0 - z_bar_sq).clamp(0.08, 1.0);
    let lambda_w_eff = 4.5 * perp_var;

    // 1. Fit intercept-only null baseline `null_b` (`w = 0`) to absorb class-imbalance / pass-rate base rate
    let mut null_b = 0.0f64;
    let mut lr0 = 0.35f64;
    for _ in 0..40 {
        let mut gb = 0.0f64;
        for (i, c) in train.iter().enumerate() {
            let wt = c.weight.clamp(0.1, 5.0);
            let lin = (base_logits[i] + null_b).clamp(-12.0, 12.0);
            let pred = 1.0 / (1.0 + (-lin).exp());
            let y = if c.outcome { 1.0 } else { 0.0 };
            gb += (pred - y) * wt;
        }
        gb = gb / n + (lambda_b / n) * null_b;
        null_b = (null_b - lr0 * gb).clamp(-2.5, 2.5);
        lr0 *= 0.96;
    }

    // 2. Fit zero-mean directional vector `w` (`w^T z_bar == 0`) jointly with nuisance intercept `nuis_b`
    let mut nuis_b = null_b;
    let mut lr = 0.40f64;
    let lr_w_scale = 1.0 / perp_var;
    for _ in 0..55 {
        let mut grad_w = vec![0.0f64; STATE_DIM];
        let mut grad_b = 0.0f64;
        for (i, c) in train.iter().enumerate() {
            let wt = c.weight.clamp(0.1, 5.0);
            let lin = (base_logits[i] + nuis_b + dot768(&w, &c.z)).clamp(-12.0, 12.0);
            let pred = 1.0 / (1.0 + (-lin).exp());
            let y = if c.outcome { 1.0 } else { 0.0 };
            let diff = (pred - y) * wt;
            grad_b += diff;
            for (j, gw) in grad_w.iter_mut().enumerate() {
                *gw += diff * (c.z[j] as f64);
            }
        }
        grad_b = grad_b / n + (lambda_b / n) * nuis_b;
        nuis_b = (nuis_b - lr * grad_b).clamp(-2.5, 2.5);
        if z_bar_sq > 1e-8 {
            let g_proj = dot768_f64(&grad_w, &z_bar) / z_bar_sq;
            for (gj, &zb) in grad_w.iter_mut().zip(&z_bar) {
                *gj -= g_proj * (zb as f64);
            }
        }
        let step_w = lr * lr_w_scale;
        for j in 0..STATE_DIM {
            let g = grad_w[j] / n + (lambda_w_eff / n) * (w[j] as f64);
            w[j] = ((w[j] as f64) - step_w * g) as f32;
        }
        if z_bar_sq > 1e-8 {
            let proj = (dot768(&w, &z_bar) / z_bar_sq) as f32;
            for (wj, &zb) in w.iter_mut().zip(&z_bar) {
                *wj -= proj * zb;
            }
        }
        lr *= 0.965;
    }
    clamp_vec_norm(w, 0.90)
}

fn wilson_lower_bound_95(wins: usize, total: usize) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let n = total as f64;
    let z = 1.6448536f64;
    let phat = (wins as f64) / n;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = phat + z2 / (2.0 * n);
    let rad = z * ((phat * (1.0 - phat) + z2 / (4.0 * n)) / n).sqrt();
    ((center - rad) / denom).max(0.0)
}

fn assign_group_stratified_folds(
    cases: &[EncodedCalibrationCase],
    pos_idx: &[usize],
    neg_idx: &[usize],
) -> Vec<usize> {
    let n = cases.len();
    let mut by_group: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, c) in cases.iter().enumerate() {
        if let Some(g) = c.group_id.as_deref().filter(|s| !s.is_empty()) {
            by_group.entry(g).or_default().push(i);
        }
    }
    if by_group.len() >= 10 {
        let mut pos_groups: Vec<(&str, Vec<usize>)> = Vec::new();
        let mut neg_groups: Vec<(&str, Vec<usize>)> = Vec::new();
        for (g, idxs) in by_group {
            let p_cnt = idxs.iter().filter(|&&ii| cases[ii].outcome).count();
            if p_cnt * 2 >= idxs.len() {
                pos_groups.push((g, idxs));
            } else {
                neg_groups.push((g, idxs));
            }
        }
        pos_groups.sort_by(|a, b| a.0.cmp(b.0));
        neg_groups.sort_by(|a, b| a.0.cmp(b.0));
        if pos_groups.len() >= 5 || neg_groups.len() >= 5 {
            let mut fold_of = vec![0usize; n];
            for (r, (_, idxs)) in pos_groups.into_iter().enumerate() {
                for ii in idxs {
                    fold_of[ii] = r % 5;
                }
            }
            for (r, (_, idxs)) in neg_groups.into_iter().enumerate() {
                for ii in idxs {
                    fold_of[ii] = r % 5;
                }
            }
            return fold_of;
        }
    }
    let mut fold_of = vec![0usize; n];
    for (r, &i) in pos_idx.iter().enumerate() {
        fold_of[i] = r % 5;
    }
    for (r, &i) in neg_idx.iter().enumerate() {
        fold_of[i] = r % 5;
    }
    fold_of
}
