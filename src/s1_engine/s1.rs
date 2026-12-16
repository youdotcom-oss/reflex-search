//! System 1 RLCD projection heads (`ChoiceHead`, `NoulHead`, `ScoreHead`) + `/v1/systemone_batch` dispatcher.

use crate::s1_engine::model::{Model, StateEncoding};
use crate::s1_engine::simd::gemm_serial;
use crate::s1_engine::tensors::Tensors;
use anyhow::{Context, Result, anyhow, bail, ensure};
use memmap2::Mmap;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::{OnceLock, RwLock};

const MAX_GLOBAL_STATE_MEMO: usize = 1024;
const MAX_GLOBAL_PROMPT_MEMO: usize = 2048;

fn is_zdr_env() -> bool {
    matches!(
        std::env::var("REFLEX_ZDR").as_deref(),
        Ok("1" | "true" | "TRUE")
    ) || matches!(
        std::env::var("YDC_ZDR").as_deref(),
        Ok("1" | "true" | "TRUE")
    )
}

fn memoize_enabled() -> bool {
    if is_zdr_env() {
        return false;
    }
    std::env::var("S1_MEMOIZE_STATES").as_deref() == Ok("1")
}

fn global_state_memo() -> &'static RwLock<HashMap<(String, String), StateEncoding>> {
    static MEMO: OnceLock<RwLock<HashMap<(String, String), StateEncoding>>> = OnceLock::new();
    MEMO.get_or_init(|| RwLock::new(HashMap::new()))
}

fn global_prompt_memo() -> &'static RwLock<HashMap<String, Vec<f32>>> {
    static PMEMO: OnceLock<RwLock<HashMap<String, Vec<f32>>>> = OnceLock::new();
    PMEMO.get_or_init(|| RwLock::new(HashMap::new()))
}

const ABSTAIN_LABEL: &str = "none_of_the_above";
const LN_EPS: f32 = 1e-5;

struct Linear {
    out_dim: usize,
    in_dim: usize,
    w: Vec<f32>,
    b: Option<Vec<f32>>,
}

impl Linear {
    fn load(
        t: &Tensors<'_>,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        has_bias: bool,
    ) -> Result<Self> {
        let w = t.f32(&format!("{prefix}.weight"), &[out_dim, in_dim])?;
        let b = if has_bias {
            Some(t.f32(&format!("{prefix}.bias"), &[out_dim])?)
        } else {
            None
        };
        Ok(Self {
            out_dim,
            in_dim,
            w,
            b,
        })
    }

    fn forward_1(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_dim];
        gemm_serial(
            1,
            self.out_dim,
            self.in_dim,
            x,
            self.in_dim,
            &self.w,
            self.in_dim,
            &mut out,
            self.out_dim,
            false,
        );
        if let Some(b) = &self.b {
            for (o, &bi) in out.iter_mut().zip(b) {
                *o += bi;
            }
        }
        out
    }
}

struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNorm {
    fn load(t: &Tensors<'_>, prefix: &str, dim: usize) -> Result<Self> {
        Ok(Self {
            w: t.f32(&format!("{prefix}.weight"), &[dim])?,
            b: t.f32(&format!("{prefix}.bias"), &[dim])?,
        })
    }

    fn apply(&self, x: &mut [f32]) {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv_std = (var + LN_EPS).powf(-0.5);
        for i in 0..x.len() {
            x[i] = (x[i] - mean) * inv_std * self.w[i] + self.b[i];
        }
    }
}

thread_local! {static H83: std::cell::RefCell<Option<Vec<Vec<f32>>>>=const {std::cell::RefCell::new(None)};}
struct TwoLayerMlp {
    fc1: Linear,
    fc2: Linear,
}

impl TwoLayerMlp {
    fn load(
        t: &Tensors<'_>,
        prefix: &str,
        in_dim: usize,
        hid_dim: usize,
        out_dim: usize,
    ) -> Result<Self> {
        Ok(Self {
            fc1: Linear::load(t, &format!("{prefix}.0"), hid_dim, in_dim, true)?,
            fc2: Linear::load(t, &format!("{prefix}.3"), out_dim, hid_dim, true)?,
        })
    }

    fn forward_1(&self, x: &[f32]) -> Vec<f32> {
        let mut h = self.fc1.forward_1(x);
        for v in &mut h {
            *v = *v / (1.0 + (-*v).exp());
        }
        H83.with(|t| {
            if let Some(x) = t.borrow_mut().as_mut() {
                x.push(h.clone())
            }
        });
        self.fc2.forward_1(&h)
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn safe_attn_read(
    h_hat: &[f32],
    mask: &[bool],
    d: usize,
    proj_q: &[f32],
    attn_scale: f32,
) -> Vec<f32> {
    let t = mask.len();
    let any_valid = mask.iter().any(|&m| m);
    let scale = attn_scale.clamp(0.1, 30.0);
    let mut scores = vec![-1e4f32; t];
    for l in 0..t {
        if mask[l] || (!any_valid && l == 0) {
            let row = &h_hat[l * d..(l + 1) * d];
            scores[l] = dot(row, proj_q) * scale;
        }
    }
    let max_s = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_e = 0.0f32;
    for s in &mut scores {
        *s = (*s - max_s).exp();
        sum_e += *s;
    }
    let inv = 1.0 / sum_e.max(1e-12);
    let mut read = vec![0.0f32; d];
    for (l, &w_raw) in scores.iter().enumerate() {
        let w = w_raw * inv;
        let row = &h_hat[l * d..(l + 1) * d];
        for j in 0..d {
            read[j] += w * row[j];
        }
    }
    read
}

struct ChoiceHead {
    d: usize,
    mlp_query: TwoLayerMlp,
    wp_lin: Linear,
    wp_ln: LayerNorm,
    attn_scale: f32,
    ln: LayerNorm,
    mlp_pool: TwoLayerMlp,
    w_abstain: Vec<f32>,
    b_abstain: f32,
}

impl ChoiceHead {
    fn load(t: &Tensors<'_>, d: usize) -> Result<Self> {
        Ok(Self {
            d,
            mlp_query: TwoLayerMlp::load(t, "choice.mlp_query", 3 * d, d, d)?,
            wp_lin: Linear::load(t, "choice.w_p.0", d, d, false)?,
            wp_ln: LayerNorm::load(t, "choice.w_p.1", d)?,
            attn_scale: t.f32("choice.attn_scale", &[1])?[0],
            ln: LayerNorm::load(t, "choice.ln", 5 * d)?,
            mlp_pool: TwoLayerMlp::load(t, "choice.mlp_pool", 5 * d + 2, d, 1)?,
            w_abstain: t.f32("choice.w_abstain", &[d])?,
            b_abstain: t.f32("choice.b_abstain", &[1])?[0],
        })
    }

    fn forward_logits(
        &self,
        st: &StateEncoding,
        e_q: &[f32],
        c_cands: &[Vec<f32>],
        abstain_mask: &[bool],
    ) -> Vec<f32> {
        let d = self.d;
        let sqrt_d = (d as f32).sqrt();
        let margin = dot(&st.z, &self.w_abstain) + self.b_abstain;
        let mut logits = Vec::with_capacity(c_cands.len());

        for (k, c_k) in c_cands.iter().enumerate() {
            let mut q_in = Vec::with_capacity(3 * d);
            q_in.extend_from_slice(&st.z);
            q_in.extend_from_slice(e_q);
            q_in.extend_from_slice(c_k);

            let q_k = self.mlp_query.forward_1(&q_in);
            let mut proj_q = self.wp_lin.forward_1(&q_k);
            self.wp_ln.apply(&mut proj_q);

            let read_k = safe_attn_read(&st.h_hat, &st.mask, d, &proj_q, self.attn_scale);

            let mut cat5 = Vec::with_capacity(5 * d);
            cat5.extend_from_slice(&read_k);
            cat5.extend_from_slice(c_k);
            cat5.extend_from_slice(&st.z);
            cat5.extend_from_slice(e_q);
            for i in 0..d {
                cat5.push(sqrt_d * read_k[i] * c_k[i]);
            }
            self.ln.apply(&mut cat5);

            let cos_rc = dot(&read_k, c_k);
            let cos_zc = dot(&st.z, c_k);
            cat5.push(cos_rc);
            cat5.push(cos_zc);

            let mut u_k = self.mlp_pool.forward_1(&cat5)[0];
            if abstain_mask[k] {
                u_k += margin;
            }
            logits.push(u_k);
        }
        logits
    }
}

struct NoulHead {
    d: usize,
    wk_lin: Linear,
    wk_ln: LayerNorm,
    attn_scale: f32,
    ln: LayerNorm,
    mlp: TwoLayerMlp,
}

impl NoulHead {
    fn load(t: &Tensors<'_>, d: usize) -> Result<Self> {
        Self::load_prefixed(t, d, "noul")
    }

    fn load_prefixed(t: &Tensors<'_>, d: usize, p: &str) -> Result<Self> {
        Ok(Self {
            d,
            wk_lin: Linear::load(t, &format!("{p}.w_k.0"), d, d, false)?,
            wk_ln: LayerNorm::load(t, &format!("{p}.w_k.1"), d)?,
            attn_scale: t.f32(&format!("{p}.attn_scale"), &[1])?[0],
            ln: LayerNorm::load(t, &format!("{p}.ln"), 4 * d)?,
            mlp: TwoLayerMlp::load(t, &format!("{p}.mlp"), 4 * d, d, 1)?,
        })
    }

    fn forward_logit(&self, st: &StateEncoding, e_q: &[f32]) -> f32 {
        let d = self.d;
        let sqrt_d = (d as f32).sqrt();
        let mut proj_q = self.wk_lin.forward_1(e_q);
        self.wk_ln.apply(&mut proj_q);
        let read = safe_attn_read(&st.h_hat, &st.mask, d, &proj_q, self.attn_scale);

        let mut fused = Vec::with_capacity(4 * d);
        fused.extend_from_slice(&read);
        fused.extend_from_slice(&st.z);
        fused.extend_from_slice(e_q);
        for i in 0..d {
            fused.push(sqrt_d * read[i] * e_q[i]);
        }
        self.ln.apply(&mut fused);
        self.mlp.forward_1(&fused)[0]
    }
}

struct ScoreHead {
    d: usize,
    num_ranks: usize,
    wk_lin: Linear,
    wk_ln: LayerNorm,
    attn_scale: f32,
    ln: LayerNorm,
    mlp_pres: TwoLayerMlp,
    mlp_trunk: TwoLayerMlp,
    scale_proj: Linear,
    cutpoints: Vec<Vec<f32>>,
}

impl ScoreHead {
    fn load(t: &Tensors<'_>, d: usize, num_metrics: usize, num_ranks: usize) -> Result<Self> {
        Self::load_prefixed(t, d, num_metrics, num_ranks, "score")
    }

    fn load_prefixed(
        t: &Tensors<'_>,
        d: usize,
        num_metrics: usize,
        num_ranks: usize,
        p: &str,
    ) -> Result<Self> {
        let raw_c0 = t.f32(&format!("{p}.raw_c0"), &[num_metrics, 1])?;
        let raw_diffs = t.f32(&format!("{p}.raw_diffs"), &[num_metrics, num_ranks - 2])?;
        let mut cutpoints = Vec::with_capacity(num_metrics);
        for m in 0..num_metrics {
            let c0 = raw_c0[m];
            let mut cuts = vec![c0];
            let mut cur = c0;
            for j in 0..(num_ranks - 2) {
                cur += softplus(raw_diffs[m * (num_ranks - 2) + j]) + 1e-3;
                cuts.push(cur);
            }
            cutpoints.push(cuts);
        }
        Ok(Self {
            d,
            num_ranks,
            wk_lin: Linear::load(t, &format!("{p}.w_k.0"), d, d, false)?,
            wk_ln: LayerNorm::load(t, &format!("{p}.w_k.1"), d)?,
            attn_scale: t.f32(&format!("{p}.attn_scale"), &[1])?[0],
            ln: LayerNorm::load(t, &format!("{p}.ln"), 4 * d)?,
            mlp_pres: TwoLayerMlp::load(t, &format!("{p}.mlp_pres"), 4 * d, d, 1)?,
            mlp_trunk: TwoLayerMlp::load(t, &format!("{p}.mlp_trunk"), 4 * d, d, 1)?,
            scale_proj: Linear::load(t, &format!("{p}.scale_proj"), 1, 4 * d, true)?,
            cutpoints,
        })
    }

    fn forward(
        &self,
        st: &StateEncoding,
        e_q: &[f32],
        metric_id: usize,
        t_rank: f32,
        b_rank: &[f32],
    ) -> (f32, Vec<f32>) {
        self.forward_inner(st, e_q, metric_id, t_rank, b_rank, true)
    }

    fn forward_inner(
        &self,
        st: &StateEncoding,
        e_q: &[f32],
        metric_id: usize,
        t_rank: f32,
        b_rank: &[f32],
        presence: bool,
    ) -> (f32, Vec<f32>) {
        let (pres, raw) = self.forward_raw(st, e_q, metric_id, presence);
        (pres, Self::calibrate_rank(&raw, t_rank, b_rank))
    }

    fn forward_raw(
        &self,
        st: &StateEncoding,
        e_q: &[f32],
        metric_id: usize,
        presence: bool,
    ) -> (f32, Vec<f32>) {
        let d = self.d;
        let sqrt_d = (d as f32).sqrt();
        let mut proj_q = self.wk_lin.forward_1(e_q);
        self.wk_ln.apply(&mut proj_q);
        let read = safe_attn_read(&st.h_hat, &st.mask, d, &proj_q, self.attn_scale);

        let mut fused = Vec::with_capacity(4 * d);
        fused.extend_from_slice(&read);
        fused.extend_from_slice(&st.z);
        fused.extend_from_slice(e_q);
        for i in 0..d {
            fused.push(sqrt_d * read[i] * e_q[i]);
        }
        self.ln.apply(&mut fused);

        let logit_pres = if presence {
            self.mlp_pres.forward_1(&fused)[0]
        } else {
            0.0
        };
        let eta = self.mlp_trunk.forward_1(&fused)[0];
        let scale = softplus(self.scale_proj.forward_1(&fused)[0]).max(0.05);

        let cuts = &self.cutpoints[metric_id.min(self.cutpoints.len() - 1)];
        let cdf: Vec<f32> = cuts.iter().map(|&c| sigmoid((c - eta) / scale)).collect();

        let mut p_raw = Vec::with_capacity(self.num_ranks);
        for j in 0..self.num_ranks {
            let lo = if j == 0 { 0.0 } else { cdf[j - 1] };
            let hi = if j == self.num_ranks - 1 { 1.0 } else { cdf[j] };
            p_raw.push((hi - lo).max(1e-8));
        }
        let sum_raw: f32 = p_raw.iter().sum();
        for p in &mut p_raw {
            *p /= sum_raw;
        }

        (logit_pres, p_raw)
    }

    fn calibrate_rank(p_raw: &[f32], t_rank: f32, b_rank: &[f32]) -> Vec<f32> {
        let logits_cal: Vec<f32> = p_raw
            .iter()
            .enumerate()
            .map(|(j, &p)| (p.max(1e-8).ln() + b_rank.get(j).copied().unwrap_or(0.0)) / t_rank)
            .collect();
        let max_l = logits_cal.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut exps: Vec<f32> = logits_cal.iter().map(|&l| (l - max_l).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        for e in &mut exps {
            *e /= sum_e.max(1e-12);
        }
        exps
    }
}

fn normalize_probs_f64(values: &[f64]) -> Vec<f64> {
    let clamped: Vec<f64> = values.iter().map(|&v| v.max(0.0)).collect();
    let total: f64 = clamped.iter().sum();
    if total <= 0.0 {
        let n = clamped.len().max(1);
        return vec![1.0 / (n as f64); n];
    }
    let mut normed: Vec<f64> = clamped.into_iter().map(|v| v / total).collect();
    let best_i = normed
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let drift = 1.0 - normed.iter().sum::<f64>();
    normed[best_i] = (normed[best_i] + drift).max(0.0);
    normed
}

fn unwrap_state(raw_state: &Value) -> (String, String) {
    if let Some(obj) = raw_state.as_object() {
        if let (Some(dk), Some(txt)) = (
            obj.get("__s1_doc_kind").and_then(|v| v.as_str()),
            obj.get("text").and_then(|v| v.as_str()),
        ) {
            return (dk.to_string(), txt.to_string());
        }
        if obj.len() == 1 && obj.contains_key("query") {
            return (
                "search_query".to_string(),
                serde_json::to_string(raw_state).unwrap_or_default(),
            );
        }
        return (
            "search_results".to_string(),
            serde_json::to_string(raw_state).unwrap_or_default(),
        );
    }
    if let Some(s_raw) = raw_state.as_str() {
        let s = s_raw.trim();
        if s.starts_with('{') && s.contains("\"query\"") && !s.contains('\n') {
            return ("search_query".to_string(), s.to_string());
        }
        if s.starts_with("Intent:") && s.contains("\nReturn kind:") {
            return ("search_return".to_string(), s.to_string());
        }
        if s.starts_with("Intent:") && s.contains("\nMatched Window:") {
            return ("extracted_doc".to_string(), s.to_string());
        }
        if s.starts_with("Intent:")
            && s.contains("\nDifficulty:")
            && (s.contains("\nSearches executed:") || s.contains("\nTop fused returns"))
        {
            return ("fanout_summary".to_string(), s.to_string());
        }
        if s.starts_with("Intent:") && s.contains("\nSub-query:") {
            return ("query_intent".to_string(), s.to_string());
        }
        return ("search_page".to_string(), s_raw.to_string());
    }
    (
        "search_results".to_string(),
        serde_json::to_string(raw_state).unwrap_or_default(),
    )
}

#[path = "s1/cons_heads.rs"]
pub mod cons_heads;

pub struct S1Engine {
    cons: cons_heads::ConsHeads,
    model: Model,
    choice: ChoiceHead,
    noul: NoulHead,
    score: ScoreHead,
    query_texts: HashMap<String, String>,
    instr_to_qid: HashMap<String, String>,
    score_metrics: Vec<String>,
    cal: Value,
    artifact_cal: Value,
    heads_meta: Value,
    prompt_cache: RwLock<HashMap<String, Vec<f32>>>,
}

impl S1Engine {
    pub fn load(artifact_dir: &Path) -> Result<Self> {
        crate::weights::verify_artifact_dir(artifact_dir)?;
        ensure!(
            super::simd::weights_mode() == super::simd::Weights::Int8,
            "D0 requires INT8"
        );
        let heads_dir = artifact_dir;
        let heads_json_path = heads_dir.join("heads.json");
        let heads_st_path = heads_dir.join("heads.safetensors");
        ensure!(
            heads_json_path.is_file(),
            "missing heads.json in {}",
            heads_dir.display()
        );
        ensure!(
            heads_st_path.is_file(),
            "missing heads.safetensors in {}",
            heads_dir.display()
        );

        let heads_meta: Value = serde_json::from_slice(&std::fs::read(&heads_json_path)?)?;
        let heads_file = File::open(&heads_st_path)?;
        let heads_mmap = unsafe { Mmap::map(&heads_file)? };
        let ht = Tensors::parse(&heads_mmap)?;

        let d = heads_meta["d"].as_u64().unwrap_or(768) as usize;
        let num_score_metrics = heads_meta["num_score_metrics"].as_u64().unwrap_or(2) as usize;
        let num_ranks = heads_meta["num_ranks"].as_u64().unwrap_or(5) as usize;

        let model = Model::load_with_optional_lora(artifact_dir, Some(&ht), Some(&heads_meta))?;
        let choice = ChoiceHead::load(&ht, d)?;
        let noul = NoulHead::load(&ht, d)?;
        let score = ScoreHead::load(&ht, d, num_score_metrics, num_ranks)?;
        drop(ht);

        let mut query_texts = HashMap::new();
        let mut instr_to_qid = HashMap::new();
        if let Some(qt_obj) = heads_meta["query_texts"].as_object() {
            for (qid, v) in qt_obj {
                if let Some(fmt) = v.as_str() {
                    query_texts.insert(qid.clone(), fmt.to_string());
                    if let Some((_, raw_q)) = fmt.split_once("| query: ") {
                        instr_to_qid.insert(raw_q.trim().to_string(), qid.clone());
                    }
                }
            }
        }

        let score_metrics: Vec<String> = heads_meta["score_metrics"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let cal = heads_meta["calibration"].clone();
        let cal_json_path = heads_dir.join("calibration.json");
        let artifact_cal: Value = serde_json::from_slice(&std::fs::read(cal_json_path)?)?;
        let cons = cons_heads::ConsHeads::load(artifact_dir, d)?;
        let eng = Self {
            cons,
            model,
            choice,
            noul,
            score,
            query_texts,
            instr_to_qid,
            score_metrics,
            cal,
            artifact_cal,
            heads_meta,
            prompt_cache: RwLock::new(HashMap::new()),
        };

        let mut init_prompts: Vec<String> = eng.query_texts.values().cloned().collect();
        init_prompts.push(format!("title: candidate | text: {ABSTAIN_LABEL}"));
        eng.warm_prompts(&init_prompts);
        Ok(eng)
    }

    pub fn has_query(&self, qid: &str) -> bool {
        self.query_texts.contains_key(qid)
    }

    pub fn extract_meets_intent_floor(&self) -> Option<f64> {
        self.heads_meta
            .get("extract_meets_intent_floor")
            .and_then(Value::as_f64)
            .map(|v| v.clamp(0.30, 0.70))
    }

    pub fn artifact_calibration(&self) -> &Value {
        &self.artifact_cal
    }

    pub fn encode_states_z(&self, pairs: &[(String, String)]) -> Vec<Vec<f32>> {
        self.model
            .encode_states_batch(pairs)
            .into_iter()
            .map(|st| st.z)
            .collect()
    }

    pub fn encode_states_full(&self, pairs: &[(String, String)]) -> Vec<StateEncoding> {
        self.model.encode_states_batch(pairs)
    }

    pub fn embed_prompts_batch(&self, prompts: &[String]) -> Vec<Vec<f32>> {
        self.warm_prompts(prompts);
        prompts.iter().map(|p| self.get_prompt_vec(p)).collect()
    }

    fn warm_prompts(&self, prompts: &[String]) {
        let missing: Vec<String> = {
            let r = self.prompt_cache.read().unwrap();
            let mut m = Vec::new();
            for p in prompts {
                if !r.contains_key(p) && !m.contains(p) {
                    m.push(p.clone());
                }
            }
            m
        };
        if missing.is_empty() {
            return;
        }
        let use_memo = memoize_enabled();
        if use_memo {
            let gm = global_prompt_memo().read().unwrap();
            let mut w = self.prompt_cache.write().unwrap();
            if w.len() >= MAX_GLOBAL_PROMPT_MEMO {
                w.clear();
            }
            let mut still_missing = Vec::new();
            for p in missing {
                if let Some(v) = gm.get(&p) {
                    w.insert(p, v.clone());
                } else {
                    still_missing.push(p);
                }
            }
            drop(w);
            drop(gm);
            if still_missing.is_empty() {
                return;
            }
            let encoded: Vec<(String, Vec<f32>)> = still_missing
                .into_iter()
                .map(|p| {
                    let v = self.model.embed_prompt(&p);
                    (p, v)
                })
                .collect();
            let mut gw = global_prompt_memo().write().unwrap();
            if gw.len() + encoded.len() > MAX_GLOBAL_PROMPT_MEMO {
                gw.clear();
            }
            let mut w = self.prompt_cache.write().unwrap();
            if w.len() + encoded.len() > MAX_GLOBAL_PROMPT_MEMO {
                w.clear();
            }
            for (p, v) in encoded {
                gw.insert(p.clone(), v.clone());
                w.insert(p, v);
            }
            return;
        }
        let encoded: Vec<(String, Vec<f32>)> = missing
            .into_iter()
            .map(|p| {
                let v = self.model.embed_prompt(&p);
                (p, v)
            })
            .collect();
        let mut w = self.prompt_cache.write().unwrap();
        if w.len() > 2048 {
            w.clear();
        }
        for (p, v) in encoded {
            w.insert(p, v);
        }
    }

    fn get_prompt_vec(&self, prompt: &str) -> Vec<f32> {
        if let Some(v) = self.prompt_cache.read().unwrap().get(prompt) {
            return v.clone();
        }
        let v = self.model.embed_prompt(prompt);
        self.prompt_cache
            .write()
            .unwrap()
            .insert(prompt.to_string(), v.clone());
        v
    }

    fn match_qid(&self, q_key: &str, instr: &str, prefix: &str) -> Option<String> {
        let base_key = q_key.split_once("__").map_or(q_key, |(b, _)| b);
        if self.query_texts.contains_key(base_key) {
            return Some(base_key.to_string());
        }
        if self.query_texts.contains_key(q_key) {
            return Some(q_key.to_string());
        }
        let clean = instr.trim();
        if let Some(qid) = self.instr_to_qid.get(clean)
            && qid.starts_with(prefix)
        {
            return Some(qid.clone());
        }
        None
    }

    fn evaluate_questions(
        &self,
        model_name: &str,
        st: &StateEncoding,
        questions: &Map<String, Value>,
    ) -> Result<Value> {
        let mut answers = Map::new();

        for (q_key, q_spec_val) in questions {
            let q_spec = q_spec_val
                .as_object()
                .with_context(|| format!("Question '{q_key}' must be an object"))?;
            let q_type = q_spec.get("type").and_then(|v| v.as_str()).unwrap_or("");
            let instr = match q_spec.get("instructions") {
                Some(Value::String(s)) => s.clone(),
                Some(other) if !other.is_null() => serde_json::to_string(other).unwrap_or_default(),
                _ => String::new(),
            };

            if q_type == "boolean" || q_type == "noul" {
                let qid = self.match_qid(q_key, &instr, "noul_");
                let fmt_q = qid
                    .as_ref()
                    .and_then(|id| self.query_texts.get(id).cloned())
                    .unwrap_or_else(|| {
                        format!(
                            "task: fact checking | query: {}",
                            if instr.is_empty() { q_key } else { &instr }
                        )
                    });
                let eq = self.get_prompt_vec(&fmt_q);
                let cal_n = qid.as_ref().and_then(|id| self.cal.get("noul")?.get(id));
                let t_val = cal_n.and_then(|c| c.get("T")?.as_f64()).unwrap_or(1.0) as f32;
                let b_val = cal_n.and_then(|c| c.get("b")?.as_f64()).unwrap_or(0.0) as f32;

                let logit = self.noul.forward_logit(st, &eq);
                let p_yes = sigmoid((logit + b_val) / t_val) as f64;
                let ans_bool = p_yes >= 0.5;
                let conf = p_yes.max(1.0 - p_yes);
                answers.insert(
                    q_key.clone(),
                    json!({
                        "type": "noul",
                        "noul": p_yes,
                        "answer": ans_bool,
                        "probability": p_yes,
                        "confidence": conf,
                    }),
                );
            } else if q_type == "choice" {
                let criteria = q_spec
                    .get("criteria")
                    .and_then(|v| v.as_object())
                    .with_context(|| format!("Choice '{q_key}' requires non-empty criteria"))?;
                ensure!(
                    !criteria.is_empty(),
                    "Choice '{q_key}' requires non-empty criteria"
                );

                let mut opt_keys = Vec::with_capacity(criteria.len());
                let mut cand_prompts = Vec::with_capacity(criteria.len());
                let mut abstain_mask = Vec::with_capacity(criteria.len());
                for (ok, desc_val) in criteria {
                    opt_keys.push(ok.clone());
                    if ok == ABSTAIN_LABEL {
                        abstain_mask.push(true);
                        cand_prompts.push(format!("title: candidate | text: {ABSTAIN_LABEL}"));
                    } else {
                        abstain_mask.push(false);
                        let desc = desc_val
                            .as_str()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .unwrap_or(ok.as_str());
                        cand_prompts.push(format!("title: candidate | text: {desc}"));
                    }
                }

                let qid = self.match_qid(q_key, &instr, "choice_");
                let fmt_q = qid
                    .as_ref()
                    .and_then(|id| self.query_texts.get(id).cloned())
                    .unwrap_or_else(|| {
                        format!(
                            "task: classification | query: {}",
                            if instr.is_empty() { q_key } else { &instr }
                        )
                    });
                let eq = self.get_prompt_vec(&fmt_q);
                self.warm_prompts(&cand_prompts);
                let c_vecs: Vec<Vec<f32>> = cand_prompts
                    .iter()
                    .map(|p| self.get_prompt_vec(p))
                    .collect();

                let cal_c = qid.as_ref().and_then(|id| self.cal.get("choice")?.get(id));
                let (t_c, b_abs) = match cal_c {
                    Some(Value::Object(m)) => (
                        m.get("T").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                        m.get("b_abstain").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                    ),
                    Some(Value::Number(n)) => (n.as_f64().unwrap_or(1.0) as f32, 0.0),
                    _ => (1.0, 0.0),
                };

                let u_k = self.choice.forward_logits(st, &eq, &c_vecs, &abstain_mask);
                let scaled: Vec<f64> = u_k
                    .iter()
                    .enumerate()
                    .map(|(i, &u)| ((u + if abstain_mask[i] { b_abs } else { 0.0 }) / t_c) as f64)
                    .collect();
                let max_u = scaled.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scaled.iter().map(|&u| (u - max_u).exp()).collect();
                let probs = normalize_probs_f64(&exps);

                let best_idx = probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                let mut prob_map = Map::new();
                for (k, &p) in opt_keys.iter().zip(&probs) {
                    prob_map.insert(k.clone(), json!(p));
                }
                answers.insert(
                    q_key.clone(),
                    json!({
                        "type": "choice",
                        "choice": opt_keys[best_idx],
                        "probabilities": prob_map,
                        "confidence": probs[best_idx],
                    }),
                );
            } else if q_type == "score" {
                let criteria: Vec<String> = q_spec
                    .get("criteria")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .map(|x| x.as_str().unwrap_or_default().to_string())
                            .collect()
                    })
                    .filter(|v: &Vec<String>| !v.is_empty())
                    .unwrap_or_else(|| {
                        vec!["Poor", "Weak", "Fair", "Good", "Excellent"]
                            .into_iter()
                            .map(String::from)
                            .collect()
                    });
                let n_levels = criteria.len();

                let qid = self.match_qid(q_key, &instr, "score_");
                let m_id = qid
                    .as_ref()
                    .and_then(|id| self.score_metrics.iter().position(|m| m == id))
                    .unwrap_or(0);
                let fmt_q = qid
                    .as_ref()
                    .and_then(|id| self.query_texts.get(id).cloned())
                    .unwrap_or_else(|| {
                        format!(
                            "task: classification | query: {}",
                            if instr.is_empty() { q_key } else { &instr }
                        )
                    });
                let eq = self.get_prompt_vec(&fmt_q);

                let cal_s = qid.as_ref().and_then(|id| self.cal.get("score")?.get(id));
                let t_pres = cal_s.and_then(|c| c.get("T_pres")?.as_f64()).unwrap_or(1.0) as f32;
                let b_pres = cal_s.and_then(|c| c.get("b_pres")?.as_f64()).unwrap_or(0.0) as f32;
                let t_rank = cal_s.and_then(|c| c.get("T_rank")?.as_f64()).unwrap_or(1.0) as f32;
                let b_rank: Vec<f32> = cal_s
                    .and_then(|c| c.get("b_rank")?.as_array())
                    .map(|arr| {
                        arr.iter()
                            .map(|x| x.as_f64().unwrap_or(0.0) as f32)
                            .collect()
                    })
                    .unwrap_or_else(|| vec![0.0; 5]);

                let (logit_pres, p5) = self.score.forward(st, &eq, m_id, t_rank, &b_rank);
                let p_pres = sigmoid((logit_pres + b_pres) / t_pres) as f64;
                let p5_f64: Vec<f64> = p5.into_iter().map(|x| x as f64).collect();

                let level_probs = if n_levels == 1 {
                    vec![1.0]
                } else if n_levels == 5 {
                    normalize_probs_f64(&p5_f64)
                } else {
                    let mut bins = vec![0.0f64; n_levels];
                    for (r5_i, &mass) in p5_f64.iter().enumerate() {
                        let pos = ((r5_i as f64) / 4.0) * ((n_levels - 1) as f64);
                        let lo = pos as usize;
                        let hi = (lo + 1).min(n_levels - 1);
                        let frac = pos - (lo as f64);
                        bins[lo] += mass * (1.0 - frac);
                        bins[hi] += mass * frac;
                    }
                    normalize_probs_f64(&bins)
                };

                let mut prob_map = Map::new();
                let mut legend = Map::new();
                let mut weighted_score = 0.0f64;
                let mut max_lp = 0.0f64;
                for (i, &lp) in level_probs.iter().enumerate() {
                    prob_map.insert(i.to_string(), json!(lp));
                    legend.insert(i.to_string(), json!(criteria[i]));
                    weighted_score += (i as f64) * lp;
                    if lp > max_lp {
                        max_lp = lp;
                    }
                }
                answers.insert(
                    q_key.clone(),
                    json!({
                        "type": "score",
                        "score": weighted_score,
                        "probabilities": prob_map,
                        "confidence": p_pres * max_lp,
                        "legend": legend,
                    }),
                );
            } else if q_type == "state_z" {
                answers.insert(
                    q_key.clone(),
                    json!({
                        "type": "state_z",
                        "z": st.z,
                    }),
                );
            } else {
                bail!("Unsupported question type '{q_type}' for '{q_key}'");
            }
        }

        Ok(json!({
            "model": model_name,
            "answers": answers,
            "usage": { "input_tokens": st.seq_len, "output_tokens": 0 },
        }))
    }

    pub fn decide_batch_items(&self, items: &[Value]) -> Result<Vec<Value>> {
        ensure!(
            !items.is_empty() && items.len() <= 64,
            "'items' must be a non-empty array of <= 64 requests"
        );

        let mut unwrapped: Vec<(String, (String, String), &Map<String, Value>)> =
            Vec::with_capacity(items.len());
        let mut cand_prompts: Vec<String> = Vec::new();
        let mut unique_pairs: Vec<(String, String)> = Vec::new();

        for (idx, it) in items.iter().enumerate() {
            let obj = it
                .as_object()
                .with_context(|| format!("items[{idx}] must be an object"))?;
            let model_name = obj
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or("reflex-search-0.5.0")
                .to_string();
            let pair = unwrap_state(obj.get("state").unwrap_or(&Value::Null));
            if !unique_pairs.contains(&pair) {
                unique_pairs.push(pair.clone());
            }
            let qs = obj
                .get("questions")
                .and_then(|v| v.as_object())
                .with_context(|| format!("items[{idx}].questions must be an object"))?;

            for q_spec in qs.values() {
                let qt = q_spec.get("type").and_then(|v| v.as_str());
                if qt == Some("choice")
                    && let Some(crit) = q_spec.get("criteria").and_then(|v| v.as_object())
                {
                    for (ok, desc_val) in crit {
                        if ok == ABSTAIN_LABEL {
                            cand_prompts.push(format!("title: candidate | text: {ABSTAIN_LABEL}"));
                        } else if let Some(d) =
                            desc_val.as_str().map(str::trim).filter(|s| !s.is_empty())
                        {
                            cand_prompts.push(format!("title: candidate | text: {d}"));
                        }
                    }
                }
            }
            unwrapped.push((model_name, pair, qs));
        }

        let state_map: HashMap<(String, String), StateEncoding> = if memoize_enabled() {
            let mut map = HashMap::with_capacity(unique_pairs.len());
            let mut missing_pairs = Vec::new();
            {
                let gm = global_state_memo().read().unwrap();
                for p in &unique_pairs {
                    if let Some(st) = gm.get(p) {
                        map.insert(p.clone(), st.clone());
                    } else {
                        missing_pairs.push(p.clone());
                    }
                }
            }
            if !missing_pairs.is_empty() {
                let enc = self.model.encode_states_batch(&missing_pairs);
                let mut gw = global_state_memo().write().unwrap();
                if gw.len() + missing_pairs.len() > MAX_GLOBAL_STATE_MEMO {
                    gw.clear();
                }
                for (p, st) in missing_pairs.into_iter().zip(enc) {
                    if gw.len() < MAX_GLOBAL_STATE_MEMO {
                        gw.insert(p.clone(), st.clone());
                    }
                    map.insert(p, st);
                }
            }
            map
        } else {
            let encoded_states = self.model.encode_states_batch(&unique_pairs);
            unique_pairs.into_iter().zip(encoded_states).collect()
        };

        if !cand_prompts.is_empty() {
            self.warm_prompts(&cand_prompts);
        }

        let mut out_items = Vec::with_capacity(unwrapped.len());
        for (m_name, pair, qs) in unwrapped {
            let st = state_map.get(&pair).expect("encoded state");
            out_items.push(self.evaluate_questions(&m_name, st, qs)?);
        }
        Ok(out_items)
    }

    pub(crate) fn d0_tokenize_with_ends(
        &self,
        prefix_chars: usize,
        text: &str,
    ) -> (Vec<u32>, Vec<bool>, Vec<usize>) {
        self.model.d0_tokenize_with_ends(prefix_chars, text)
    }

    pub(crate) fn d0_encode_piece(&self, text: &str) -> Vec<u32> {
        self.model.d0_encode_piece(text)
    }

    pub(crate) fn d0_bos_eos(&self) -> (u32, u32) {
        self.model.d0_bos_eos()
    }

    pub(crate) fn d0_prompt_vec(&self, qid: &str) -> Option<Vec<f32>> {
        self.query_texts.get(qid).map(|t| self.get_prompt_vec(t))
    }

    pub fn handle_systemone_batch(&self, req_bytes: &[u8]) -> Result<Vec<u8>> {
        let body: Value = serde_json::from_slice(req_bytes)?;
        let items = body
            .get("items")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("'items' must be an array"))?;
        let out_items = self.decide_batch_items(items)?;
        Ok(serde_json::to_vec(&json!({ "items": out_items }))?)
    }
}
