//! Reflex Search uses a single block-isolated pass and shared relevance and worth heads.

use super::*;
use crate::consolidated::{self, CalibrationContext};

pub(crate) struct ConsHeads {
    score: ScoreHead,
    worth: NoulHead,
}

impl ConsHeads {
    pub(crate) fn load(dir: &Path, d: usize) -> Result<Self> {
        let path = dir.join("cons_heads.safetensors");
        let file = File::open(&path).context("open cons_heads.safetensors")?;
        let mmap = unsafe { Mmap::map(&file)? };
        let t = Tensors::parse(&mmap)?;
        Ok(Self {
            score: ScoreHead::load_prefixed(&t, d, 1, 5, "cons.score")?,
            worth: NoulHead::load_prefixed(&t, d, "cons.worth")?,
        })
    }
}

/// `z` over a token mask, formed the way the encoder forms `z`.
fn mask_mean_z(enc: &StateEncoding, norms: &[f32], mask: &[bool]) -> Vec<f32> {
    let d = enc.z.len();
    let mut acc = vec![0.0f64; d];
    let mut n = 0usize;
    for (i, &m) in mask.iter().enumerate() {
        if m {
            let w = norms[i] as f64;
            for (a, x) in acc.iter_mut().zip(&enc.h_hat[i * d..(i + 1) * d]) {
                *a += w * *x as f64;
            }
            n += 1;
        }
    }
    let mut z: Vec<f32> = acc
        .into_iter()
        .map(|v| (v / n.max(1) as f64) as f32)
        .collect();
    crate::s1_engine::model::l2_normalize(&mut z);
    z
}

/// Scores and embeddings for the candidates in a captured search state.
pub(crate) struct ConsOutputs {
    pub rank: Vec<(Vec<f32>, f32)>,
    pub span_embeddings: Vec<Vec<f32>>,
}

impl S1Engine {
    pub(crate) fn consolidated_outputs(&self, ctx: &CalibrationContext) -> Result<ConsOutputs> {
        let heads = &self.cons;
        let n = ctx.candidates.len();
        let mut header = consolidated::header_text(&ctx.summary_text, n);
        header = consolidated::canonical_space(&header);
        let canonical: Vec<_> = ctx
            .candidates
            .iter()
            .map(|c| consolidated::canonical_space(&c.line))
            .collect();
        let lines: Vec<_> = canonical.iter().map(String::as_str).collect();
        let toks = consolidated::build_tokens(
            self,
            &header,
            &lines,
            consolidated::CONSOLIDATED_MAX_TOKENS,
        )
        .map_err(|e| anyhow::anyhow!(e))?;
        let (mut enc, norms) =
            self.model
                .consolidated_forward(&toks.ids, toks.content_mask.clone(), &toks.blocks);
        let t = enc.seq_len;
        let eq_score = self
            .ranking_prompt("score_return_relevance")
            .context("score prompt")?;
        let eq_worth = self
            .ranking_prompt("noul_hit_worth_reading")
            .context("worth prompt")?;
        let (h0, h1) = toks.header_span;
        let mut header_mask = vec![false; t];
        header_mask[h0..h1].copy_from_slice(&toks.content_mask[h0..h1]);
        let mut out = ConsOutputs {
            rank: Vec::with_capacity(n),
            span_embeddings: Vec::with_capacity(n),
        };
        for &(a, b) in &toks.spans {
            let mut m = header_mask.clone();
            m[a..b].copy_from_slice(&toks.content_mask[a..b]);
            enc.z = mask_mean_z(&enc, &norms, &m);
            enc.mask = m;
            out.span_embeddings.push(enc.z.clone());
            let enc = &enc;
            let (_, raw) = heads.score.forward_raw(enc, &eq_score, 0, false);
            let w = heads.worth.forward_logit(enc, &eq_worth);
            out.rank
                .push((ScoreHead::calibrate_rank(&raw, 1.0, &[0.; 5]), sigmoid(w)));
        }
        Ok(out)
    }

    pub(crate) fn consolidated_answers(
        &self,
        ctx: &CalibrationContext,
        items: &[Value],
    ) -> Result<Vec<Value>> {
        let n = ctx.candidates.len();
        ensure!(items.len() >= n + 2, "unexpected calibration item count");
        let out = self.consolidated_outputs(ctx)?;
        let mut res = Vec::with_capacity(items.len());
        res.push(Value::Null);
        let mut scores = HashMap::new();
        for (i, candidate) in ctx.candidates.iter().enumerate() {
            let (raw, w) = &out.rank[i];
            let p = normalize_probs_f64(&raw.iter().map(|&v| v as f64).collect::<Vec<_>>());
            let score: f64 = p.iter().enumerate().map(|(k, v)| k as f64 * v).sum();
            scores.insert(candidate.id.clone(), score);
            let pm: Map<String, Value> = p
                .iter()
                .enumerate()
                .map(|(k, v)| (k.to_string(), json!(v)))
                .collect();
            let mut answers =
                json!({"score_return_relevance":{"type":"score","score":score,"probabilities":pm}});
            let questions = &items[1 + i]["questions"];
            if questions.get("noul_hit_worth_reading").is_some() {
                answers["noul_hit_worth_reading"] =
                    json!({"type":"boolean","probability":*w as f64});
            }
            if questions["state_z"].is_object() {
                answers["span_embedding"] = json!({"z":out.span_embeddings[i]});
            }
            res.push(json!({"answers":answers}));
        }
        res[0] = crate::judge::derive_choice_from_relevance(&items[0], &scores);
        res.extend(self.decide_batch_items(&items[1 + n..])?);
        Ok(res)
    }
}
