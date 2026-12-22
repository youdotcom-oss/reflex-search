//! Text-only EmbeddingGemma 2 encoder (`google/embeddinggemma-2`) with optional toggleable Rank-r LoRA.

use crate::s1_engine::sched::Scheduler;
use crate::s1_engine::simd::{Packed, bf16_to_f32, gelu_mul, gemm_packed, gemm_serial, softmax};
use crate::s1_engine::tensors::{Tensors, f16_to_f32};
use crate::s1_engine::tokenizer::Tokenizer;
use anyhow::{Context, Result, anyhow, bail};
use memmap2::Mmap;
use rayon::prelude::*;
use serde_json::Value;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Per-stage System-1 forward-pass accounting, accumulated on the calling thread.
///
/// `encode_states_batch` and `embed_prompt` record here on the thread that invoked them (the
/// `spawn_blocking` worker running a plan or reduce stage), so a stage can `reset` before and
/// `take` after to obtain its own pass/token counts even under concurrent load. Cached states and
/// prompts skip the encoder, so they do not contribute passes — the counts reflect real CPU work.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct S1StageStats {
    /// Transformer forward passes over state texts (LoRA enabled).
    pub state_passes: usize,
    /// Transformer forward passes over prompt/candidate strings (LoRA disabled).
    pub prompt_passes: usize,
    /// Total tokens across state forward passes.
    pub state_tokens: usize,
    /// Total tokens across prompt forward passes.
    pub prompt_tokens: usize,
    /// Longest state sequence (tokens) in the stage.
    pub max_state_tokens: usize,
    /// Longest prompt sequence (tokens) in the stage.
    pub max_prompt_tokens: usize,
}

impl S1StageStats {
    /// Total transformer forward passes in the stage.
    pub fn total_passes(&self) -> usize {
        self.state_passes + self.prompt_passes
    }
    fn record_state(&mut self, tokens: usize) {
        self.state_passes += 1;
        self.state_tokens += tokens;
        self.max_state_tokens = self.max_state_tokens.max(tokens);
    }
    fn record_prompt(&mut self, tokens: usize) {
        self.prompt_passes += 1;
        self.prompt_tokens += tokens;
        self.max_prompt_tokens = self.max_prompt_tokens.max(tokens);
    }
}

thread_local! {
    static S1_STAGE_STATS: std::cell::RefCell<S1StageStats> =
        const { std::cell::RefCell::new(S1StageStats {
            state_passes: 0,
            prompt_passes: 0,
            state_tokens: 0,
            prompt_tokens: 0,
            max_state_tokens: 0,
            max_prompt_tokens: 0,
        }) };
}

/// Resets the calling thread's S1 stage accumulator (call before a plan/reduce stage).
pub fn reset_s1_stage_stats() {
    S1_STAGE_STATS.with(|s| *s.borrow_mut() = S1StageStats::default());
}

/// Returns and resets the calling thread's accumulated S1 stage stats (call after a stage).
pub fn take_s1_stage_stats() -> S1StageStats {
    S1_STAGE_STATS.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

fn record_state_pass(tokens: usize) {
    S1_STAGE_STATS.with(|s| s.borrow_mut().record_state(tokens));
}

fn record_prompt_pass(tokens: usize) {
    S1_STAGE_STATS.with(|s| s.borrow_mut().record_prompt(tokens));
}

pub const MAX_TOKENS: usize = 1024;

pub(crate) mod attention;

#[derive(Clone, Debug)]
pub struct LayerSpec {
    pub head_dim: usize,
    pub kv_heads: usize,
    pub full: bool,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub ple_dim: usize,
    pub embedding_dim: usize,
    pub vocab: usize,
    pub bos_token: u32,
    pub eos_token: u32,
    pub eps: f32,
    pub sliding_window: usize,
    pub rope_theta_sliding: f64,
    pub rope_theta_full: f64,
    pub layers: Vec<LayerSpec>,
}

impl Config {
    pub fn from_json(v: &Value) -> Result<Self> {
        let t = if v["text_config"].is_object() {
            &v["text_config"]
        } else {
            &v["backbone_config"]["text_config"]
        };
        let u = |k: &str| {
            t[k].as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| anyhow!("text_config.{k} missing"))
        };
        let types = t["layer_types"].as_array().context("layer_types")?;
        let (head_dim, kv_heads) = (u("head_dim")?, u("num_key_value_heads")?);
        let mut layers: Vec<LayerSpec> = types
            .iter()
            .map(|ty| LayerSpec {
                head_dim,
                kv_heads,
                full: ty.as_str() == Some("full_attention"),
            })
            .collect();
        if let Some(over) = t["per_layer_config"].as_object() {
            for (idx, o) in over {
                let l = &mut layers[idx.parse::<usize>()?];
                if let Some(h) = o["head_dim"].as_u64() {
                    l.head_dim = h as usize;
                }
                if let Some(h) = o["num_key_value_heads"].as_u64() {
                    l.kv_heads = h as usize;
                }
            }
        }
        if layers.len() != u("num_hidden_layers")? {
            bail!("layer_types does not match num_hidden_layers");
        }
        let rope = |ty: &str| {
            t["rope_parameters"][ty]["rope_theta"]
                .as_f64()
                .context("rope_theta")
        };
        Ok(Self {
            hidden: u("hidden_size")?,
            intermediate: u("intermediate_size")?,
            heads: u("num_attention_heads")?,
            ple_dim: u("hidden_size_per_layer_input")?,
            embedding_dim: u("embedding_dim")?,
            vocab: u("vocab_size")?,
            bos_token: u("bos_token_id")? as u32,
            eos_token: u("eos_token_id")? as u32,
            eps: t["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            sliding_window: u("sliding_window")?,
            rope_theta_sliding: rope("sliding_attention")?,
            rope_theta_full: rope("full_attention")?,
            layers,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Output {
    pub embedding: Vec<f32>,
    pub layer_means: Vec<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub struct StateEncoding {
    pub seq_len: usize,
    pub h_hat: Vec<f32>,
    pub mask: Vec<bool>,
    pub z: Vec<f32>,
}

pub struct Partial {
    t: usize,
    h: Vec<f32>,
    inputs: Vec<f32>,
    next: usize,
    pub layer_means: Vec<Vec<f32>>,
}

/// Low-rank adapter (`a` pre-multiplied by `alpha / r`): `y += (x @ a^T) @ b^T`.
pub(crate) struct LoraAdapter {
    r: usize,
    in_dim: usize,
    out_dim: usize,
    a_scaled: Vec<f32>,
    b: Vec<f32>,
}

impl LoraAdapter {
    fn try_load(
        ht: &Tensors<'_>,
        prefix: &str,
        r: usize,
        scale: f32,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Option<Self>> {
        let ka = format!("{prefix}.lora_a.weight");
        let kb = format!("{prefix}.lora_b.weight");
        if !ht.contains(&ka) || !ht.contains(&kb) {
            return Ok(None);
        }
        let mut a = ht.f32(&ka, &[r, in_dim])?;
        for v in &mut a {
            *v *= scale;
        }
        let b = ht.f32(&kb, &[out_dim, r])?;
        Ok(Some(Self {
            r,
            in_dim,
            out_dim,
            a_scaled: a,
            b,
        }))
    }

    #[inline]
    fn apply(&self, x: &[f32], y: &mut [f32], t: usize) {
        let mut tmp = vec![0.0f32; t * self.r];
        gemm_serial(
            t,
            self.r,
            self.in_dim,
            x,
            self.in_dim,
            &self.a_scaled,
            self.in_dim,
            &mut tmp,
            self.r,
            false,
        );
        gemm_serial(
            t,
            self.out_dim,
            self.r,
            &tmp,
            self.r,
            &self.b,
            self.r,
            y,
            self.out_dim,
            true,
        );
    }
}

struct Layer {
    spec: LayerSpec,
    input_ln: Vec<f32>,
    post_attn_ln: Vec<f32>,
    pre_ff_ln: Vec<f32>,
    post_ff_ln: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wq: Packed,
    wk: Packed,
    wv: Packed,
    wo: Packed,
    w_gate: Packed,
    w_up: Packed,
    w_down: Packed,
    wq_lora: Option<LoraAdapter>,
    wk_lora: Option<LoraAdapter>,
    wv_lora: Option<LoraAdapter>,
    wo_lora: Option<LoraAdapter>,
    w_gate_lora: Option<LoraAdapter>,
    w_up_lora: Option<LoraAdapter>,
    w_down_lora: Option<LoraAdapter>,
    ple_gate: Packed,
    ple_proj: Packed,
    ple_norm: Vec<f32>,
    scalar: f32,
}

pub struct Model {
    pub cfg: Config,
    mmap: Mmap,
    embed_offset: usize,
    embed_is_f16: bool,
    embed_scale: f32,
    ple_model_proj: Vec<Packed>,
    ple_proj_norm: Vec<f32>,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    out_proj: Vec<u16>,
    out_proj_lora: Option<LoraAdapter>,
    tokenizer: Tokenizer,
    sched: Scheduler,
    lora2: attention::SecondLora,
}

pub fn max_in_flight() -> usize {
    let threads = rayon::current_num_threads().max(1);
    std::env::var("EG2_MAX_IN_FLIGHT")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n: &usize| n > 0)
        .map_or(threads, |n| n.min(threads))
}

impl Model {
    pub(crate) fn load_with_optional_lora(
        model_dir: &Path,
        heads_tensors: Option<&Tensors<'_>>,
        heads_meta: Option<&Value>,
    ) -> Result<Self> {
        let cfg_json: Value = if model_dir.join("config.json").is_file() {
            serde_json::from_slice(&std::fs::read(model_dir.join("config.json"))?)?
        } else if let Some(hm) = heads_meta {
            hm.clone()
        } else {
            serde_json::from_slice(&std::fs::read(model_dir.join("heads.json"))?)?
        };
        let cfg = Config::from_json(&cfg_json)?;
        let tokenizer = Tokenizer::load(&model_dir.join("tokenizer.json"), MAX_TOKENS)?;
        let file = File::open(model_dir.join("model.safetensors"))
            .with_context(|| format!("missing model.safetensors in {}", model_dir.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let t = Tensors::parse(&mmap)?;
        let (d, nl, pd) = (cfg.hidden, cfg.layers.len(), cfg.ple_dim);

        let (lora_r, lora_scale) = heads_meta
            .and_then(|hm| hm.get("lora"))
            .and_then(|l| {
                let r = l.get("r")?.as_u64()? as usize;
                let alpha = l.get("alpha").and_then(|a| a.as_f64()).unwrap_or(32.0) as f32;
                (r > 0).then_some((r, alpha / (r as f32)))
            })
            .unwrap_or((0, 0.0));

        let load_lora =
            |prefix: &str, out_dim: usize, in_dim: usize| -> Result<Option<LoraAdapter>> {
                match (heads_tensors, lora_r > 0) {
                    (Some(ht), true) => {
                        LoraAdapter::try_load(ht, prefix, lora_r, lora_scale, out_dim, in_dim)
                    }
                    _ => Ok(None),
                }
            };

        let layers = cfg
            .layers
            .iter()
            .enumerate()
            .map(|(i, spec)| -> Result<Layer> {
                let p = |n: &str| format!("language_model.layers.{i}.{n}.weight");
                let lp = |n: &str| format!("lora.language_model.layers.{i}.{n}");
                let (hd, qd, kvd) = (
                    spec.head_dim,
                    cfg.heads * spec.head_dim,
                    spec.kv_heads * spec.head_dim,
                );
                let scalar =
                    t.bf16_f32(&format!("language_model.layers.{i}.layer_scalar"), &[1])?[0];
                Ok(Layer {
                    spec: spec.clone(),
                    input_ln: t.bf16_f32(&p("input_layernorm"), &[d])?,
                    post_attn_ln: t.bf16_f32(&p("post_attention_layernorm"), &[d])?,
                    pre_ff_ln: t.bf16_f32(&p("pre_feedforward_layernorm"), &[d])?,
                    post_ff_ln: t.bf16_f32(&p("post_feedforward_layernorm"), &[d])?,
                    q_norm: t.bf16_f32(&p("self_attn.q_norm"), &[hd])?,
                    k_norm: t.bf16_f32(&p("self_attn.k_norm"), &[hd])?,
                    wq: t.packed(&p("self_attn.q_proj"), qd, d)?,
                    wk: t.packed(&p("self_attn.k_proj"), kvd, d)?,
                    wv: t.packed(&p("self_attn.v_proj"), kvd, d)?,
                    wo: t.packed(&p("self_attn.o_proj"), d, qd)?,
                    w_gate: t.packed(&p("mlp.gate_proj"), cfg.intermediate, d)?,
                    w_up: t.packed(&p("mlp.up_proj"), cfg.intermediate, d)?,
                    w_down: t.packed(&p("mlp.down_proj"), d, cfg.intermediate)?,
                    wq_lora: load_lora(&lp("self_attn.q_proj"), qd, d)?,
                    wk_lora: load_lora(&lp("self_attn.k_proj"), kvd, d)?,
                    wv_lora: load_lora(&lp("self_attn.v_proj"), kvd, d)?,
                    wo_lora: load_lora(&lp("self_attn.o_proj"), d, qd)?,
                    w_gate_lora: load_lora(&lp("mlp.gate_proj"), cfg.intermediate, d)?,
                    w_up_lora: load_lora(&lp("mlp.up_proj"), cfg.intermediate, d)?,
                    w_down_lora: load_lora(&lp("mlp.down_proj"), d, cfg.intermediate)?,
                    ple_gate: t.packed(&p("ple_block.per_layer_input_gate"), pd, d)?,
                    ple_proj: t.packed(&p("ple_block.per_layer_projection"), d, pd)?,
                    ple_norm: t.bf16_f32(&p("ple_block.post_per_layer_input_norm"), &[d])?,
                    scalar,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let (embed_offset, embed_is_f16) =
            t.embed_offset_and_f16("language_model.embed_tokens.weight", &[cfg.vocab, d])?;
        let ple_model_proj = t.packed_slices(
            "language_model.ple.per_layer_model_projection.weight",
            nl,
            pd,
            d,
        )?;
        let ple_proj_norm =
            t.bf16_f32("language_model.ple.per_layer_projection_norm.weight", &[pd])?;
        let final_norm = t.bf16_f32("language_model.norm.weight", &[d])?;
        let out_proj = t.bf16(
            "language_model.embedding_projection.weight",
            &[cfg.embedding_dim, d],
        )?;
        let out_proj_lora = load_lora(
            "lora.language_model.embedding_projection",
            cfg.embedding_dim,
            d,
        )?;
        drop(t);
        let lora2 = attention::SecondLora::load(model_dir, &cfg)?;

        Ok(Self {
            lora2,
            embed_scale: (d as f32).sqrt(),
            cfg,
            mmap,
            embed_offset,
            embed_is_f16,
            ple_model_proj,
            ple_proj_norm,
            layers,
            final_norm,
            out_proj,
            out_proj_lora,
            tokenizer,
            sched: Scheduler::new(),
        })
    }

    /// Encodes a prompt string with LoRA disabled (`0.0` drift against stock `EmbeddingGemma 2`).
    pub fn embed_prompt(&self, text: &str) -> Vec<f32> {
        let mut ids = self.tokenizer.encode(text);
        if ids.len() > 512 {
            ids.truncate(511);
            ids.push(self.cfg.eos_token);
        }
        record_prompt_pass(ids.len());
        self.forward(&ids).embedding
    }

    /// Encodes `(doc_kind, raw_text)` pairs concurrently with LoRA enabled, returning `(h_hat, mask, z)`.
    pub fn encode_states_batch(&self, pairs: &[(String, String)]) -> Vec<StateEncoding> {
        if pairs.is_empty() {
            return vec![];
        }
        let prepared: Vec<(Vec<u32>, Vec<bool>)> = pairs
            .par_iter()
            .map(|(doc_kind, raw_text)| {
                let prefix = format!("title: {doc_kind} | text: ");
                let full = format!("{prefix}{raw_text}");
                self.tokenizer
                    .encode_with_prefix_mask(prefix.chars().count(), &full)
            })
            .collect();

        for (ids, _) in &prepared {
            record_state_pass(ids.len());
        }

        if prepared.len() == 1 {
            let (ids, mask) = &prepared[0];
            let run = || self.forward_tokens_in_pool(ids, mask.clone(), true);
            return vec![match pool_for(ids.len()) {
                Some(pool) => pool.install(run),
                None => run(),
            }];
        }

        let run = || {
            run_bounded(
                prepared.len(),
                max_in_flight(),
                |i| prepared[i].0.len(),
                |i| self.forward_tokens_in_pool(&prepared[i].0, prepared[i].1.clone(), true),
            )
        };
        within_cpu_budget(run)
    }

    pub fn forward(&self, ids: &[u32]) -> Output {
        if rayon::current_thread_index().is_some() {
            return self.forward_in_pool(ids);
        }
        self.check_ids(ids);
        self.sched.run(self, &[ids]).pop().expect("one output")
    }

    fn check_ids(&self, ids: &[u32]) {
        assert!(!ids.is_empty(), "empty input");
        if let Some(id) = ids.iter().find(|&&id| id as usize >= self.cfg.vocab) {
            panic!("token id {id} out of range");
        }
    }

    pub(crate) fn forward_solo(&self, ids: &[u32]) -> Output {
        match pool_for(ids.len()) {
            Some(pool) => pool.install(|| self.forward_in_pool(ids)),
            None => self.forward_in_pool(ids),
        }
    }

    pub fn forward_in_pool(&self, ids: &[u32]) -> Output {
        let mut p = Partial {
            t: ids.len(),
            h: self.embed_ids(ids),
            inputs: vec![],
            next: 0,
            layer_means: Vec::with_capacity(self.cfg.layers.len()),
        };
        p.inputs = p.h.clone();
        self.run_layers(&mut p, self.cfg.layers.len(), false);
        let d = self.cfg.hidden;
        let mut h = p.h;
        rmsnorm_rows(&mut h, d, Some(&self.final_norm), self.cfg.eps);
        let pooled = mean_rows(&h, d);
        let mut embedding = vec![0.0f32; self.cfg.embedding_dim];
        gemm_serial(
            1,
            self.cfg.embedding_dim,
            d,
            &pooled,
            d,
            &self.out_proj,
            d,
            &mut embedding,
            self.cfg.embedding_dim,
            false,
        );
        l2_normalize(&mut embedding);
        Output {
            embedding,
            layer_means: p.layer_means,
        }
    }

    fn forward_tokens_in_pool(
        &self,
        ids: &[u32],
        mask: Vec<bool>,
        use_lora: bool,
    ) -> StateEncoding {
        let t = ids.len();
        let d = self.cfg.hidden;
        let out_d = self.cfg.embedding_dim;
        let h_init = self.embed_ids(ids);
        let mut p = Partial {
            t,
            inputs: h_init.clone(),
            h: h_init,
            next: 0,
            layer_means: Vec::new(),
        };
        self.run_layers(&mut p, self.cfg.layers.len(), use_lora);
        let mut h = p.h;
        rmsnorm_rows(&mut h, d, Some(&self.final_norm), self.cfg.eps);

        let mut proj = vec![0.0f32; t * out_d];
        gemm_serial(
            t,
            out_d,
            d,
            &h,
            d,
            &self.out_proj,
            d,
            &mut proj,
            out_d,
            false,
        );
        if use_lora && let Some(lora) = &self.out_proj_lora {
            lora.apply(&h, &mut proj, t);
        }

        // Match `export.py`: z = normalize(proj.mean(dim=0)), h_hat = normalize(proj, dim=-1)
        let mut z = mean_rows(&proj, out_d);
        l2_normalize(&mut z);
        proj.par_chunks_mut(out_d)
            .with_min_len(32)
            .for_each(l2_normalize);

        StateEncoding {
            seq_len: t,
            h_hat: proj,
            mask,
            z,
        }
    }

    fn embed_ids(&self, ids: &[u32]) -> Vec<f32> {
        let (cfg, d) = (&self.cfg, self.cfg.hidden);
        let mut h = vec![0.0f32; ids.len() * d];
        for (row, &id) in h.chunks_exact_mut(d).zip(ids) {
            assert!((id as usize) < cfg.vocab, "token id {id} out of range");
            let base = self.embed_offset + id as usize * d * 2;
            let src = &self.mmap[base..base + d * 2];
            if !self.embed_is_f16 {
                for (x, b) in row.iter_mut().zip(src.chunks_exact(2)) {
                    *x = bf16_to_f32(u16::from_le_bytes([b[0], b[1]])) * self.embed_scale;
                }
            } else {
                for (x, b) in row.iter_mut().zip(src.chunks_exact(2)) {
                    *x = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * self.embed_scale;
                }
            }
        }
        h
    }

    fn run_layers(&self, p: &mut Partial, end: usize, use_lora: bool) {
        let cfg = &self.cfg;
        let (t, d, pd) = (p.t, cfg.hidden, cfg.ple_dim);
        let mut ple = vec![0.0f32; t * pd];
        let s = (d as f32).powf(-0.5);
        let rope_s = &Rope::new(cfg.rope_theta_sliding, sliding_head_dim(cfg), t);
        let rope_f = &Rope::new(cfg.rope_theta_full, full_head_dim(cfg), t);
        for i in p.next..end {
            let layer = &self.layers[i];
            let rope = if layer.spec.full { rope_f } else { rope_s };
            let window = (!layer.spec.full).then_some(cfg.sliding_window);
            gemm_packed(t, &p.inputs, d, &self.ple_model_proj[i], &mut ple, pd);
            ple.par_chunks_mut(pd).with_min_len(64).for_each(|x| {
                x.iter_mut().for_each(|v| *v *= s);
                rmsnorm(x, Some(&self.ple_proj_norm), cfg.eps);
            });
            self.layer_forward(layer, &mut p.h, &ple, rope, window, t, use_lora);
        }
        p.next = end;
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_forward(
        &self,
        l: &Layer,
        h: &mut [f32],
        ple: &[f32],
        rope: &Rope,
        window: Option<usize>,
        t: usize,
        use_lora: bool,
    ) {
        let cfg = &self.cfg;
        let (d, eps, nh, hd, kvh) = (
            cfg.hidden,
            cfg.eps,
            cfg.heads,
            l.spec.head_dim,
            l.spec.kv_heads,
        );
        let (qd, kvd, inter, pd) = (nh * hd, kvh * hd, cfg.intermediate, cfg.ple_dim);

        let mut x = h.to_vec();
        rmsnorm_rows(&mut x, d, Some(&l.input_ln), eps);
        let mut q = vec![0.0f32; t * qd];
        let mut k = vec![0.0f32; t * kvd];
        let mut v = vec![0.0f32; t * kvd];
        gemm_packed(t, &x, d, &l.wq, &mut q, qd);
        gemm_packed(t, &x, d, &l.wk, &mut k, kvd);
        gemm_packed(t, &x, d, &l.wv, &mut v, kvd);
        if use_lora {
            if let Some(la) = &l.wq_lora {
                la.apply(&x, &mut q, t);
            }
            if let Some(la) = &l.wk_lora {
                la.apply(&x, &mut k, t);
            }
            if let Some(la) = &l.wv_lora {
                la.apply(&x, &mut v, t);
            }
        }

        q.par_chunks_mut(qd)
            .zip(k.par_chunks_mut(kvd))
            .zip(v.par_chunks_mut(kvd))
            .with_min_len(32)
            .enumerate()
            .for_each(|(pos, ((q, k), v))| {
                for head in q.chunks_exact_mut(hd) {
                    rmsnorm(head, Some(&l.q_norm), eps);
                    rope.apply(head, pos);
                }
                for head in k.chunks_exact_mut(hd) {
                    rmsnorm(head, Some(&l.k_norm), eps);
                    rope.apply(head, pos);
                }
                for head in v.chunks_exact_mut(hd) {
                    rmsnorm(head, None, eps);
                }
            });

        let attn = attention(&q, &k, &v, t, nh, kvh, hd, window);
        let mut o = vec![0.0f32; t * d];
        gemm_packed(t, &attn, qd, &l.wo, &mut o, d);
        if use_lora && let Some(la) = &l.wo_lora {
            la.apply(&attn, &mut o, t);
        }
        add_norm_then_norm(h, &mut o, &l.post_attn_ln, &mut x, &l.pre_ff_ln, d, eps);

        let mut g = vec![0.0f32; t * inter];
        let mut u = vec![0.0f32; t * inter];
        gemm_packed(t, &x, d, &l.w_gate, &mut g, inter);
        gemm_packed(t, &x, d, &l.w_up, &mut u, inter);
        if use_lora {
            if let Some(la) = &l.w_gate_lora {
                la.apply(&x, &mut g, t);
            }
            if let Some(la) = &l.w_up_lora {
                la.apply(&x, &mut u, t);
            }
        }
        g.par_chunks_mut(inter)
            .zip(u.par_chunks(inter))
            .with_min_len(16)
            .for_each(|(g, u)| gelu_mul(g, u));
        gemm_packed(t, &g, inter, &l.w_down, &mut o, d);
        if use_lora && let Some(la) = &l.w_down_lora {
            la.apply(&g, &mut o, t);
        }
        add_norm(h, &mut o, &l.post_ff_ln, d, eps);

        let mut pg = vec![0.0f32; t * pd];
        gemm_packed(t, h, d, &l.ple_gate, &mut pg, pd);
        pg.par_chunks_mut(pd)
            .zip(ple.par_chunks(pd))
            .with_min_len(64)
            .for_each(|(row, p)| gelu_mul(row, p));
        gemm_packed(t, &pg, pd, &l.ple_proj, &mut o, d);
        let scalar = l.scalar;
        h.par_chunks_mut(d)
            .zip(o.par_chunks_mut(d))
            .with_min_len(64)
            .for_each(|(h, o)| {
                rmsnorm(o, Some(&l.ple_norm), eps);
                h.iter_mut()
                    .zip(o.iter())
                    .for_each(|(a, b)| *a = (*a + b) * scalar);
            });
    }
}

#[inline]
pub(crate) fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    for x in v {
        *x /= norm;
    }
}

fn sliding_head_dim(cfg: &Config) -> usize {
    cfg.layers
        .iter()
        .find(|l| !l.full)
        .map_or(cfg.layers[0].head_dim, |l| l.head_dim)
}

fn full_head_dim(cfg: &Config) -> usize {
    cfg.layers
        .iter()
        .find(|l| l.full)
        .map_or(cfg.layers[0].head_dim, |l| l.head_dim)
}

fn run_bounded<T: Send>(
    n: usize,
    cap: usize,
    len: impl Fn(usize) -> usize,
    job: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<T>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(len(i)));
    rayon::scope(|s| {
        for _ in 0..cap.clamp(1, n.max(1)) {
            s.spawn(|_| {
                while let Some(&i) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let out = job(i);
                    *slots[i].lock().unwrap() = Some(out);
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().expect("every job ran"))
        .collect()
}

#[test]
fn automatic_pool_respects_container_budget() {
    // Exercise the actual pool from a fresh process with a deliberately oversized host pool.
    if std::env::var_os("REFLEX_TEST_OVERSIZED_POOL").is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("automatic_pool_respects_container_budget")
            .env("REFLEX_TEST_OVERSIZED_POOL", "1")
            .env_remove("RAYON_NUM_THREADS")
            .env_remove("EG2_POOLS")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        return;
    }
    let budget = std::thread::available_parallelism().unwrap().get();
    rayon::ThreadPoolBuilder::new()
        .num_threads(budget + 2)
        .build_global()
        .unwrap();
    let threads =
        pool_for(4096).map_or_else(rayon::current_num_threads, |p| p.current_num_threads());
    assert_eq!(threads, budget);
}

fn use_current_pool() -> bool {
    rayon::current_thread_index().is_some()
        || std::env::var("RAYON_NUM_THREADS")
            .ok()
            .and_then(|n| n.parse::<usize>().ok())
            .is_some_and(|n| n > 0)
}

// Rayon normally uses available_parallelism (including Linux cgroup quota and affinity).
// A host can initialize a larger global pool before loading Reflex. Do not replace that
// pool or change process-wide environment variables; cap only our own forward passes.
fn budget_pool() -> Option<&'static rayon::ThreadPool> {
    static LIMIT: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    if use_current_pool() {
        return None;
    }
    LIMIT
        .get_or_init(|| {
            let budget = std::thread::available_parallelism().ok()?.get();
            (budget < rayon::current_num_threads()).then(|| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(budget)
                    .build()
                    .expect("Reflex CPU budget pool")
            })
        })
        .as_ref()
}

pub(crate) fn within_cpu_budget<T: Send>(run: impl FnOnce() -> T + Send) -> T {
    match budget_pool() {
        Some(pool) => pool.install(run),
        None => run(),
    }
}

fn pool_for(tokens: usize) -> Option<&'static rayon::ThreadPool> {
    static SIZES: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    let sizes = SIZES.get_or_init(|| {
        std::env::var("EG2_POOLS")
            .ok()
            .and_then(|v| {
                v.split(',')
                    .map(|p| {
                        p.split_once(':')
                            .and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))
                    })
                    .collect()
            })
            .unwrap_or_else(default_pools)
    });
    static POOLS: OnceLock<Vec<rayon::ThreadPool>> = OnceLock::new();
    if use_current_pool() {
        return None;
    }
    let budget = budget_pool();
    let all = budget.map_or_else(
        rayon::current_num_threads,
        rayon::ThreadPool::current_num_threads,
    );
    let Some(i) = sizes
        .iter()
        .position(|&(max_tokens, threads)| tokens <= max_tokens && threads > 0 && threads < all)
    else {
        return budget;
    };
    let pools = POOLS.get_or_init(|| {
        sizes
            .iter()
            .map(|&(_, n)| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n.clamp(1, all))
                    .build()
                    .expect("thread pool")
            })
            .collect()
    });
    Some(&pools[i])
}

fn default_pools() -> Vec<(usize, usize)> {
    if sme() {
        return vec![(128, 4), (320, 8), (640, 10)];
    }
    let big = perf_cores();
    vec![(40, (big / 2).max(8)), (160, big.max(12))]
}

fn perf_cores() -> usize {
    let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
    #[cfg(target_os = "macos")]
    {
        let (mut n, mut len) = (0i32, std::mem::size_of::<i32>());
        let name = c"hw.perflevel0.physicalcpu";
        let ret = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&raw mut n).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if ret == 0 && n > 0 {
            return n as usize;
        }
    }
    #[cfg(target_os = "linux")]
    if let Ok(list) =
        std::fs::read_to_string("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list")
    {
        let span = |r: &str| {
            let (a, b) = r.split_once('-')?;
            Some(b.parse::<usize>().ok()? + 1 - a.parse::<usize>().ok()?)
        };
        let per_core: usize = list.trim().split(',').map(|r| span(r).unwrap_or(1)).sum();
        return (logical / per_core.max(1)).max(1);
    }
    logical
}

pub(crate) fn sme() -> bool {
    #[cfg(target_arch = "aarch64")]
    return crate::s1_engine::sme::available();
    #[cfg(not(target_arch = "aarch64"))]
    false
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn attention_in_bf16() -> (bool, bool) {
    use crate::s1_engine::simd::{Bf16, bf16_mode};
    static M: OnceLock<(bool, bool)> = OnceLock::new();
    *M.get_or_init(|| {
        if !matches!(bf16_mode(), Bf16::Amx | Bf16::Bfmmla) {
            return (false, false);
        }
        match std::env::var("EG2_BF16_ATTN").as_deref() {
            Ok("off") => (false, false),
            Ok("pv") => (false, true),
            _ => (true, true),
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t: usize,
    nh: usize,
    kvh: usize,
    hd: usize,
    window: Option<usize>,
) -> Vec<f32> {
    attention_from(q, k, v, t, nh, kvh, hd, window, 0)
}

/// [`attention`] computing only query rows `>= q_from` (earlier rows of the output are left zero,
/// except those sharing a 32-row block with `q_from`). `q_from == 0` is the shipped computation.
/// Used by Reflex Search block attention, where a block needs only its own rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_from(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t: usize,
    nh: usize,
    kvh: usize,
    hd: usize,
    window: Option<usize>,
    q_from: usize,
) -> Vec<f32> {
    const QB: usize = 32;
    let (qd, kvd, groups) = (nh * hd, kvh * hd, nh / kvh);
    #[cfg(target_arch = "x86_64")]
    if let (amx_qk, true) = attention_in_bf16() {
        return attention_amx(q, k, v, t, nh, kvh, hd, window, amx_qk, q_from);
    }
    #[cfg(target_arch = "aarch64")]
    if let (bf16_qk, true) = attention_in_bf16() {
        return attention_bfmmla(q, k, v, t, nh, kvh, hd, window, bf16_qk, q_from);
    }
    let mut vt = vec![0.0f32; kvh * hd * t];
    vt.par_chunks_mut(t)
        .with_min_len(32)
        .enumerate()
        .for_each(|(row, dst)| {
            let (g, c) = (row / hd, row % hd);
            for (p, x) in dst.iter_mut().enumerate() {
                *x = v[p * kvd + g * hd + c];
            }
        });
    let mut out = vec![0.0f32; t * qd];
    let outp = OutPtr(out.as_mut_ptr());
    let nqb = t.div_ceil(QB);
    (0..nh * nqb).into_par_iter().for_each(|task| {
        let (hh, qb) = (task / nqb, task % nqb);
        let g = hh / groups;
        let (r0, r1) = (qb * QB, ((qb + 1) * QB).min(t));
        if r1 <= q_from {
            return;
        }
        let (k0, k1) = match window {
            Some(w) => (r0.saturating_sub(w), (r1 - 1 + w + 1).min(t)),
            None => (0, t),
        };
        let (rows, kn) = (r1 - r0, k1 - k0);
        let mut s = vec![0.0f32; rows * kn];
        gemm_serial(
            rows,
            kn,
            hd,
            &q[r0 * qd + hh * hd..],
            qd,
            &k[k0 * kvd + g * hd..],
            kvd,
            &mut s,
            kn,
            false,
        );
        for (i, row) in s.chunks_exact_mut(kn).enumerate() {
            let (lo, hi) = key_range(r0 + i, k0, k1, window);
            softmax_range(row, lo - k0, hi - k0);
        }
        #[allow(clippy::redundant_locals)]
        let outp = outp;
        let dst = unsafe {
            std::slice::from_raw_parts_mut(outp.0.add(r0 * qd + hh * hd), (rows - 1) * qd + hd)
        };
        gemm_serial(
            rows,
            hd,
            kn,
            &s,
            kn,
            &vt[g * hd * t + k0..],
            t,
            dst,
            qd,
            false,
        );
    });
    out
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn attention_amx(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t: usize,
    nh: usize,
    kvh: usize,
    hd: usize,
    window: Option<usize>,
    amx_qk: bool,
    q_from: usize,
) -> Vec<f32> {
    use crate::s1_engine::simd::{amx, bf16dot, pack_pairs};
    const QB: usize = 32;
    let (qd, kvd, groups) = (nh * hd, kvh * hd, nh / kvh);
    let (tp, hdp) = (t.next_multiple_of(32), hd.next_multiple_of(32));
    let vp: Vec<Vec<u16>> = (0..kvh)
        .map(|g| pack_pairs(t, hd, |key, c| v[key * kvd + g * hd + c]))
        .collect();
    let kp: Vec<Vec<u16>> = if amx_qk {
        (0..kvh)
            .map(|g| pack_pairs(hd, t, |d, key| k[key * kvd + g * hd + d]))
            .collect()
    } else {
        vec![]
    };
    let mut out = vec![0.0f32; t * qd];
    let outp = OutPtr(out.as_mut_ptr());
    let nqb = t.div_ceil(QB);
    (0..nh * nqb).into_par_iter().for_each(|task| {
        let (hh, qb) = (task / nqb, task % nqb);
        let g = hh / groups;
        let (r0, r1) = (qb * QB, ((qb + 1) * QB).min(t));
        if r1 <= q_from {
            return;
        }
        let (k0, k1) = match window {
            Some(w) => (r0.saturating_sub(w), (r1 - 1 + w + 1).min(t)),
            None => (0, t),
        };
        let (ka0, ka1) = (k0 / 32 * 32, k1.next_multiple_of(32).min(tp));
        let rows = r1 - r0;
        let (sk0, skn) = if amx_qk {
            (ka0, ka1 - ka0)
        } else {
            (k0, k1 - k0)
        };
        let mut s = vec![0.0f32; rows * skn];
        if amx_qk {
            let mut q16 = vec![0u16; 32 * hdp];
            unsafe {
                bf16dot::round_rows(
                    rows,
                    hd,
                    q.as_ptr().add(r0 * qd + hh * hd),
                    qd,
                    q16.as_mut_ptr(),
                    hdp,
                );
                amx::gemm_block(
                    rows,
                    hdp,
                    q16.as_ptr(),
                    hdp,
                    false,
                    kp[g].as_ptr().add(ka0 / 32 * hdp * 32),
                    hdp * 32,
                    skn / 32,
                    skn,
                    s.as_mut_ptr(),
                    skn,
                );
            }
        } else {
            gemm_serial(
                rows,
                skn,
                hd,
                &q[r0 * qd + hh * hd..],
                qd,
                &k[k0 * kvd + g * hd..],
                kvd,
                &mut s,
                skn,
                false,
            );
        }
        for (i, row) in s.chunks_exact_mut(skn).enumerate() {
            let (lo, hi) = key_range(r0 + i, k0, k1, window);
            softmax_range(row, lo - sk0, hi - sk0);
        }
        let pkn = ka1 - ka0;
        let mut p16 = vec![0u16; 32 * pkn];
        #[allow(clippy::redundant_locals)]
        let outp = outp;
        unsafe {
            bf16dot::round_rows(
                rows,
                skn,
                s.as_ptr(),
                skn,
                p16.as_mut_ptr().add(sk0 - ka0),
                pkn,
            );
            amx::gemm_block(
                rows,
                pkn,
                p16.as_ptr(),
                pkn,
                false,
                vp[g].as_ptr().add(ka0 * 32),
                tp * 32,
                hdp / 32,
                hd,
                outp.0.add(r0 * qd + hh * hd),
                qd,
            );
        }
    });
    out
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn attention_bfmmla(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t: usize,
    nh: usize,
    kvh: usize,
    hd: usize,
    window: Option<usize>,
    bf16_qk: bool,
    q_from: usize,
) -> Vec<f32> {
    use crate::s1_engine::simd::{bfmmla, pack_quads};
    const QB: usize = 32;
    const NRW: usize = bfmmla::NRW;
    let (qd, kvd, groups) = (nh * hd, kvh * hd, nh / kvh);
    let tp = t.next_multiple_of(NRW);
    let hdq = hd.next_multiple_of(4);
    let vp: Vec<Vec<u16>> = (0..kvh)
        .map(|g| {
            pack_quads(tp, hd, |key, c| {
                if key < t {
                    v[key * kvd + g * hd + c]
                } else {
                    0.0
                }
            })
        })
        .collect();
    let kp: Vec<Vec<u16>> = if bf16_qk {
        (0..kvh)
            .map(|g| pack_quads(hd, t, |d, key| k[key * kvd + g * hd + d]))
            .collect()
    } else {
        vec![]
    };
    let mut out = vec![0.0f32; t * qd];
    let outp = OutPtr(out.as_mut_ptr());
    let nqb = t.div_ceil(QB);
    (0..nh * nqb).into_par_iter().for_each(|task| {
        let (hh, qb) = (task / nqb, task % nqb);
        let g = hh / groups;
        let (r0, r1) = (qb * QB, ((qb + 1) * QB).min(t));
        if r1 <= q_from {
            return;
        }
        let (k0, k1) = match window {
            Some(w) => (r0.saturating_sub(w), (r1 - 1 + w + 1).min(t)),
            None => (0, t),
        };
        let (ka0, ka1) = (k0 / NRW * NRW, k1.next_multiple_of(NRW));
        let (rows, pkn) = (r1 - r0, ka1 - ka0);
        let mut s = vec![0.0f32; rows * pkn];
        if bf16_qk {
            let mut q16 = vec![0u16; QB * hdq];
            unsafe {
                bfmmla::round_rows_tiled(
                    rows,
                    hd,
                    q.as_ptr().add(r0 * qd + hh * hd),
                    qd,
                    q16.as_mut_ptr(),
                    hdq,
                );
                let ldw = hdq * NRW;
                let w = kp[g].as_ptr().add(ka0 / NRW * ldw);
                bfmmla::gemm_block(
                    rows,
                    hdq,
                    q16.as_ptr(),
                    w,
                    ldw,
                    pkn / NRW,
                    pkn,
                    s.as_mut_ptr(),
                    pkn,
                );
            }
        } else {
            let at = &mut s[k0 - ka0..];
            gemm_serial(
                rows,
                k1 - k0,
                hd,
                &q[r0 * qd + hh * hd..],
                qd,
                &k[k0 * kvd + g * hd..],
                kvd,
                at,
                pkn,
                false,
            );
        }
        for (i, row) in s.chunks_exact_mut(pkn).enumerate() {
            let (lo, hi) = key_range(r0 + i, k0, k1, window);
            softmax_range(row, lo - ka0, hi - ka0);
        }
        let mut p16 = vec![0u16; QB * pkn];
        #[allow(clippy::redundant_locals)]
        let outp = outp;
        unsafe {
            bfmmla::round_rows_tiled(rows, pkn, s.as_ptr(), pkn, p16.as_mut_ptr(), pkn);
            let ldw = tp * NRW;
            let w = vp[g].as_ptr().add(ka0 * NRW);
            bfmmla::gemm_block(
                rows,
                pkn,
                p16.as_ptr(),
                w,
                ldw,
                hd.div_ceil(NRW),
                hd,
                outp.0.add(r0 * qd + hh * hd),
                qd,
            );
        }
    });
    out
}

fn key_range(qi: usize, k0: usize, k1: usize, window: Option<usize>) -> (usize, usize) {
    match window {
        Some(w) => (k0.max(qi.saturating_sub(w)), k1.min(qi + w + 1)),
        None => (k0, k1),
    }
}

fn softmax_range(row: &mut [f32], lo: usize, hi: usize) {
    softmax(&mut row[lo..hi]);
    row[..lo].fill(0.0);
    row[hi..].fill(0.0);
}

#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

pub(crate) struct Rope {
    half: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rope {
    pub(crate) fn new(theta: f64, dim: usize, t: usize) -> Self {
        let half = dim / 2;
        let inv: Vec<f32> = (0..half)
            .map(|i| (1.0 / theta.powf(((2 * i) as f32 / dim as f32) as f64)) as f32)
            .collect();
        let (mut cos, mut sin) = (Vec::with_capacity(t * half), Vec::with_capacity(t * half));
        for p in 0..t {
            for &f in &inv {
                let (s_, c_) = (p as f32 * f).sin_cos();
                cos.push(c_);
                sin.push(s_);
            }
        }
        Self { half, cos, sin }
    }

    pub(crate) fn apply(&self, x: &mut [f32], pos: usize) {
        let h = self.half;
        let (c, s) = (
            &self.cos[pos * h..(pos + 1) * h],
            &self.sin[pos * h..(pos + 1) * h],
        );
        let (x1, x2) = x.split_at_mut(h);
        for i in 0..h {
            let (a, b) = (x1[i], x2[i]);
            x1[i] = a * c[i] - b * s[i];
            x2[i] = b * c[i] + a * s[i];
        }
    }
}

pub(crate) fn rmsnorm(x: &mut [f32], w: Option<&[f32]>, eps: f32) {
    let mut acc = [0.0f32; 8];
    let mut chunks = x.chunks_exact(8);
    for c in &mut chunks {
        for i in 0..8 {
            acc[i] += c[i] * c[i];
        }
    }
    let tail: f32 = chunks.remainder().iter().map(|v| v * v).sum();
    let ss = acc.iter().sum::<f32>() + tail;
    let r = (ss / x.len() as f32 + eps).powf(-0.5);
    match w {
        Some(w) => x.iter_mut().zip(w).for_each(|(v, w)| *v = *v * r * w),
        None => x.iter_mut().for_each(|v| *v *= r),
    }
}

fn rmsnorm_rows(x: &mut [f32], d: usize, w: Option<&[f32]>, eps: f32) {
    x.par_chunks_mut(d)
        .with_min_len(64)
        .for_each(|row| rmsnorm(row, w, eps));
}

pub(crate) fn add_norm(h: &mut [f32], o: &mut [f32], post: &[f32], d: usize, eps: f32) {
    h.par_chunks_mut(d)
        .zip(o.par_chunks_mut(d))
        .with_min_len(64)
        .for_each(|(h, o)| {
            rmsnorm(o, Some(post), eps);
            h.iter_mut().zip(o.iter()).for_each(|(a, b)| *a += b);
        })
}

pub(crate) fn add_norm_then_norm(
    h: &mut [f32],
    o: &mut [f32],
    post: &[f32],
    x: &mut [f32],
    pre: &[f32],
    d: usize,
    eps: f32,
) {
    h.par_chunks_mut(d)
        .zip(o.par_chunks_mut(d))
        .zip(x.par_chunks_mut(d))
        .with_min_len(64)
        .for_each(|((h, o), x)| {
            rmsnorm(o, Some(post), eps);
            h.iter_mut().zip(o.iter()).for_each(|(a, b)| *a += b);
            x.copy_from_slice(h);
            rmsnorm(x, Some(pre), eps);
        })
}

fn mean_rows(x: &[f32], d: usize) -> Vec<f32> {
    let t = x.len() / d;
    let mut m = vec![0.0f64; d];
    for row in x.chunks_exact(d) {
        m.iter_mut().zip(row).for_each(|(a, b)| *a += *b as f64);
    }
    m.into_iter().map(|v| (v / t as f64) as f32).collect()
}
