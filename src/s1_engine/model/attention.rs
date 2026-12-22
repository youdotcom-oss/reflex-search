//! Reflex Search consolidated pass: second LoRA and block-isolated attention with reset positions.
use super::*;

/// Block attention for one consolidated state.
#[derive(Clone, Debug)]
pub struct BlockLayout {
    /// Rotary position of every token.
    pub positions: Vec<usize>,
    /// Token indices of the shared header, in position order (positions `0..header.len()`).
    pub header: Vec<usize>,
    /// Token indices of every other block, each in position order starting at `header.len()`.
    pub blocks: Vec<Vec<usize>>,
}

impl BlockLayout {
    pub fn check(&self, t: usize) {
        assert_eq!(self.positions.len(), t, "one position per token");
        let mut seen = vec![false; t];
        for (j, &i) in self.header.iter().enumerate() {
            assert!(!seen[i], "token {i} is in two blocks");
            seen[i] = true;
            assert_eq!(self.positions[i], j, "header positions must be 0..len");
        }
        for b in &self.blocks {
            for (j, &i) in b.iter().enumerate() {
                assert!(!seen[i], "token {i} is in two blocks");
                seen[i] = true;
                assert_eq!(
                    self.positions[i],
                    self.header.len() + j,
                    "block positions must continue from the header"
                );
            }
        }
        assert!(seen.iter().all(|s| *s), "every token must be in a block");
    }
}

#[derive(Default)]
pub(crate) struct LayerLora {
    wq: Option<LoraAdapter>,
    wk: Option<LoraAdapter>,
    wv: Option<LoraAdapter>,
    wo: Option<LoraAdapter>,
    w_gate: Option<LoraAdapter>,
    w_up: Option<LoraAdapter>,
    w_down: Option<LoraAdapter>,
}

/// The second LoRA: any subset of layers and of the seven linear maps, plus the output projection.
pub(crate) struct SecondLora {
    layers: Vec<LayerLora>,
    out_proj: Option<LoraAdapter>,
}

impl SecondLora {
    /// Loads `lora2.safetensors` (keys `lora2.language_model...lora_{a,b}.weight`) and
    /// the required second adapter in the verified Reflex Search bundle.
    pub(crate) fn load(dir: &Path, cfg: &Config) -> Result<Self> {
        let meta: Value = serde_json::from_slice(
            &std::fs::read(dir.join("lora2.json")).context("read lora2.json")?,
        )?;
        let r = meta["r"].as_u64().context("lora2.json: r")? as usize;
        let alpha = meta["alpha"].as_f64().unwrap_or(32.0) as f32;
        let scale = alpha / r as f32;
        let file = File::open(dir.join("lora2.safetensors")).context("open lora2.safetensors")?;
        let mmap = unsafe { Mmap::map(&file)? };
        let ht = Tensors::parse(&mmap)?;
        let d = cfg.hidden;
        let mut tensors = 0usize;
        let mut load =
            |prefix: String, out_dim: usize, in_dim: usize| -> Result<Option<LoraAdapter>> {
                let a = LoraAdapter::try_load(&ht, &prefix, r, scale, out_dim, in_dim)?;
                if a.is_some() {
                    tensors += 2;
                }
                Ok(a)
            };
        let mut layers = Vec::with_capacity(cfg.layers.len());
        for (i, spec) in cfg.layers.iter().enumerate() {
            let lp = |n: &str| format!("lora2.language_model.layers.{i}.{n}");
            let (qd, kvd) = (cfg.heads * spec.head_dim, spec.kv_heads * spec.head_dim);
            layers.push(LayerLora {
                wq: load(lp("self_attn.q_proj"), qd, d)?,
                wk: load(lp("self_attn.k_proj"), kvd, d)?,
                wv: load(lp("self_attn.v_proj"), kvd, d)?,
                wo: load(lp("self_attn.o_proj"), d, qd)?,
                w_gate: load(lp("mlp.gate_proj"), cfg.intermediate, d)?,
                w_up: load(lp("mlp.up_proj"), cfg.intermediate, d)?,
                w_down: load(lp("mlp.down_proj"), d, cfg.intermediate)?,
            });
        }
        let out_proj = load(
            "lora2.language_model.embedding_projection".to_string(),
            cfg.embedding_dim,
            d,
        )?;
        anyhow::ensure!(tensors > 0, "lora2.safetensors holds no lora2.* tensors");
        Ok(Self { layers, out_proj })
    }
}

fn gather_rows(src: &[f32], width: usize, idx: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(idx.len() * width);
    for &i in idx {
        out.extend_from_slice(&src[i * width..(i + 1) * width]);
    }
    out
}

/// Attention under a block layout: the header over itself, then each block over header + block.
/// Uses the shipped attention kernel on gathered rows, so the arithmetic is the shipped one; for a
/// block only its own query rows are computed.
#[allow(clippy::too_many_arguments)]
fn block_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    bl: &BlockLayout,
    nh: usize,
    kvh: usize,
    hd: usize,
    window: Option<usize>,
) -> Vec<f32> {
    let (qd, kvd) = (nh * hd, kvh * hd);
    let t = bl.positions.len();
    let mut out = vec![0.0f32; t * qd];
    let hn = bl.header.len();
    if hn > 0 {
        let a = attention(
            &gather_rows(q, qd, &bl.header),
            &gather_rows(k, kvd, &bl.header),
            &gather_rows(v, kvd, &bl.header),
            hn,
            nh,
            kvh,
            hd,
            window,
        );
        for (j, &i) in bl.header.iter().enumerate() {
            out[i * qd..(i + 1) * qd].copy_from_slice(&a[j * qd..(j + 1) * qd]);
        }
    }
    let results: Vec<(usize, Vec<f32>)> = bl
        .blocks
        .par_iter()
        .enumerate()
        .filter(|(_, b)| !b.is_empty())
        .map(|(bi, b)| {
            let mut idx = bl.header.clone();
            idx.extend_from_slice(b);
            let a = attention_from(
                &gather_rows(q, qd, &idx),
                &gather_rows(k, kvd, &idx),
                &gather_rows(v, kvd, &idx),
                idx.len(),
                nh,
                kvh,
                hd,
                window,
                hn,
            );
            (bi, a[hn * qd..].to_vec())
        })
        .collect();
    for (bi, a) in results {
        for (j, &i) in bl.blocks[bi].iter().enumerate() {
            out[i * qd..(i + 1) * qd].copy_from_slice(&a[j * qd..(j + 1) * qd]);
        }
    }
    out
}

impl Model {
    /// Token ids of a text piece on its own (no `<bos>`/`<eos>`).
    pub(crate) fn encode_piece(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode_piece(text)
    }

    pub(crate) fn bos_eos(&self) -> (u32, u32) {
        self.tokenizer.bos_eos()
    }

    /// `<bos> ... <eos>` ids of `text` with no limit, the content mask for a prefix of
    /// `prefix_chars` characters, and each token's end offset in characters.
    pub(crate) fn tokenize_with_ends(
        &self,
        prefix_chars: usize,
        text: &str,
    ) -> (Vec<u32>, Vec<bool>, Vec<usize>) {
        self.tokenizer
            .encode_with_limit(prefix_chars, text, usize::MAX / 2)
    }

    pub(crate) fn consolidated_forward(
        &self,
        ids: &[u32],
        mask: Vec<bool>,
        block: &BlockLayout,
    ) -> (StateEncoding, Vec<f32>) {
        self.check_ids(ids);
        assert_eq!(mask.len(), ids.len());
        block.check(ids.len());
        record_state_pass(ids.len());
        let run = || self.forward_blocks_in_pool(ids, mask.clone(), block);
        match pool_for(ids.len()) {
            Some(pool) => pool.install(run),
            None => run(),
        }
    }

    fn forward_blocks_in_pool(
        &self,
        ids: &[u32],
        mask: Vec<bool>,
        block: &BlockLayout,
    ) -> (StateEncoding, Vec<f32>) {
        let cfg = &self.cfg;
        let (t, d, pd, out_d) = (ids.len(), cfg.hidden, cfg.ple_dim, cfg.embedding_dim);
        let inputs = self.embed_ids(ids);
        let mut h = inputs.clone();

        let mut ple = vec![0.0f32; t * pd];
        let s = (d as f32).powf(-0.5);
        let rope_s = &Rope::new(cfg.rope_theta_sliding, sliding_head_dim(cfg), t);
        let rope_f = &Rope::new(cfg.rope_theta_full, full_head_dim(cfg), t);
        for (i, layer) in self.layers.iter().enumerate() {
            let rope = if layer.spec.full { rope_f } else { rope_s };
            let window = (!layer.spec.full).then_some(cfg.sliding_window);
            gemm_packed(t, &inputs, d, &self.ple_model_proj[i], &mut ple, pd);
            ple.par_chunks_mut(pd).with_min_len(64).for_each(|x| {
                x.iter_mut().for_each(|v| *v *= s);
                rmsnorm(x, Some(&self.ple_proj_norm), cfg.eps);
            });
            self.forward_block_layer(i, layer, &mut h, &ple, rope, window, t, block);
        }
        rmsnorm_rows(&mut h, d, Some(&self.final_norm), cfg.eps);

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
        let out_lora = self.lora2.out_proj.as_ref();
        if let Some(la) = out_lora {
            la.apply(&h, &mut proj, t);
        }

        let mut z = mean_rows(&proj, out_d);
        l2_normalize(&mut z);
        let row_norms: Vec<f32> = proj
            .chunks(out_d)
            .map(|r| r.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12))
            .collect();
        proj.par_chunks_mut(out_d)
            .with_min_len(32)
            .for_each(l2_normalize);
        (
            StateEncoding {
                seq_len: t,
                h_hat: proj,
                mask,
                z,
            },
            row_norms,
        )
    }

    /// Copy of the shipped `layer_forward` with the LoRA choice and block attention added.
    #[allow(clippy::too_many_arguments)]
    fn forward_block_layer(
        &self,
        li: usize,
        l: &Layer,
        h: &mut [f32],
        ple: &[f32],
        rope: &Rope,
        window: Option<usize>,
        t: usize,
        block: &BlockLayout,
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
        let s = &self.lora2.layers[li];
        let (aq, ak, av, ao, ag, au, ad) = (
            s.wq.as_ref(),
            s.wk.as_ref(),
            s.wv.as_ref(),
            s.wo.as_ref(),
            s.w_gate.as_ref(),
            s.w_up.as_ref(),
            s.w_down.as_ref(),
        );
        let mut x = h.to_vec();
        rmsnorm_rows(&mut x, d, Some(&l.input_ln), eps);
        let mut q = vec![0.0f32; t * qd];
        let mut k = vec![0.0f32; t * kvd];
        let mut v = vec![0.0f32; t * kvd];
        gemm_packed(t, &x, d, &l.wq, &mut q, qd);
        gemm_packed(t, &x, d, &l.wk, &mut k, kvd);
        gemm_packed(t, &x, d, &l.wv, &mut v, kvd);
        if let Some(la) = aq {
            la.apply(&x, &mut q, t);
        }
        if let Some(la) = ak {
            la.apply(&x, &mut k, t);
        }
        if let Some(la) = av {
            la.apply(&x, &mut v, t);
        }

        q.par_chunks_mut(qd)
            .zip(k.par_chunks_mut(kvd))
            .zip(v.par_chunks_mut(kvd))
            .with_min_len(32)
            .enumerate()
            .for_each(|(i, ((q, k), v))| {
                let pos = block.positions[i];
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

        let attn = block_attention(&q, &k, &v, block, nh, kvh, hd, window);
        let mut o = vec![0.0f32; t * d];
        gemm_packed(t, &attn, qd, &l.wo, &mut o, d);
        if let Some(la) = ao {
            la.apply(&attn, &mut o, t);
        }
        add_norm_then_norm(h, &mut o, &l.post_attn_ln, &mut x, &l.pre_ff_ln, d, eps);

        let mut g = vec![0.0f32; t * inter];
        let mut u = vec![0.0f32; t * inter];
        gemm_packed(t, &x, d, &l.w_gate, &mut g, inter);
        gemm_packed(t, &x, d, &l.w_up, &mut u, inter);
        if let Some(la) = ag {
            la.apply(&x, &mut g, t);
        }
        if let Some(la) = au {
            la.apply(&x, &mut u, t);
        }
        g.par_chunks_mut(inter)
            .zip(u.par_chunks(inter))
            .with_min_len(16)
            .for_each(|(g, u)| gelu_mul(g, u));
        gemm_packed(t, &g, inter, &l.w_down, &mut o, d);
        if let Some(la) = ad {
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
