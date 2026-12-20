//! Panic-safe C-ABI shared library (`libreflex_search.so` / `.dylib` / `.dll`) for C, Python `ctypes`,
//! Go `cgo`, Node/Bun FFI, and polyglot host gateways.
//!
//! Exports the five `reflex_search_*` symbols declared in `include/reflex_search.h`:
//! - `reflex_search_load`
//! - `reflex_search_call`
//! - `reflex_search_tool_contracts`
//! - `reflex_search_buf_free`
//! - `reflex_search_free`

use crate::adapter::{
    list_reflex_adapter_resources, read_reflex_adapter_resource_with_artifact,
    resolve_adapter_active_kid, resolve_adapter_hmac_secret,
    resolve_inbound_reflex_adapter_with_artifact,
};
use crate::bm25::select_bm25_window_with_override;
use crate::page_cache::PublicPageLru;
use crate::pipeline::{
    ExtractPlanState, PlanContext, SearchPlanState, UpstreamExtractSlotResponse,
    UpstreamSearchBranchResponse, calibrate, extract_plan, extract_reduce_shared, search_plan,
    search_reduce,
};
#[cfg(feature = "runtime")]
use crate::runtime::{
    ExecuteRequest, ExtractRequest, ReflexRuntime, RuntimeConfig, RuntimeDefaultsPatch,
    SearchRequest, ensure_weights_in_dir,
};
use crate::s1_engine::S1Engine;
use crate::schemas::PerceivedDifficulty;
use crate::skills::{read_skill_file, skill_files};
use crate::tool_specs::{ToolProjection, project_tool_contracts};
use crate::weights::plan_artifact_downloads;
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

fn set_last_error(msg: String) {
    if let Ok(mut guard) = LAST_ERROR.lock() {
        *guard = msg;
    }
}

/// Shared runtime handle holding an optional in-process `S1Engine`, `PublicPageLru`,
/// and (when feature `runtime` is enabled) a pooled [`ReflexRuntime`].
pub struct ReflexSearchHandle {
    pub engine: Option<Arc<S1Engine>>,
    pub page_cache: Mutex<PublicPageLru>,
    #[cfg(feature = "runtime")]
    pub runtime: ReflexRuntime,
    #[cfg(feature = "runtime")]
    tokio_rt: Option<tokio::runtime::Runtime>,
}

#[cfg(feature = "runtime")]
impl ReflexSearchHandle {
    fn compute_permit(&self) -> Result<Option<tokio::sync::OwnedSemaphorePermit>> {
        let rt = self.tokio_rt.as_ref().context("runtime unavailable")?;
        let mut wait = std::time::Duration::ZERO;
        block_on_rt(rt, self.runtime.acquire_s1_compute_permit(&mut wait))
            .map_err(anyhow::Error::msg)
    }
}

#[cfg(feature = "runtime")]
impl Drop for ReflexSearchHandle {
    fn drop(&mut self) {
        if let Some(rt) = self.tokio_rt.take() {
            if tokio::runtime::Handle::try_current().is_ok() {
                let _ = std::thread::spawn(move || drop(rt)).join();
            } else {
                drop(rt);
            }
        }
    }
}

#[cfg(feature = "runtime")]
fn block_on_rt<F: std::future::Future>(rt: &tokio::runtime::Runtime, fut: F) -> F::Output {
    if tokio::runtime::Handle::try_current().is_ok() {
        tokio::task::block_in_place(|| rt.block_on(fut))
    } else {
        rt.block_on(fut)
    }
}

fn alloc_boxed_json(val: &Value, out_len: *mut u64) -> Result<*mut u8> {
    let bytes = serde_json::to_vec(val)?.into_boxed_slice();
    unsafe { *out_len = bytes.len() as u64 };
    Ok(Box::into_raw(bytes) as *mut u8)
}

#[derive(Deserialize)]
struct ToolContractsReq {
    #[serde(flatten)]
    projection: ToolProjection,
    #[serde(default)]
    include_calibrate: bool,
}

#[derive(Deserialize)]
struct PlanReq {
    args: Value,
    #[serde(default)]
    context: PlanContext,
}

#[derive(Deserialize)]
struct SearchReduceReq {
    state: SearchPlanState,
    responses: Vec<UpstreamSearchBranchResponse>,
}

#[derive(Deserialize)]
struct ExtractReduceReq {
    state: ExtractPlanState,
    responses: Vec<UpstreamExtractSlotResponse>,
}

#[derive(Deserialize)]
struct Bm25WindowReq {
    markdown: String,
    #[serde(default)]
    intent: Option<String>,
    #[serde(default = "default_bm25_budget")]
    max_chars: usize,
    #[serde(default)]
    perceived_difficulty: Option<PerceivedDifficulty>,
    #[serde(default)]
    secondary_peak_ratio: Option<f64>,
}

fn default_bm25_budget() -> usize {
    8_000
}

fn dispatch_op(handle: Option<&ReflexSearchHandle>, op: &str, req_bytes: &[u8]) -> Result<Value> {
    match op {
        "tool_contracts" => {
            let req: ToolContractsReq =
                serde_json::from_slice(req_bytes).context("invalid tool_contracts request JSON")?;
            Ok(project_tool_contracts(
                req.projection,
                req.include_calibrate,
            ))
        }
        #[cfg(feature = "runtime")]
        "configure" => {
            let h = handle.context("configure requires a non-null ReflexSearchHandle")?;
            let patch: RuntimeDefaultsPatch =
                serde_json::from_slice(req_bytes).context("invalid configure request JSON")?;
            h.runtime.configure(patch);
            Ok(json!({ "ok": true }))
        }
        #[cfg(feature = "runtime")]
        "ensure_weights" => {
            let req: Value = if req_bytes.is_empty() {
                json!({})
            } else {
                serde_json::from_slice(req_bytes).context("invalid ensure_weights JSON")?
            };
            let explicit_dir = req
                .get("dir")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from);
            let hf_token = req
                .get("hf_token")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let dir = if let Some(h) = handle
                && let Some(ref rt) = h.tokio_rt
            {
                block_on_rt(
                    rt,
                    ensure_weights_in_dir(explicit_dir.as_deref(), hf_token.as_deref()),
                )?
            } else {
                let tmp_rt = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                    .context("build temporary tokio runtime for ensure_weights")?;
                let out = block_on_rt(
                    &tmp_rt,
                    ensure_weights_in_dir(explicit_dir.as_deref(), hf_token.as_deref()),
                );
                if tokio::runtime::Handle::try_current().is_ok() {
                    let _ = std::thread::spawn(move || drop(tmp_rt)).join();
                } else {
                    drop(tmp_rt);
                }
                out?
            };
            Ok(json!({ "target_dir": dir, "ready": true }))
        }
        #[cfg(feature = "runtime")]
        "search" => {
            let h = handle.context("search requires a non-null ReflexSearchHandle")?;
            let rt = h.tokio_rt.as_ref().context("tokio runtime unavailable")?;
            let raw: Value =
                serde_json::from_slice(req_bytes).context("invalid search request JSON")?;
            let req: SearchRequest = if raw.get("args").is_some() {
                serde_json::from_value(raw).context("invalid SearchRequest fields")?
            } else {
                SearchRequest::new(raw)
            };
            let out = block_on_rt(rt, h.runtime.search(req));
            Ok(serde_json::to_value(out)?)
        }
        #[cfg(feature = "runtime")]
        "extract" => {
            let h = handle.context("extract requires a non-null ReflexSearchHandle")?;
            let rt = h.tokio_rt.as_ref().context("tokio runtime unavailable")?;
            let raw: Value =
                serde_json::from_slice(req_bytes).context("invalid extract request JSON")?;
            let req: ExtractRequest = if raw.get("args").is_some() {
                serde_json::from_value(raw).context("invalid ExtractRequest fields")?
            } else {
                ExtractRequest::new(raw)
            };
            let out = block_on_rt(rt, h.runtime.extract(req));
            Ok(serde_json::to_value(out)?)
        }
        #[cfg(feature = "runtime")]
        "execute" => {
            let h = handle.context("execute requires a non-null ReflexSearchHandle")?;
            let rt = h.tokio_rt.as_ref().context("tokio runtime unavailable")?;
            let req: ExecuteRequest =
                serde_json::from_slice(req_bytes).context("invalid ExecuteRequest JSON")?;
            let out = block_on_rt(rt, h.runtime.execute(req));
            Ok(serde_json::to_value(out)?)
        }
        "search_plan" => {
            let req: PlanReq =
                serde_json::from_slice(req_bytes).context("invalid search_plan request JSON")?;
            let eng = handle.and_then(|h| h.engine.as_deref());
            Ok(serde_json::to_value(search_plan(
                eng,
                req.args,
                req.context,
            ))?)
        }
        "search_reduce" => {
            let req: SearchReduceReq =
                serde_json::from_slice(req_bytes).context("invalid search_reduce request JSON")?;
            let eng = handle.and_then(|h| h.engine.as_deref());
            Ok(serde_json::to_value(search_reduce(
                eng,
                req.state,
                &req.responses,
            ))?)
        }
        "extract_plan" => {
            let h = handle.context("extract_plan requires a non-null ReflexSearchHandle")?;
            let req: PlanReq =
                serde_json::from_slice(req_bytes).context("invalid extract_plan request JSON")?;
            let mut cache = h
                .page_cache
                .lock()
                .map_err(|_| anyhow::anyhow!("page_cache lock poisoned"))?;
            Ok(serde_json::to_value(extract_plan(
                h.engine.as_deref(),
                &mut cache,
                req.args,
                req.context,
            ))?)
        }
        "extract_reduce" => {
            let h = handle.context("extract_reduce requires a non-null ReflexSearchHandle")?;
            let req: ExtractReduceReq =
                serde_json::from_slice(req_bytes).context("invalid extract_reduce request JSON")?;
            #[cfg(feature = "runtime")]
            let _permit = match h.compute_permit() {
                Ok(p) => p,
                Err(e) => {
                    let mut error = crate::pipeline::ToolWireResponse::error(format!("Error: {e}"));
                    let billed = crate::usage::merge_billed_usage(
                        &req.responses
                            .iter()
                            .map(|r| r.billed.clone())
                            .collect::<Vec<_>>(),
                    );
                    error.meta = Some(serde_json::Map::from_iter([(
                        "you/usage".into(),
                        crate::usage::build_you_usage_meta("extract", 0, None, None, None, billed),
                    )]));
                    return Ok(serde_json::to_value(error)?);
                }
            };
            Ok(serde_json::to_value(extract_reduce_shared(
                h.engine.as_deref(),
                &h.page_cache,
                req.state,
                &req.responses,
            ))?)
        }
        "calibrate" => {
            let args: Value =
                serde_json::from_slice(req_bytes).context("invalid calibrate request JSON")?;
            #[cfg(feature = "runtime")]
            if let Some(h) = handle {
                let rt = h.tokio_rt.as_ref().context("runtime unavailable")?;
                return Ok(serde_json::to_value(
                    block_on_rt(rt, h.runtime.calibrate(args)).into_wire(),
                )?);
            }
            let eng = handle.and_then(|h| h.engine.as_deref());
            Ok(serde_json::to_value(calibrate(eng, args))?)
        }
        "bm25_window" => {
            let req: Bm25WindowReq =
                serde_json::from_slice(req_bytes).context("invalid bm25_window request JSON")?;
            let out = select_bm25_window_with_override(
                &req.markdown,
                req.intent.as_deref(),
                req.max_chars,
                req.perceived_difficulty
                    .unwrap_or(PerceivedDifficulty::Medium),
                req.secondary_peak_ratio,
            );
            Ok(json!({
                "content": out.content,
                "windowed": out.windowed,
                "range": out.range,
            }))
        }
        "decide_batch" => {
            let eng = handle
                .and_then(|h| h.engine.as_deref())
                .context("S1Engine not loaded in ReflexSearchHandle")?;
            #[cfg(feature = "runtime")]
            let _permit = handle.context("missing handle")?.compute_permit()?;
            let out_bytes = eng.handle_systemone_batch(req_bytes)?;
            Ok(serde_json::from_slice(&out_bytes)?)
        }
        "list_adapters" => Ok(serde_json::to_value(list_reflex_adapter_resources())?),
        "read_adapter" => {
            let req: Value = if req_bytes.is_empty() {
                json!({})
            } else {
                serde_json::from_slice(req_bytes).context("invalid read_adapter JSON")?
            };
            let uri = req
                .get("uri")
                .and_then(Value::as_str)
                .unwrap_or("reflex://adapters/catalog");
            let secret = resolve_adapter_hmac_secret();
            let kid = resolve_adapter_active_kid();
            let art_cal = handle
                .and_then(|h| h.engine.as_deref())
                .map(S1Engine::artifact_calibration);
            let (canon_uri, mime, body) =
                read_reflex_adapter_resource_with_artifact(art_cal, uri, &secret, &kid)
                    .with_context(|| format!("unknown adapter resource '{uri}'"))?;
            let parsed_body: Value = serde_json::from_str(&body).unwrap_or(Value::String(body));
            Ok(json!({
                "uri": canon_uri,
                "mime_type": mime,
                "adapter": parsed_body,
            }))
        }
        "resolve_adapter" => {
            let ctx: PlanContext =
                serde_json::from_slice(req_bytes).context("invalid resolve_adapter JSON")?;
            let secret = resolve_adapter_hmac_secret();
            let kid = resolve_adapter_active_kid();
            let art_cal = handle
                .and_then(|h| h.engine.as_deref())
                .map(S1Engine::artifact_calibration);
            let res = resolve_inbound_reflex_adapter_with_artifact(
                art_cal,
                ctx.caller_model.as_deref(),
                ctx.adapter_token.as_deref(),
                ctx.adapter_preset.as_deref(),
                ctx.meta_adapter.as_deref(),
                &secret,
                &kid,
            );
            Ok(json!({
                "explicit": res.explicit,
                "stale": res.stale,
                "warning": res.warning,
                "preset_slug": res.adapter.as_ref().map(|a| a.preset_slug.as_str()),
                "identity": res.adapter.as_ref().is_none_or(|a| a.is_identity()),
            }))
        }
        "read_skill" => {
            let req: Value = if req_bytes.is_empty() {
                json!({})
            } else {
                serde_json::from_slice(req_bytes).context("invalid read_skill JSON")?
            };
            if let Some(uri) = req.get("uri").and_then(Value::as_str) {
                let text =
                    read_skill_file(uri).with_context(|| format!("unknown skill URI '{uri}'"))?;
                Ok(json!({ "uri": uri, "content": text }))
            } else {
                Ok(serde_json::to_value(skill_files().collect::<Vec<_>>())?)
            }
        }
        "plan_weights" => {
            let req: Value = if req_bytes.is_empty() {
                json!({})
            } else {
                serde_json::from_slice(req_bytes).context("invalid plan_weights JSON")?
            };
            let explicit_dir = req
                .get("dir")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from);
            let (target_dir, missing) = plan_artifact_downloads(explicit_dir)?;
            Ok(json!({
                "target_dir": target_dir,
                "ready": missing.is_empty(),
                "missing": missing,
            }))
        }
        "last_error" => {
            let msg = LAST_ERROR.lock().map(|g| g.clone()).unwrap_or_default();
            Ok(json!({ "last_error": msg }))
        }
        other => bail!("unknown reflex_search op '{other}'"),
    }
}

/// Loads `ReflexSearchHandle` from a `youdotcom/reflex-search` checkpoint directory
/// (`path_len == 0` creates a handle without `S1Engine`).
///
/// # Safety
/// When `path_len > 0`, `path_ptr` must be valid for `path_len` UTF-8 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn reflex_search_load(
    path_ptr: *const u8,
    path_len: u64,
) -> *mut ReflexSearchHandle {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut ReflexSearchHandle> {
        let engine = if path_ptr.is_null() || path_len == 0 {
            None
        } else {
            let bytes = unsafe { std::slice::from_raw_parts(path_ptr, path_len as usize) };
            let path_str = std::str::from_utf8(bytes)?.trim();
            if path_str.is_empty() {
                None
            } else {
                Some(Arc::new(S1Engine::load(Path::new(path_str))?))
            }
        };

        #[cfg(feature = "runtime")]
        let (runtime, tokio_rt) = {
            let mut cfg = RuntimeConfig::from_env();
            if engine.is_none() {
                cfg.disable_s1 = true;
            }
            let rt = ReflexRuntime::with_engine(cfg, engine.clone())?;
            let trt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .context("build ReflexSearchHandle tokio runtime")?;
            (rt, Some(trt))
        };

        Ok(Box::into_raw(Box::new(ReflexSearchHandle {
            engine,
            page_cache: Mutex::new(PublicPageLru::default()),
            #[cfg(feature = "runtime")]
            runtime,
            #[cfg(feature = "runtime")]
            tokio_rt,
        })))
    }));
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(e)) => {
            set_last_error(format!("{e:#}"));
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic in reflex_search_load".to_string());
            std::ptr::null_mut()
        }
    }
}

/// Executes a JSON operation (`search`, `extract`, `execute`, `configure`, `ensure_weights`,
/// `tool_contracts`, `search_plan`, `search_reduce`, `extract_plan`, `extract_reduce`,
/// `calibrate`, `bm25_window`, `decide_batch`, `list_adapters`, `read_adapter`,
/// `resolve_adapter`, `read_skill`, `plan_weights`, `last_error`) and returns a heap buffer
/// freed via `reflex_search_buf_free`.
///
/// # Safety
/// `op_ptr` (`op_len` bytes), `req_ptr` (`req_len` bytes), and `out_len` must be valid non-null pointers.
/// `handle` may be null only for stateless ops (`ensure_weights`, `tool_contracts`, `bm25_window`,
/// `list_adapters`, `read_skill`, `plan_weights`, `last_error`, `search_plan` or `search_reduce`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn reflex_search_call(
    handle: *mut ReflexSearchHandle,
    op_ptr: *const u8,
    op_len: u64,
    req_ptr: *const u8,
    req_len: u64,
    out_len: *mut u64,
) -> *mut u8 {
    if op_ptr.is_null() || req_ptr.is_null() || out_len.is_null() || op_len == 0 {
        return std::ptr::null_mut();
    }
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut u8> {
        let op_bytes = unsafe { std::slice::from_raw_parts(op_ptr, op_len as usize) };
        let op = std::str::from_utf8(op_bytes)?;
        let req_bytes = if req_len == 0 {
            b"{}"
        } else {
            unsafe { std::slice::from_raw_parts(req_ptr, req_len as usize) }
        };
        let h_ref = if handle.is_null() {
            None
        } else {
            Some(unsafe { &*handle })
        };
        let out_val = dispatch_op(h_ref, op, req_bytes)?;
        alloc_boxed_json(&out_val, out_len)
    }));
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(e)) => {
            set_last_error(format!("{e:#}"));
            unsafe { *out_len = 0 };
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic in reflex_search_call".to_string());
            unsafe { *out_len = 0 };
            std::ptr::null_mut()
        }
    }
}

/// Convenience C-ABI export returning projected tool contracts without requiring a `ReflexSearchHandle`.
///
/// # Safety
/// `req_ptr` (`req_len` bytes) and `out_len` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn reflex_search_tool_contracts(
    req_ptr: *const u8,
    req_len: u64,
    out_len: *mut u64,
) -> *mut u8 {
    let op = b"tool_contracts";
    unsafe {
        reflex_search_call(
            std::ptr::null_mut(),
            op.as_ptr(),
            op.len() as u64,
            req_ptr,
            req_len,
            out_len,
        )
    }
}

/// Frees a byte buffer returned by `reflex_search_call` or `reflex_search_tool_contracts`.
///
/// # Safety
/// `ptr` and `len` must match a live `Box<[u8]>` allocated by `reflex-search`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn reflex_search_buf_free(ptr: *mut u8, len: u64) {
    if !ptr.is_null() {
        let _ = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len as usize)) };
    }
}

/// Frees a `ReflexSearchHandle` returned by `reflex_search_load`.
///
/// # Safety
/// `handle` must be null or a live pointer returned by `reflex_search_load`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn reflex_search_free(handle: *mut ReflexSearchHandle) {
    if !handle.is_null() {
        let _ = unsafe { Box::from_raw(handle) };
    }
}
