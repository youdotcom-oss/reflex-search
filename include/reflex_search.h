/*
 * MIT License — Copyright (c) 2026 You.com
 *
 * C-ABI interface for `libreflex_search` (shared library built from `reflex-search`).
 *
 * Supported `op` strings for `reflex_search_call`:
 *   - "tool_contracts"  — project tool schemas for MCP, OpenAI Chat, OpenResponses, or Anthropic
 *   - "search_plan"     — Gate-1 preflight, ZDR/dedupe normalization, & upstream request plan
 *   - "search_reduce"   — Gate-2 unified ranking, coverage, set-shape detection, & next_step routing
 *   - "extract_plan"    — SSRF validation, PublicPageLru lookup, & upstream extract plan
 *   - "extract_reduce"  — BM25 dual-windowing, intent relevance scoring, & recovery hints
 *   - "calibrate"       — stateless `< 4 KB` `int8` `rxa1.*` System-1 adapter fitting
 *   - "bm25_window"     — standalone intent-centered BM25 window selection
 *   - "decide_batch"    — direct `/v1/systemone_batch` evaluation on `S1Engine`
 *   - "list_adapters"   — list built-in model adapter resource descriptors
 *   - "read_adapter"    — read & sign a `reflex://adapters/*` resource
 *   - "resolve_adapter" — verify/resolve an inbound `X-YDC-Adapter` token or model slug
 *   - "read_skill"      — read embedded `skill://you-calibrate/*` documentation
 *   - "plan_weights"    — sans-I/O download plan & SHA-256 manifest for `youdotcom/reflex-search`
 *   - "last_error"      — retrieve the most recent error message on this process
 */

#ifndef REFLEX_SEARCH_H
#define REFLEX_SEARCH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ReflexSearchHandle ReflexSearchHandle;

/**
 * Loads a `ReflexSearchHandle` from a `youdotcom/reflex-search` checkpoint directory.
 * Passing `path_ptr == NULL` or `path_len == 0` creates a deterministic RRF-only handle
 * without loading `S1Engine` weights.
 *
 * Returns `NULL` on error (inspect via `reflex_search_call(NULL, "last_error", ...)`).
 */
ReflexSearchHandle *reflex_search_load(const uint8_t *path_ptr, uint64_t path_len);

/**
 * Executes a UTF-8 JSON operation (`op_ptr`/`op_len` and `req_ptr`/`req_len`), writing the
 * UTF-8 JSON response byte length to `*out_len` and returning a heap buffer that MUST be
 * freed with `reflex_search_buf_free(ptr, *out_len)`.
 *
 * Returns `NULL` on error (with `*out_len == 0`).
 */
uint8_t *reflex_search_call(
    ReflexSearchHandle *handle,
    const uint8_t *op_ptr,
    uint64_t op_len,
    const uint8_t *req_ptr,
    uint64_t req_len,
    uint64_t *out_len
);

/**
 * Stateless convenience helper projecting tool contracts without a `ReflexSearchHandle`.
 * Free the returned buffer with `reflex_search_buf_free(ptr, *out_len)`.
 */
uint8_t *reflex_search_tool_contracts(
    const uint8_t *req_ptr,
    uint64_t req_len,
    uint64_t *out_len
);

/**
 * Frees a byte buffer returned by `reflex_search_call` or `reflex_search_tool_contracts`.
 */
void reflex_search_buf_free(uint8_t *ptr, uint64_t len);

/**
 * Frees a `ReflexSearchHandle` returned by `reflex_search_load`.
 */
void reflex_search_free(ReflexSearchHandle *handle);

#ifdef __cplusplus
}
#endif

#endif /* REFLEX_SEARCH_H */
