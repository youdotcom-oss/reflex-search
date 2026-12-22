# `reflex-mcp-stdio`

Thin, self-contained Rust Model Context Protocol (`stdio`) reference server built on [`reflex-search`](../../README.md) (`ReflexRuntime`) and [`modelcontextprotocol/rust-sdk` (`rmcp` `3.12`)](https://github.com/modelcontextprotocol/rust-sdk).

Serves:
- **`you-search`** — send `query` and `intent`. Discover trusted search overrides under `tools/list` → `_meta["com.you.com/search"]`.
- **`you-extract`** — submit `requests` with a URL and `document_intent` per page or PDF. Use the returned passages and URLs for attribution. See the [request examples](../../README.md#search-then-read-only-if-needed).
- **`you-calibrate`** — returns a user-held custom adapter when calibration passes
- **`reflex://adapters/*`** — lists built-in adapters, including `identity` and caller presets

Supply a built-in slug or the returned custom `adapter_token` in `params._meta["you/adapter"]` for that call. No adapter signing secret is required. The server's API authentication is separate.
- **`skill://you-web/SKILL.md`** — optional [research and citation guidance](../../skills/you-web/SKILL.md) for agents
- **`skill://you-calibrate/*`** — optional [calibration skill](../../skills/you-calibrate/SKILL.md) and supporting files

Both skills are discoverable through the SEP-2640 MCP Skills Extension (`io.modelcontextprotocol/skills`) and readable as resources. They are not injected into prompts. See the [integration guide](../../docs/integration-guide.md) for SDK and remote MCP migration.

---

## Build & Configure

```bash
cargo build --release -p reflex-mcp-stdio
```

On Linux ARM64, opt in to the [KleidiAI BF16 kernel](../../vendor/kleidiai/README.md) with a C compiler that supports `-march=armv8.2-a+bf16`:

```bash
cargo build --release -p reflex-mcp-stdio --features youdotcom-reflex-search/kleidiai
```

Leave `EG2_BF16` unset for automatic selection. On a supported CPU, the SDK expands the encoder's signed INT8 codes once at load time and keeps them in BF16 panels. This trades roughly 130 MiB of additional weight storage per loaded engine for lower warm latency. The checkpoint, activation precision and output scales are unchanged. Set `EG2_BF16=bfmmla` before startup to compare against the built-in kernel without rebuilding. CPUs without BF16, SME-selected runs and other platforms keep their existing paths.

On Apple Silicon, opt in to Accelerate for the INT8 encoder's NEON matrix products:

```bash
cargo build --release -p reflex-mcp-stdio --features youdotcom-reflex-search/apple-accelerate
```

This keeps the checkpoint and INT8 codes unchanged. The runtime expands one weight matrix at a time into reusable per-thread scratch and applies the output scales after SGEMM. Existing SME and explicit BF16 paths take precedence. Other platforms keep their normal kernels. Accelerate manages its own threads independently of Rayon; compare warm latency and throughput at your intended concurrency.

For CPU sizing, leave `RAYON_NUM_THREADS` unset to use Rayon's available parallelism and the encoder's size-dependent pools. Set a positive `RAYON_NUM_THREADS` to pin the pool size instead (not CPU affinity). In a pod, size the pool against the process CPU quota and affinity, not the node's total core count. If multiple server processes share the quota, allow for all of them. `SYSTEM_ONE_THREADS` is not a Reflex setting.

At startup the server downloads missing [checkpoint files](https://huggingface.co/youdotcom/reflex-search) and verifies SHA-256 digests. The default directory is `~/.cache/youdotcom/reflex-search/v1.0.0`. Set `S1_ARTIFACT_DIR` for local weights or `REFLEX_DISABLE_S1=1` to explicitly select lexical extraction.

### Search and extraction

Run the server without mode flags. Issue independent searches in parallel. Each requests five results by default and returns selected whole passages in upstream web order. Pass only the compact search text to the model. For focused reads, send one to six `requests`, each with `url` and `document_intent`. See the [integration guide](../../docs/integration-guide.md).

Compatible reads of one document within a single batch share a fetch, but keep separate results, intents and citation anchors. Different fetch controls or query strings stay separate. `you/reflex.coalesced_requests` counts avoided duplicate requests when present; `pages_extracted` counts successful result slots, not billed fetches. Use `you/usage.billed` for reported upstream usage. Sans-I/O Rust hosts should dispatch `ExtractPlanState::fetch_slots()` rather than every slot.

### Example `mcp.json`

```json
{
  "mcpServers": {
    "you": {
      "command": "/path/to/reflex-search/target/release/reflex-mcp-stdio",
      "env": {
        "YDC_API_KEY": "${YDC_API_KEY}"
      }
    }
  }
}
```

Optional environment variables:
- `REFLEX_ADAPTER_PRESET`: model slug (e.g., `"glm-5.4"`, `"qwen3.8-flash"`, `"identity"`)
- `REFLEX_ADAPTER`: optional host-wide adapter override. Leave unset for request-scoped selection.

- `S1_ARTIFACT_DIR`: custom path to a `youdotcom/reflex-search` checkpoint directory

---

## License

- **`reflex-mcp-stdio` source code:** MIT ([`../../LICENSE`](../../LICENSE))
- **Model weights (`youdotcom/reflex-search`):** Apache-2.0
