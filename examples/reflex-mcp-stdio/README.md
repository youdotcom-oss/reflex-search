# `reflex-mcp-stdio`

Thin, self-contained Rust Model Context Protocol (`stdio`) reference server built on [`reflex-search`](../../README.md) (`ReflexRuntime`) and [`modelcontextprotocol/rust-sdk` (`rmcp` `3.12`)](https://github.com/modelcontextprotocol/rust-sdk).

Serves:
- **`you-search`** — submit `intent` and `sub_queries` for ranked web evidence and licensed knowledge, including Pro people and company lists. Discover trusted overrides under `tools/list` → `_meta["com.you.com/search"]` and send them in `tools/call` metadata, never in model arguments.
- **`you-extract`** — submit `requests` with a URL and `document_intent` per page or PDF. Use the returned passages and URLs for attribution. See the [request examples](../../README.md#search-then-read-only-if-needed).
- **`you-calibrate`** — stateless `< 4 KB` `int8` `rxa1.*` System-1 adapter calibration
- **`reflex://adapters/*`** — pre-calibrated model adapter catalog & signed tokens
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

On first startup, `reflex-mcp-stdio` automatically downloads and SHA-256-verifies the companion Apache-2.0 checkpoint from [`huggingface.co/youdotcom/reflex-search`](https://huggingface.co/youdotcom/reflex-search) into `~/.cache/youdotcom/reflex-search/v0.5.0` (override via `S1_ARTIFACT_DIR`, or set `REFLEX_DISABLE_S1=1` for deterministic RRF-only mode).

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
- `REFLEX_ADAPTER`: signed `rxa1.*` adapter token from `you-calibrate`
- `REFLEX_ADAPTER_HMAC_SECRET`: private HMAC key for production multi-tenant deployments
- `YDC_ZDR`: `"1"` to bypass shared page caching and knowledge fan-out. Configure service-side retention separately.
- `S1_ARTIFACT_DIR`: custom path to a `youdotcom/reflex-search` checkpoint directory

---

## License

- **`reflex-mcp-stdio` source code:** MIT ([`../../LICENSE`](../../LICENSE))
- **Model weights (`youdotcom/reflex-search`):** Apache-2.0
