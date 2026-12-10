# `reflex-mcp-stdio`

Thin, self-contained Rust Model Context Protocol (`stdio`) reference server built on [`reflex-search`](../../README.md) (`ReflexRuntime`) and [`modelcontextprotocol/rust-sdk` (`rmcp` `3.12`)](https://github.com/modelcontextprotocol/rust-sdk).

Serves:
- **`you-search`** — parallel web + licensed knowledge search powered by `reflex-search` (`Gate-1` preflight, `Gate-2` unified ranking, multilingual set-shape detection, and `next_step` routing)
- **`you-extract`** — concurrent webpage & PDF extraction with SSRF protection, `128 MB` ZDR-safe LRU cache, coverage-complementary BM25 windowing, and `score_extract_relevance`
- **`you-calibrate`** — stateless `< 4 KB` `int8` `rxa1.*` System-1 adapter calibration
- **`reflex://adapters/*`** — pre-calibrated model adapter catalog & signed tokens
- **`skill://you-calibrate/*`** — SEP-2640 MCP Skills Extension (`io.modelcontextprotocol/skills`)

---

## Build & Configure

```bash
cargo build --release -p reflex-mcp-stdio
```

On first startup, `reflex-mcp-stdio` automatically downloads and SHA-256-verifies the companion Apache-2.0 checkpoint from [`huggingface.co/youdotcom/reflex-search`](https://huggingface.co/youdotcom/reflex-search) into `~/.cache/youdotcom/reflex-search/v0.4.7` (override via `S1_ARTIFACT_DIR`, or set `REFLEX_DISABLE_S1=1` for deterministic RRF-only mode).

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
- `REFLEX_ZDR`: `"1"` to enforce strict Zero Data Retention (bypasses cross-call caches and knowledge fan-out)
- `S1_ARTIFACT_DIR`: custom path to a `youdotcom/reflex-search` checkpoint directory

---

## License

- **`reflex-mcp-stdio` source code:** MIT ([`../../LICENSE`](../../LICENSE))
- **Model weights (`youdotcom/reflex-search`):** Apache-2.0
