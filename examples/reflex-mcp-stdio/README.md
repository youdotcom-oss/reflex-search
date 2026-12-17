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
