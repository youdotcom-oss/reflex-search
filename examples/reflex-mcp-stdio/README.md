# `reflex-mcp-stdio`

The local MCP server for [`reflex-search`](../../README.md). An MCP client launches it as a subprocess over stdio. To serve clients over HTTP, [embed the SDK in a remote MCP server](../../docs/integration-guide.md#build-a-remote-mcp-server) instead.

`tools/list` returns the SDK's canonical input and output schemas. The [tool reference](../../docs/mcp-tools.md) shows how to call `you-search` and `you-extract` and interpret their responses. The server also exposes `you-calibrate` for trusted workflows, built-in adapter resources, and optional [you-web](../../skills/you-web/SKILL.md) and [you-calibrate](../../skills/you-calibrate/SKILL.md) skills. Skills are discoverable via MCP and are not injected into prompts.

Set per-call [search controls](../../docs/search-parameter-controls.md) in `params._meta["com.you.com/search"]` and optionally select an adapter with `params._meta["you/adapter"]`. Adapter selection is separate from API authentication.

---

## Build & Configure

```bash
cargo build --release --locked -p reflex-mcp-stdio
```

Configure the client to launch `target/release/reflex-mcp-stdio` by absolute path. Inject `YDC_API_KEY` through the client's environment or secret configuration; never put it in a tool argument. See the [README quickstart](../../README.md#run-locally-over-stdio) for a sample client configuration.

At startup the server downloads missing [checkpoint files](https://huggingface.co/youdotcom/reflex-search) and verifies SHA-256 digests. The default directory is `~/.cache/youdotcom/reflex-search/v1.0.0`. Set `S1_ARTIFACT_DIR` for preinstalled weights or `REFLEX_DISABLE_S1=1` to explicitly select lexical extraction.

### Optional CPU tuning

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

### Optional adapter defaults

- `REFLEX_ADAPTER_PRESET`: default built-in slug (e.g., `glm-5.4` or `identity`).
- `REFLEX_ADAPTER`: default custom adapter token. Leave unset to pass tokens per request instead.

---

## License

- **`reflex-mcp-stdio` source code:** MIT ([`../../LICENSE`](../../LICENSE))
- **Model weights (`youdotcom/reflex-search`):** Apache-2.0
