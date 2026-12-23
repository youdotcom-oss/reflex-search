# Reflex Search

Reflex Search is a Rust SDK for adding web evidence tools to an MCP server. Run the included **stdio server** for a local agent or IDE, or embed the same runtime in your own **remote MCP server**. Both use the same tool definitions and response shapes.

- **`you-search`** takes one query and the evidence it should find. It preserves upstream web order and selects whole, relevant passages without running the local encoder.
- **`you-extract`** takes one to six known webpage or PDF URLs, each with its own evidence request. It returns focused passages and scores their relevance with a local CPU model. No extra LLM call is required.

Use Reflex when your agent needs **evidence to answer a question**, not full documents to ingest. You.com performs network retrieval; the SDK selects evidence and reports usage. Your host still decides which calls to make, how much to spend, and how to cite the sources. For unmodified responses or full documents, use the [You.com APIs](https://you.com/docs).

[SDK 1.1.0 is available on crates.io](https://crates.io/crates/youdotcom-reflex-search/1.1.0) and uses [model 1.0.0](https://huggingface.co/youdotcom/reflex-search/tree/071b989676c14798118e88cdbeed01e1eb8d5572).

## Run locally over stdio

From this checkout, with Rust 1.89+ and a [You.com API key](https://you.com/platform):

```sh
cargo build --release --locked -p reflex-mcp-stdio
```

Configure your MCP client to launch the binary with `YDC_API_KEY` in the child process environment. Keep the key out of prompts and tool arguments. For clients that use `mcpServers` configuration:

```json
{
  "mcpServers": {
    "you": { "command": "/absolute/path/to/reflex-search/target/release/reflex-mcp-stdio" }
  }
}
```

On first launch, the server downloads and verifies the pinned model if it isn't already available locally. Subsequent launches reuse the files. Search and page retrieval still make metered network requests. See the [stdio setup guide](examples/reflex-mcp-stdio/README.md) for preinstalled weights and CPU options.

## Build a remote MCP server

Embed `youdotcom-reflex-search` in your Rust MCP server. Preinstall the verified checkpoint, initialize one `ReflexRuntime` per process, and use it to execute `tools/call`. Serve the SDK's canonical definitions from `tools/list` rather than rewriting the schemas. Your server owns the HTTP transport, authentication, and per-client policy. The SDK does not start an HTTP server, and this checkout does not change any hosted endpoint.

See the [integration guide](docs/integration-guide.md#build-a-remote-mcp-server) for the Rust wiring, credentials, and readiness checks. If you're connecting **to** an existing remote server, check its live `tools/list` before using these examples: identical tool names don't imply identical schemas.

## Search, then read only if needed

Start with `you-search`. Put search terms in `query` and the fact to verify in `intent`:

```json
{
  "query": "HTTP Cache-Control no-cache response storage",
  "intent": "Check whether no-cache forbids storage or requires validation before reuse."
}
```

For independent facts, entities, or comparisons, issue complementary search calls in parallel within the same turn. If a search passage doesn't establish the fact, call `you-extract` with a URL and focused `document_intent`. If you already have the URL, start with extraction. Cite the passages that actually support the answer; a URL or a relevance score alone is not evidence.

In MCP, send `content` text to the model and use `structuredContent` for host processing. Don't send both representations to the model. The [tool reference](docs/mcp-tools.md) shows both tools' input and output fields, examples, and failure handling.

## Configure search and extraction

Start with the defaults: five results per search section, highlights, standard knowledge answers, and Markdown for focused reads. Use [Search Parameter Controls](docs/search-parameter-controls.md) to choose which settings the model may suggest and which your host enforces for each call. `full_page` search changes upstream retrieval; it does not return whole pages to the model.

For extraction, you can supply a caller model to select a built-in scoring preset, use `identity` for the shared scorer, or pass a compatible request-scoped custom adapter. Adapters don't reorder search results. The [integration guide](docs/integration-guide.md#adapters-and-optional-tools) explains routing and the optional `you-calibrate` tool. No skill is required to use search or extraction.

[SDK license: MIT](LICENSE) · [Model card and license](https://huggingface.co/youdotcom/reflex-search) · [Optional you-web skill](skills/you-web/SKILL.md)
