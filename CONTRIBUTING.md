# Contributing

Reflex Search is a Rust SDK and reference MCP server for finding and extracting web evidence. See the [README](README.md) for setup and the [MCP tool reference](docs/mcp-tools.md) for the public contract.

## Pull requests

We do not accept pull requests from outside contributors. If you find a problem or want to suggest a change, please [file an issue](https://github.com/youdotcom-oss/reflex-search/issues/new/choose) instead. Maintainers use pull requests to review proposed code changes.

## Issues

1. Search [existing issues](https://github.com/youdotcom-oss/reflex-search/issues) for duplicates.
2. Choose **Bug report**, **Feature request**, or **Integration request**.
3. Include the SDK or server version (or commit SHA), OS and architecture, and whether you use the Rust SDK, C ABI, stdio MCP, or remote MCP. For MCP issues, include the client and version; for remote issues, identify the endpoint without credentials or sensitive query parameters.
4. Include a minimal reproduction and relevant redacted output. Do not post API keys, adapter tokens, private URLs, or personal data.

For account, billing, or API-key help, contact [support@you.com](mailto:support@you.com).

## For maintainers

- Keep `src/schemas.rs` and `src/tool_specs.rs` authoritative for tool schemas. Update the examples and docs when a public contract changes; do not hand-maintain a parallel MCP schema.
- Run `cargo fmt --all --check`, `cargo check --locked --no-default-features`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, and `cargo test --locked --workspace --release --features test-hooks`. For model-backed changes, also run the [checkpoint tests](.github/workflows/ci.yml) with verified weights and `REFLEX_SKIP_WEIGHT_TESTS=0`.
- Use conventional commits such as `fix:`, `docs:`, `test:`, and `ci:`. Follow the [review guidelines](.agents/skills/review-guidelines/SKILL.md) for regression coverage and compatibility checks.
- Before publishing a release, verify that `cargo package --locked -p youdotcom-reflex-search` builds and that the packaged README describes the release correctly. Publish the SDK crate and tag the exact source commit. The included stdio example is built from source; model releases are separate.
