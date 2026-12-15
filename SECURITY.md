# Security and privacy

## Reporting a problem

If GitHub offers **Report a vulnerability** in the repository's Security tab, use that private channel. Otherwise open an issue asking the maintainer for a private reporting channel. Include only the affected component and version in that request. Keep credentials, private data and exploit details out of public issues.

## Files and model output

- A saved map can contain full model responses, reasoning text, token IDs, task information and run metadata. A standalone HTML export contains every map selected for export. The viewer's selection JSON omits text and IDs by default.
- Open trusted copies of the viewer. To inspect someone else's results, prefer loading a data file into your own viewer. File checksums detect corruption. They do not prove who created a file or that its recorded grades are correct.
- Keep `.lsmwork` private. It can contain prompts, filesystem paths, SQLite records and top-k scores. Only resume a trusted checkpoint or run a trusted TOML configuration.
- Load inference libraries, weights and templates from sources you trust. Never run generated code directly. See the [isolated grading procedure](docs/program-checks.md).
- MCP serves the explicitly selected maps over standard input and output. It does not expose a network listener or any write tool. A connected client may forward results to a model provider. Use the [agent guide](docs/agents.md) to limit shared content.

When making a public report, reproduce it with a synthetic configuration or a reviewed example from the repository.
