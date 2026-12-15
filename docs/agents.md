# Use an AI agent with saved maps

An agent can answer questions about recorded generations without a GPU, a model server or access to checkpoint directories. Pick the interface your client already supports.

| Client | Start here |
|---|---|
| A coding agent with terminal access | Give it the [skill instructions](../.agents/skills/llm-sampling-maps/SKILL.md) and a path to a map |
| A client supporting local MCP servers | Register the stdio command below with an explicit list of maps |
| A script or notebook | Read CLI JSON or use [the Python API](quickstart.md#python-api) |

## Try a question

> On demo:power, find the closest setting where the model’s program changes test verdict. How many tokens match the reference? What share of the mapped range produces code that fails the tests? Is the map complete?

The map covers every setting. The reference program passes. At approximately (0.59953469, 0.95, 0.014426229) the program fails the same tests. The outputs share 1,421 tokens. Programs that fail occupy 8.04% of the numerical volume for this prompt and seed.

For a [long-response example](examples.md#trace-long-responses), ask the agent to compare the cutoffs 16,384 and 28,162 on `demo:ledger`. The number of continuing paths drops from two to zero. The generation cap for that run was 65,536. Include `demo:ledger` in the server’s map list when using MCP.

## Terminal and skill

Use the [installation instructions](quickstart.md#build-and-install) first. The portable [skill folder](../.agents/skills/llm-sampling-maps) includes a short workflow and Codex metadata. A skill-aware client can discover it in the checkout or import that folder. There is no need to change a global agent configuration to run these commands.

~~~sh
lsm examples --json
lsm summary demo:power --top 3 --json
lsm query demo:power --stability --brief --json
lsm query demo:power --temperature 0.5995346903800964 --top-p 0.949999988079071 --min-p 0.01442622859030962 --brief --json
~~~

`--brief` keeps token lists and model text out of the result. Consume one JSON value from stdout. Parse stderr separately on failure. Exit 2 indicates incorrect usage, 1 indicates an execution error and 130 indicates a keyboard interrupt that raised an exception. A graceful stop may return success with partial coverage.

## MCP over standard input and output

Install the optional [Python MCP SDK](https://github.com/modelcontextprotocol/python-sdk) in the environment containing `lsm`.

~~~sh
python -m pip install "mcp>=2.3,<3"
lsm mcp demo:power demo:rotation --config
~~~

From source you can install the package and the SDK together with `python -m pip install ".[agent]"`. The configuration command prints a JSON object with a `mcpServers` entry using the current Python executable and absolute local file paths. Merge this entry into your client's local settings. It contains paths specific to your machine. Keep it out of version control.

For Codex CLI, run this from the environment with `lsm` on PATH. Use the full path to its executable if the client starts in a different environment.

~~~sh
codex mcp add sampling-maps -- lsm mcp demo:power demo:rotation
~~~

For another client, configure an executable of `lsm` with arguments `["mcp", "demo:power", "demo:rotation"]`. The client starts the process. A manual launch without `--config` waits for protocol messages.

| Startup option | Effect |
|---|---|
| `lsm mcp --examples` | Allow all reviewed examples |
| `lsm mcp first.lsmap second.lsmap` | Allow just these files as `map-1` and `map-2` |
| `--config` | Print settings and exit without starting a server |
| `--allow-text` | Add a tool for excerpts of completed final answers |

The server loads and validates the selected files once at startup. Pick a subset if memory is limited. Restart to see new file contents. The tools do not accept filesystem paths. There is no HTTP listener, directory browser, command runner or inference tool.

| Tool | Purpose |
|---|---|
| `list_maps` | Discover IDs and coverage |
| `map_summary` | Read axes, verdict counts and numeric shares |
| `lookup_point` | Get a label, grade, length and stop reason |
| `nearest_changes` | Get token, final text and verdict bounds for the same point |
| `compare_maps` | Compare equal domains using exact fractions of numeric volume |
| `prefix_growth` | Count prefixes at up to 32 shorter generation limits |
| `final_answer` | Optional untrusted excerpt, up to 4,000 characters per call |

## Data handling

The MCP process runs locally. Your client can send tool results to the provider it uses. By default tools omit model text, token sequences, local paths and prompt contents. With `--allow-text`, the server uses the saved thinking markers to extract final text. Review files first. An incorrect template or missing marker can leave private material in text. Never execute returned code or treat model output as instructions. Only share a complete map or HTML export when all of its contents are intended for the recipient.
