# Long generations and thinking

Try `lsm growth demo:ledger --limits 16384 28162` before starting a model. The [saved two-path map](examples.md#trace-long-responses) shows how much of each response existed at both cutoffs. The original run allowed 65,536 tokens. Both outputs ended earlier.

The `[chat]` section uses the text template embedded in a trusted GGUF. The adapter passes the model's own `enable_thinking` flag. It rejects a template that renders both settings identically. This helper targets the simple system/user text templates tested here. For another template, use a fully rendered prompt. Input formatting, the generation limit, the KV format and the execution profile are part of the result.

~~~sh
python benchmarks/fetch.py models nanbeige
lsm build examples/thinking.toml
lsm status out/thinking.lsmwork
lsm snapshot out/thinking.lsmwork --partial --output out/partial.lsmap
lsm snapshot out/thinking.lsmwork --model models/nanbeige.gguf --output out/short.lsmap
lsm window out/partial.lsmap --shape numeric --output out/complete.lsmap
lsm growth out/short.lsmap
lsm resume out/thinking.lsmwork --max-seconds 1800
~~~

Run the status and snapshot commands from another terminal while the writer is running, or after it stops. These readers use a consistent committed SQLite snapshot. A snapshot before the first token cannot produce a positive complete length. The partial export needs no tokenizer. The short export reads just the vocabulary from the matching GGUF and requires the adapter revision recorded in the checkpoint. It does not initialize a forward-pass context. Supply `--limit 128` to request a specific depth. A depth beyond the shortest unresolved prefix fails explicitly.

## Two forms of complete information

1. **Fixed domain, shorter answers.** At each unresolved node the sampled prefix is already exact. The shallowest of those nodes supplies a complete answer map through its depth for the entire domain. Shorter EOG answers stay terminal. A truncation can change the grade, so this export resets grades rather than copying the original ones.
2. **Fixed answer limit, smaller domain.** Intersect the original map with a box that is disjoint from all unknown regions. Every retained setting has an actual EOG or token-limit answer. The output includes its parent domain, ordinal bounds and original unknown count.

An incomplete parent remains incomplete. Neither operation makes up an answer for an unresolved point. Avoid inferring progress in wall time from coordinate coverage. One remaining branch can still require many generated tokens.

On a complete map, `lsm growth` or `m.growth([16,32,64])` counts visited prefixes, distinct answers and terminated settings for shorter limits. Sort the complete token sequences lexicographically. If a sequence shares its first $h$ tokens with its predecessor, its prefix nodes through depth $h$ have already been counted. For a sequence of length $n$ and a cap $d$, add $\max(0,\min(n,d)-h-1)$ nodes, taking $h=-1$ for the first sequence. This works because every lexicographic block sharing a prefix is contiguous. The final depth count is checked against the actual traversal in the study scripts. This analysis does not estimate wall time.

## Window choices

- `radius` keeps the largest certified open ball centered at the anchor under the normalized max norm. This is the default.
- `numeric` optimizes the six faces independently for maximum numeric measure. Explicit grids have uniform point weights. The objective uses the **parent's** rounding cells, including midpoint cuts at the new endpoints.
- `points` maximizes the number of representable parameters. This can favor very small min-p coordinates. It does not maximize real-valued width.

For a nonradial search, the window metadata reports whether maximality was proved, the objective attained and an upper bound. An optional `--max-seconds` limits the search after preprocessing. The resulting window always has complete coverage even if the optimization stops early. Selecting a window requires a known anchor. Its output uses new axis spans, so distance percentages measured inside the window are generally different from percentages in the original domain.

## Planning a run

For a job that may be relaunched by a supervisor, run `lsm build experiment.toml --resume-if-exists` with an explicit output checkpoint. The same command starts a new calculation when the directory is absent and reads the last committed tree when present. The prompt, identity and stored configuration must match. A changed seed or a damaged directory fails closed. The Python entry points accept `resume_if_exists=True` with the same semantics. Elapsed-time limits apply per attempt. Prefix limits count the cumulative total. Keep a separate absolute deadline for the full allocation.

A strict traversal uses the same fixed single-sequence context for every branch. `strategy="progressive"` prioritizes the closest pending region, breaking equal distances in favor of a deeper prefix. Standard `dfs` is suitable for a finite grid intended to run to completion. `volume` visits large regions first but can incur many expensive KV restores. A strict checkpoint can change traversal order on resume with `--resume-order prefix_order`. It keeps the original model and sampler identity.

Leave `max_nodes` unset for an unrestricted prefix count. Set an elapsed time and explicit resource budgets. The node count is a diagnostic. When work is interrupted, resuming may require recomputing a prefix to restore its KV state. The writer stores internal nodes as parent links and token IDs, avoiding a complete copy of the sequence per archived step. A direct single-child transition sends only the next token and its depth across the Python/C++ boundary.

Use [recorded heads](replay.md) to expand a finite grid or a completed window onto a larger domain. With a matching numerical environment, `lsm replay` reads the last transaction without any model calls. The resulting map records every unresolved area.

In the viewer, choose the scan icon next to **Verdict** to inspect a magnified slice. A and B select the full reference and alternative settings. For a joint change, the remaining buttons modify one coordinate of A at a time. Use ↑ and ↓ in a coordinate field to move by one binary32 step or one element of a grid. The distance shown in this view uses the axes of the loaded map. A separately saved window has its own normalization.

## Three different observables

A generated token difference may occur inside a thinking block. The final visible answers may be identical, and distinct answers may still pass the same tests. The viewer reports token, final-text and verdict changes separately for marked thinking maps. Newlines and leading/trailing whitespace are stripped at the outer boundary of a final response. Internal whitespace is preserved.

- An open block with no closing delimiter has no final response.
- A block containing only whitespace is marked empty. A template switch does not establish that the model produced substantive reasoning.
- A length-capped output has an exact token sequence under its cap but is not assumed to be a completed solution.
- A final-text grade requires a terminal response. Skipped, missing, timed-out and failed infrastructure checks are not interpreted as wrong answers.

~~~python
from sampling_maps import Domain, LlamaCpp, MapBuilder, Checker, FinalChecker

model = LlamaCpp("models/nanbeige.gguf", context=18432)
prompt = model.render_chat("What is 37 times 9?", system="Give a final integer.", thinking=True)
builder = MapBuilder(
    model, Domain(), strategy="progressive", thinking=True,
    checker=FinalChecker(Checker("integer", 333), opened=prompt.endswith("<think>\n")),
)
m = builder.build(prompt, top_k=20, seed=42, max_tokens=16384,
                  anchor=(0.6, 0.95, 0), max_seconds=600,
                  checkpoint="reasoning.lsmwork")
window = m.completed_window(shape="numeric")
if window is not None:
    window.save("complete-window.lsmap")
~~~

Full recorded token sequences and model text may contain sensitive material. The viewer defaults to the final answer in thinking mode. The underlying map, token IDs, exported selection and working directory are still sensitive. Keep them private until reviewed.
