# Study protocol · 2026-12-14

This document fixes the questions and primary comparisons before collecting new results. Preserve revisions in Git. Report exploratory analyses separately. Archived Nanbeige tasks are development data.

## Reference

Use the exact submitted prompt tokens, model digest, tokenizer, engine revision, compiler, host math library, hardware, device placement, context, KV type, batch geometry, filter order and RNG profile of each run. The first target is Nanbeige4.3-3B Q4_K_M (SHA-256 `13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8`) under llama.cpp `88405c1afe4557e6e90e078650d94d61a3a568aa`. Use top-k 20, top-p then min-p, temperature last, inverse CDF selection, one double draw per token, native EOG and an explicit token cap. No penalties, grammar or speculation. Strict runs use one sequence at a time. Measure experimental batched runs separately.

Use the binary32 box [0.5, 1.5] × [0.9, 1] × [0, 0.1] around (1, 0.95, 0.05), with endpoints rounded to binary32. Use the maximum absolute displacement divided by the corresponding numeric axis span. Ignore fixed axes. Compare token IDs including termination separately from pass/fail. Only compare verdicts on tasks with deterministic checkers. Preserve missing, invalid, timeout and infrastructure-error states. Record the nearest witness, first differing position (zero-based), and any residual uncertainty.

## Primary comparisons

1. **Missed changes.** Compare exact witnesses with a Cartesian grid of 3, 5 and 9 values per axis, random and scrambled Sobol points at equivalent budgets (always add the anchor). Report no-witness counts and strictly overestimated radii separately. Include adaptive refinement as a heuristic. Report exact nearest changes in representable coordinates and their distance in numerical units. A one-ULP difference and an operationally large difference have different interpretations.
2. **Cost of certification.** For the same inputs compare single-trajectory token analysis, nearest-verdict search and complete construction. On tractable finite domains compare with exhaustive single generations, shared prefill and grouped-prefix evaluation. Separate cold initialization, numerical scans, model work, classification, grading, transfer, storage and end-to-end time. Do not assign equivalence to a heuristic or a different sampler.
3. **Repeated access.** Time construction, open and 1, 10, 100, 1,000 and 10,000 point queries. Compare with measured independent generation and cached-prefix alternatives. Report break-even only for matching tasks and positive marginal savings. No extrapolation from the cardinality of a float domain.
4. **Transfer.** Compare the token and verdict radii for one seed with the proportion correct over the other seeds on the same task. Evaluate across tasks, stratified by model and task family. Use the first listed seed as the predictor. Report association with uncertainty and held-out task counts. Do not use radius to recommend a global hyperparameter setting without validation.

## Design

The eight seeds are 42, 71, 137, 2027, 8191, 65537, 409013 and 104729. Record additional seeds before extending to 32. Use caps 16, 32, 64, 128, 256, 512, 1024 and 2048. Record actual lengths and EOG frequency. Probe top-k 1 through 128 and vary quantization, KV precision, input length and parameter ranges independently. Start with one prompt per treatment for engineering checks. Do not use those prompts in a confirmatory experiment.

Compare a minimum of four model families where hardware permits. Keep weight and runtime licensing separate from the software license. Use new arithmetic, structured output, classification, multilingual and completion tasks with pinned inputs. Keep a separate held-out set. Include GSM8K, MATH-500 and code tasks only with licensed local data and an appropriate checker. Run generated programs only inside an isolated disposable environment with no network or access to project files.

Warm the model and interleave paired methods in seeded order. Report raw counts, median and quantiles, totals, peak memory, node counts by depth, number of boxes, distinct answers, residual volume and all failures. For paired estimates resample tasks with replacement 20,000 times using PCG64(409013), retaining dependent seeds and profiles together. Report 2.5% and 97.5% quantiles. Avoid statistical inference on single prompts, and separate incomplete or censored runs from completed comparisons.

## Limits

The initial rented GPU allocation is capped at 12 elapsed hours, including setup while allocated. Start with 0.5 h reproduction and 1.5 h growth measurements. Re-estimate feasible comparisons after the pilot. Allocate up to 2.5 h each to compute optimization, model variation and long runs, 1.5 h to independent controls and 1 h to contingencies. Preserve incomplete runs. No automatic extension. Distinguish wall time under allocation from device utilization. Local development data are outside this allocation.

## Allocation amendment

A separate four-hour final allowance was authorized after approximately 9 h 23 min of the original allocation. It replaced the remaining time. It did not restart or discard any per-task timeouts. The original task cohorts, negative results and failed controls remain in the reports. The extended allocation prioritizes the Qwen4 hybrid executor and the full wall time of identical long workloads. Reserve part of the final allowance for transferring and verifying private records.
