# Numerical limits and trial exclusions

The [timing register](run-table.md) includes all measured runs. Only comparisons with matching maps and ordered candidate scores contribute a speed ratio. This page explains the excluded comparisons, observed resource limits and costs of alternative search strategies.

| What was checked | Practical consequence |
|---|---|
| **Numerical agreement** | Changing the batch or cache layout can change candidate scores. Verify each new workload against the single-sequence reference. |
| **Coverage** | A time or prefix budget can leave parts of a wide domain unknown. [Use a complete window](../docs/long-runs.md) when a smaller range is sufficient. |
| **Output length** | Every setting can have a recorded output even if the model reaches its generation cap. [Check termination and answer grades separately](thinking-results.md#longer-ledger-control). |
| **Search cost** | Replaying prefixes and maintaining a search queue can cost more than building the map. Compare total time for the same query. |

## Longer runs and wider batches

* **Qwen4, HumanEval/76.** On the first [wider box](data/compute/trials/fastbox76.json), ordered candidate scores differed at 815 of 10,617 common prefixes. The first difference appeared at depth 1,858 after a prompt of 206 tokens. The trial returned 16 histories and the reference returned 13. We excluded the 38.59 s trial from speed ratios. The same nominal 12-lane settings had matched on the earlier 27-point grid. A [later trial with vector scoring](data/compute/verified/pickervec.json) matched all 17,404 prefixes on the wider box.
* The first [dynamic allocation trial](data/compute/trials/grow115.json) could not restore native states after the stream count changed. A subsequent [layout guard](data/compute/trials/grown115.json) rejected the incomplete header interpretation. Both traversals used the safe replay path for 45,148 tokens. They took 129.55 and 126.98 s, without changing any answer. The later implementation checks the outer magic, original slot, stream count and empty trailing descriptors, then verifies each reconstructed state byte for byte. It took [73.00 s](data/compute/trials/resize115.json) on the same input.

* **Ledger grid.** The [16,384-token build](data/compute/trials/fastledger.json) covered all 27 settings. Of the 21 distinct outputs, 20 stopped at the token cap. The [timing comparison](throughput-extension.md) measures the cost of constructing that map. The separate [long-generation check](thinking-results.md#longer-ledger-control) followed two paths to their end tokens in a smaller region.
* Reserving eight extra Qwen4 device states on the tested 4090 exceeded the 90% memory policy during initialization. The run did not start. Six extra states fit. The shared-pool and host-state experiments use separate memory policies.
* The first [15-row Qwen4 forward](data/compute/trials/all15q129.json) took 40.55 seconds to build. It produced 14 answers instead of 15, with all 27 point labels different. Among 1,047 common prefixes, 109 had different ordered payloads. The first appeared at depth 145 as the number of active histories rose from eight to ten. No acceleration is credited to this run. The [five-row physical forwards](data/compute/trials/pool15q129.json) at the same live capacity passed every comparison.
* In the [striped projection sweep](data/compute/proj37.jsonl), the new implementations retained all 394,174,464 tested output words, including repeated measurements. Dividing the final reduction among four warps increased shared-memory traffic and usually took longer. For Q4_K with inner dimension 3,072 at 12 columns, the ratio of the original adaptive kernel time to the striped time was about 0.85.
* The [shorter value loop](data/compute/width37.jsonl) changed 512 of the 4,585 score payloads checked before the first failed measurement window. The [unmodified loop control](data/compute/width-same.jsonl) had no discrepancy. Restricting only the key loop passed a [23,312-payload sweep](data/compute/width-key45.jsonl) and the [whole 115 map](data/compute/trials/query115.json), but took 67.12 s compared with 66.96 s in the combined baseline. This comparison does not establish a timing benefit. Forcing a single fused multiply-add at each value update did not fix the abbreviated loop. See the [ablation script](../experiments/cuda/ordering.py).

[Study results](results.md) · [Raw tables](data)

## When batch size changed the output

On Nanbeige and Qwen3, three original tasks per model and two repetitions, level-order execution gave these totals. A batch size indicates the maximum active sequence count. The model may see fewer sequences when the frontier is small. Width one used the strict DFS reference.

| Capacity | Time, s | Identical whole maps / 12 | Identical anchor sequences / 12 |
|---:|---:|---:|---:|
| 1 | 11.86 | 12 | 12 |
| 2 | 16.59 | 0 | 4 |
| 4 | 12.50 | 0 | 6 |
| 8 | 9.61 | 0 | 2 |
| 16 | 8.02 | 0 | 4 |
| 32 | 6.55 | 0 | 2 |
| 64 | 5.48 | 0 | 2 |

Deepest-frontier execution took 5.30 s at width 64, again with zero matching whole maps. At width two it matched two whole maps. This is not a speedup of the strict task. Host storage and KV layout, dispatch choices, numerical precision and batching can all affect logits. [Level order](data/batch.jsonl) · [Deepest frontier](data/frontier.jsonl)

In controlled short-prefix probes, duplicate continuations, repeated evaluation, reordered rows, rollback and replay each reproduced the same head in 72 of 72 within-geometry comparisons. Only 7 of 72 comparisons between a batch and a singleton agreed bitwise. Even singleton evaluation under a changed context geometry matched the original single-sequence head in only 48 of 96 comparisons. This is evidence against assuming numerical invariance. The tests do not isolate every possible cause or prove the correctness of cache reuse on other architectures. [Diagnostic records](data/diagnostics.jsonl)

## When building the full map took less time

On 80 development maps the initial global priority search visited 15,280 prefixes and replayed another 37,595 tokens. Its 112.61 s exceeded 40.50 s for complete construction. An interleaved comparison on the same tasks measured 111.82 s for global priority, 46.88 s for bounded DFS and 41.26 s for a complete map with its verdict query. Bounded DFS eliminated the replayed tokens, but the queue and distance calculations still cost time. Only two cases had changing verdicts. The default verdict traversal is bounded DFS. The original global priority strategy remains available. [Scheduler trials](data/schedules.jsonl)

The checker-specific optimization in the follow-up requires a proof that a prefix cannot change its grade. It will save little work if the grade depends on the final token or if almost every prefix remains valid. It cannot safely skip arbitrary program execution or semantic grading.

## Identical outputs can conceal changes after a branch copy

On a 45-point Qwen3.5-2B CPU grid the ordinary one-path provider and the same provider with two unused sequence slots agreed on all 71 head payloads. Activating whole-sequence copies changed 33 payloads, including the ordered candidate IDs. The largest observed difference among common logits was about 0.94. All 45 terminal labels still agreed. This excludes the variant from strict operation. The test isolates an effect associated with use of the copy path, without identifying its internal cause.

The analogous Qwen4-35B-A3B test matched all 42 payloads and 45 settings, avoiding 16 replayed tokens. The prompts and length limits were chosen for a short functional check. These two observations cannot establish correctness or speed on other workloads. [Qwen3.5 CPU](data/thinking/branch35.jsonl) · [Qwen4 CPU](data/thinking/branch4.jsonl) · [Procedure](state-protocol.md)

Repeating the Qwen3.5 experiment with [one](data/thinking/auxslot1.jsonl), [three](data/thinking/auxslot3.jsonl) or [four](data/thinking/auxslot4.jsonl) extra slots gave zero head differences on the same prompt and seed. The two-slot configuration with replacement changed 33 heads and replayed seven tokens. A [two-slot variant that skips overwrites](data/thinking/noevict2.jsonl) replayed eight tokens and matched all 71 heads. This is a counterexample to treating slot count as a simple monotone trade-off. The default experimental policy now avoids overwriting a live slot. Revisiting the same test after a change is an in-sample check. Keep the independent seed series separate.

## Algebraically equivalent softmax formulas can change the map

On a measured programming case the native selected rank changed 53 times across 256 adjacent temperatures at one shared score head. Reordering subtraction and division, or switching the diagnostic computation to binary64, produced just one transition on that head. The [full case and controls](interaction.md) show why moving temperature scaling after maximum subtraction is incompatible with the strict profile.

## Coverage can be low for long sequences

The full range at a 2,048-prefix cap covered only about 1.20% of binary32 settings at 64 tokens for the catalog prompt and 0.28% for the multilingual prompt. With the same budget at 2,048 tokens the covered fractions were approximately 1.31 × 10⁻¹¹ and 3.64 × 10⁻⁹. Counting bit patterns gives a different result from measuring geometric width. Neither number is an estimate of answer quality. [Scaling rows](data/scaling.jsonl)

The two complete 2,048-token narrow maps in the initial length experiment each had one answer. Two later nontrivial maps deliberately straddled a change identified on the anchor trajectory. Their completion does not imply that wide maps of comparable length are tractable.

On six longer disabled-template programming and mathematics grids, exact offline expansion onto the full domain recovered between 0.067% and 3.616% of numeric volume. All six grade radii remained bounded. A recorded grid can prove much more than its sampled points, but it does not supply unseen trajectories. [Measurements](replay.md)

## Experiment log

| Observation | Response |
|---|---|
| A long prompt plus 2,048 outputs did not fit the pilot context of 3,072. | Preserve the first 38 successful calls. Repeat all four long trajectory checks at 6,144 context slots. [Pilot](data/pilot.jsonl) · [Repeat](data/pilotlong.jsonl) |
| The first 64-way test reserved 65 sequences including the prompt but only 64 possible outputs. llama.cpp aborted during initialization. | Preserve the smaller-width results. Reserve a 128-output batch when 65 sequences are required. Rerun the full comparison. [Original attempts](data/batch-initial.jsonl) |
| A finite-grid harness used an inverted top-p interval. | Domain validation rejected it before collecting results. Correct the upper endpoints and rerun the native grid and top-k studies. |
| In-memory profile tuples compared unequal to arrays after JSON round-trip. | Compare canonical serialized profile values. Verify that true profile changes still fail. Repeat the recovery study. |
| One held-out map reached 3,072 prefixes. Six searches hit 24 s, all for seed 65537. | The difficult map was stopped at 2,048 prefixes in a new run, restored, and completed at 4,261. Every region agreed with the uninterrupted run. All six renewed searches agreed with their full maps. [Recovery](data/recovery.jsonl) |
| One additional weight-profile search reached its 20 s limit. | The corresponding complete map and its offline query are available. The censored duration stays in the raw table. [Weight profiles](data/quantdev/summary.jsonl) |
| A Ukrainian task stopped after 5,000 nodes, then a separate volume-first attempt stopped after 420 s at 10,744 nodes. | The latter checkpoint resumed in lexicographic prefix order. The final map covered 18,332 prefixes. The two incomplete files were retained. [Extension](data/uk-partial.json) · [Final](data/uk-resumed.json) |
| Native device top-k did not always return sorted scores. | Sort the returned candidate pairs, retain a guard candidate for tie detection, and mark device selection experimental. [Host comparison](data/device.jsonl) |
| The Qwen4 tokenizer marked the reasoning delimiters as control tokens. Default detokenization omitted the close marker. | The original grade was unavailable. Restore only the two reasoning delimiters, verify the difference in a vocabulary-only pass and rebuild on the GPU. All token IDs, geometry and corrected text agreed. [Evidence](data/thinking/qwen4-decoder.json) |
| A local edit changed the grading recipe digest between the two machines during live search. | Reject responses from the different version. The first request waited 70.80 s before the pinned version returned a verdict. Retain the timing and repeat the entire search with a fresh exchange. [Both runs](interaction.md) |

## Which results transfer to another workload?

- The original tasks were reused for arithmetic and implementation checks. They are not independent replications of the method's usefulness. Several later performance studies also share prompts.
- The initial held-out and follow-up checks compare an integer-output protocol at short limits. A low pass rate can make prefix rejection easier. The [longer programming study](code-holdout-results.md) uses a separate test suite for each task.
- Tokenization, prompt formatting, EOG handling, RNG conversion and quantization all matter. A shared seed across different execution profiles does not imply a shared answer.
- The reported timings are from a single rented host and local development machines. Package compilation, VM activity, CPU scheduling and concurrent non-inference work can affect wall-clock observations. Process-local calibration is excluded from warmed comparisons. It can dominate a short one-off job.
- The [numerical profile](../docs/numerics.md) fixes the sampler and arithmetic. Penalties, grammar changes and speculative rejection can alter token choices. A new platform, arithmetic implementation or fast-mode kernel requires its own agreement check.

## Parallel execution without operator changes

On four fixed 1,024-token trajectories the tested two- and four-process configurations took longer than a single active process on the RTX 4090, with all four models resident. The isolated-stream CPU and RTX 3050 controls also show that a successful KV transfer test does not guarantee bitwise agreement when several rows are processed in the same forward. [Counts and timings](batch-results.md) · [Study design](batch-protocol.md)

## Reordering the activation fragments

The [144 MiB projection sweep](data/compute/proj24.jsonl) isolated a failure in the optional Q4_K activation-fragment path (bit 128). It was excluded from full-map measurements. For the 3,072-wide product with eight columns the variant changed 424,279 output values on its first trial, with a maximum absolute error of 0.00390625. The two-row implementation without the reorder changed zero and took less time. The compiler-generated PTX of the first reordering path rounded the high component's product first and fused the low product with that result. The original loop accumulated the low component first. This difference is testable by explicitly selecting the order of fused operations.
