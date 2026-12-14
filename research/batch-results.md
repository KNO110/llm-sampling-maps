# Numerical controls for batched tree traversal

The [protocol](batch-protocol.md) specifies complete-workload comparisons. The [fixed-input diagnostic](../experiments/stream_probe.py) separates logical branch count from physical microbatch width. It gives each tested backend the same input IDs and the same parent permutation. It grows the frontier by one child per step, continues at maximum width and shrinks back to one row. The comparator evaluates the distinct prescribed prefixes one at a time in lexicographic order. Every payload contains the ordered 20 candidate IDs and their binary32 scores.

## CPU and laptop controls

The standard multi-sequence adapter uses a unified KV buffer. The isolated-stream variant gives each physical sequence its own buffer and retains the original prompt in slot zero. At a fork, one child can continue in the parent slot, while the other children receive copies. Requests are reordered into contiguous physical slot order before the forward pass. The results are returned in logical order.

| Hardware | KV | Max live paths | Physical width | Compared | Different heads | Different first candidates |
|---|---|---:|---:|---:|---:|---:|
| Linux CPU | f16 | 6 | 6 | 64 | 59 | 3 |
| Linux CPU | f16 | 6 | 1 | 64 | 0 | 0 |
| Linux CPU | q4_0 | 6 | 6 | 64 | 54 | 6 |
| Linux CPU | q4_0 | 6 | 1 | 64 | 0 | 0 |
| RTX 3050 Laptop | q4_0 | 6 | 6 | 64 | 57 | 4 |
| RTX 3050 Laptop | q4_0 | 6 | 2 | 64 | 0 | 0 |
| RTX 3050 Laptop | q4_0 | 3 | 2 | 199 | 0 | 0 |

All six-path tests used the same 479-token input and prescribed row histories. The CPU and GPU controls are independently generated. CPU context was 1,024 and the first laptop tests used 512. The 199-head test used 1,024, an initial shared path of 39 tokens and a further 50 steps at maximum width. In the first laptop test the first mismatch occurred at generated depth six, the first three-row step. This suggests testing the matvec selection rule. It does not isolate a cause without an operator-level intervention.

The [recovery test](../experiments/stream_spill.py) alternates expansion, compaction, rollback, repeated parents and a previously inactive lane. For 23 requests at 17 distinct histories, both CPU cache types and the q4_0 laptop run returned all original heads. Each trial did nine copies, ten suffix removals and 40 replay steps. CPU width one required 40 replay forwards. Laptop width two used 28. The tests use artificial branches of real candidate IDs and do not measure complete map time.

[Measurements](data/compute/) · [Totals](data/compute/report.json) · [Recomputation](../benchmarks/batch_report.py)

## Independent processes on a single RTX 4090

Each trial generated 1,024 IDs on each of four Nanbeige inputs with active reasoning. The input set was the same in all six trials. All four warmed models remained resident throughout, including when a single worker did the work. The baseline uses the same process environment. The measured interval includes requests and receiving the last result. All 24,576 payloads and sampled token IDs matched independent singleton traces.

| Active workers | Elapsed seconds in trial order | Median total IDs/s |
|---:|---|---:|
| 1 | 27.421, 27.374 | 149.50 |
| 2 | 35.579, 35.845 | 114.70 |
| 4 | 34.520, 34.411 | 118.84 |

In the order 1, 2, 4, 4, 2, 1, running separate processes reduced aggregate throughput. The experiment used the default driver configuration. It does not evaluate scheduling several sequences within a shared model graph. [Measurements](data/compute/processes.jsonl) · [Worker implementation](../experiments/processes.py)
