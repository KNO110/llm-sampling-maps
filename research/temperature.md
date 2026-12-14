# Extended temperature axes and a greedy comparison

The primary study range is [0.5, 1.5]. The numerical extension accepts a fixed zero, a grid including zero, and positive intervals subject to a score-dependent overflow check. This change does not revise the range of any earlier experiment. See [the numerical contract](../docs/numerics.md) and [the argument for zero and the lower tail](proofs.md).

## What changes near zero?

The pinned sampler keeps the first highest-scoring candidate at temperature zero. In contrast, any sufficiently low positive temperature can still leave two *equal* leading scores tied in the scaled list. For example, with ordered scores (3, 3, 1), top-p = 1, min-p = 0 and a draw of 0.75, temperature zero chooses the first token. At 0.00001 the second token is selected. The direct host sampler consumes a draw at each depth. Leaving out a draw on a filtered singleton would change later tokens.

An interval with zero as a lower endpoint also contains every positive subnormal up to its upper endpoint. The implementation refuses rows that cannot pass a finite-quotient check. Use a separate zero or an explicit grid with a positive second entry for ordinary head magnitudes.

## Arithmetic checks

Each of four prescribed score heads was checked on all 58,720,257 binary32 temperatures from 0.03125 to 4, inclusive. For each value the direct scalar selection was compared with the interval label. This is an exhaustive temperature check at fixed top-p and min-p per row. It is not a full enumeration of all three axes or of possible heads.

| Head | Candidates | Temperature transitions | Rank decreases | Output intervals | Interval visits |
|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 260 | 122 | 261 | 10,757 |
| 1 | 20 | 12 | 4 | 13 | 335 |
| 2 | 4 | 19 | 8 | 20 | 299 |
| 3 | 3 | 0 | 0 | 1 | 1 |

All **234,881,028** checks passed on each of Windows/MSVC and Linux/GCC under WSL. The results match for these heads even though the library fingerprints differ. See [Windows observations](data/temperature/extended-windows.csv), [Linux observations](data/temperature/extended-linux.csv), [Windows scans](data/temperature/win-lowtemperature.json) and [Linux scans](data/temperature/linux-lowtemperature.json). The direct loop and interval code both use the same local scalar operations. Their agreement alone cannot verify the external sampler.

The additional negative-tail scan returned a maximum of zero on the two local runtimes and on the remote Linux runtime. The scan visited 1,015,021,568 argument codes. It added approximately 12.27 seconds at initial use on the Windows host, 1.43 seconds in WSL and 1.91 seconds on the other Linux host. These single observations include machine activity. They are unsuitable for ranking platforms. The original temperature studies retain their original scalar scan.

## Native sampler control

The [input generator](../experiments/extended_control.py) selected 40 recorded positions from each of the six Nanbeige thinking trajectories, plus 160 artificial score heads. It included small positive temperatures, large finite values, zero, ties, different threshold settings and both sides of selected interval boundaries. A [standalone C++ control](../tests/native_control.cpp) linked directly to llama.cpp b13171, initialized the original RNG and ran the host sampler at each proposed point. It had zero differences across **31,375 unique per-row challenges**, including 1,200 greedy settings. The input combines fixed probes and boundary probes, with duplicates removed within each row. These are frozen-head checks. They do not measure throughput or generation quality.

[Input measurements](data/temperature/extended-inputs.json) · [Native counts](data/temperature/extended-native.json)

~~~sh
lsm calibrate --tail
cmake -S . -B build-tests -DLSM_PYTHON=OFF -DLSM_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-tests --target exhaustive
./build-tests/exhaustive --extended
python experiments/extended_control.py runs/thinking runs/temperatures.bin
c++ -O3 -std=c++20 -I llama/include -I llama/ggml/include tests/native_control.cpp -L build/bin -lllama -o native_control
./native_control runs/temperatures.bin
~~~

Use the [long-task instructions](../docs/thinking-study.md) for private trace generation. On a new machine the RNG implementation and math library affect challenge generation. The quantitative identity here is conditional on the specified arithmetic. [Blanchard, Higham and Higham](https://arxiv.org/abs/1909.03469) analyze the rounding behavior of log-sum-exp and softmax formulas. Preserving the reference expression requires its exact sequence of divisions and subtractions, even when a different formula is attractive for numerical accuracy.

## Complete maps at extended temperatures

On the RTX 4090, the [short generation control](../experiments/temperature_maps.py) used Nanbeige4.3-3B Q4_K_M, seed 42, top-k 20, a 16-token limit and the notebooks arithmetic prompt. The 43 native point checks all reproduced the stored token sequence and end condition. This count includes repeated anchor checks. The integer checker is a separate outcome. The greedy and mixed cases had no passing answers within the cap.

| Temperature design | Settings | Visited prefixes | Answers | Regions | Construction, s | Direct checks |
|---|---:|---:|---:|---:|---:|---:|
| Zero, full supported threshold ranges | 1,134,977,475,906,895,872 | 16 | 1 | 1 | 0.125 | 5 |
| 10 temperatures including zero, two three-point grids | 90 | 116 | 15 | 24 | 0.778 | 21 |
| Every binary32 from 0.03125 to 4, original full threshold ranges | 102,144,874,118,459,272,011,450 | 3,014 | 1,196 | 30,284 | 48.150 | 17 |

This last job used progressive traversal and replayed 4,520 additional tokens. It spent 46.28 s in model decode and 0.34 s on interval splits. For speed comparisons use a fresh depth-first control to avoid crediting redundant replay to a faster kernel. The experiment demonstrates high branching over a short horizon. It supplies no bound on full coverage for a long reasoning trace. [Raw metrics and binary32 endpoints](data/compute/temperatures.jsonl)
