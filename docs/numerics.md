# Numerical contract

The reviewed reference sampler is the sorted CPU path of [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-sampler.cpp). The second reviewed revision is [2b4e7f6](https://github.com/ggml-org/llama.cpp/tree/2b4e7f64687f56f8e25d5f89fd2be50ba7f32c5a). A revision identifies source code, not every compiler, linked library or device behavior.

## Profile

- Accept ordered, finite binary32 logits after native top-k selection, preserving native tie resolution. Use 1 to 128 candidates. Reject implicit vocabulary suppression and invalid order.
- Use top-p (minimum retained count one) with binary32 exponentiation, sum, normalization and cumulative sum, in original order. At one the filter is bypassed.
- Apply min-p in log space on the sorted remaining list, keeping equality. At zero bypass the filter. Logarithms are computed on the original raw binary32 coordinate.
- Divide each retained score by temperature in binary32. Subtract the rounded maximum, compute scalar expf, sum in binary64 from left to right. Select the first cumulative sum greater than or equal to the rounded product of total and draw.
- A native MT19937 stream seeded explicitly supplies one double draw per step even at one candidate. Seed 0xffffffff is reserved. The archive replay profile emulates the two-word libstdc++ mapping. MSVC and libstdc++ are not interchangeable. The input, engine, compiler, host math library, hardware, context and KV format matter.
- Disable fast math and contraction on the numerical core. Require IEEE round-to-nearest and gradual underflow. The empirical function scans run in the current process. The FNV-1a-style rolling fingerprints diagnose differing sets of results. They are not cryptographic certificates.

The default temperature interval remains [0.5,1.5]. Extended axes may contain other nonnegative finite binary32 values. At zero, the first ranked token wins and a draw is still consumed. Use a fixed zero or include zero on an explicit grid. Positive temperatures undergo a per-head overflow check using the smallest positive temperature. A dense interval beginning at zero includes positive subnormals, so ordinary logits will usually fail this check. Set an appropriate positive lower bound for a dense sweep.

Negative temperature, grammar constraints, penalties, speculative rejection, stochastic filtering before the draw, altered filter order and context shifting are outside this contract. The [extended checks](../research/temperature.md) include a frozen-head comparison to native b13171.

## Calibration

The first wide temperature classification scans 1,124,073,472 negative arguments in [−128,0), plus signed zeros. It bounds maximum decreases in the actual scalar exponential. Dense min-p ranges longer than 65,536 values trigger a scan of 1,065,353,216 positive binary32 values through one. Small ranges and explicit grids scan their own entries. Every observed decrease starts a separate monotone run. Temperature axes with at most 64 settings use direct comparisons.

Run `lsm calibrate` to inspect these scans. For a wide temperature domain with positive values below 0.5, `lsm calibrate --tail` also scans the remaining 1,015,021,568 negative exponential arguments below −128, including negative infinity. This can add several seconds at cold start. A singleton zero temperature needs neither scan. Scans are lazy and process-local, so a separate process performs its own checks. If arithmetic assumptions cease to hold, stop the job. A successful scan on one host does not certify another.

By default up to four workers evaluate disjoint chunks of 1,048,576 arguments each. An ordered reduction compares values across chunk boundaries, including the running maximum for expf, and hashes them in the serial order. Set `LSM_SCAN_THREADS=1` for the serial implementation, or choose 2 through 8 workers. Each worker checks the floating-point environment. The fast device option requests the top k+1 pairs, sorts the returned scores and uses ascending token ID for ties within that list. A tied cutoff can still change membership. This is why `device_top_k=True` requires experimental mode.

## Scope of verification

A partition can be exact for the heads a backend supplied and still differ from an independent engine at the same seed. Strict mode restricts the model to single-sequence execution and uses deterministic prefix restoration. The guarantee is conditional on prefix invariance. Compare top-k IDs and score bits on independent calls in addition to checking outputs. An empirical sample alone does not establish invariance for every possible prefix.

Fast mode allows multi-sequence execution and shared KV. The order and shape of batches become part of the observed run. Report differing heads, outputs and region measures against the strict profile. Do not pool fast and strict data. A resumed fast run can follow a different numerical path after a cache rebuild.
