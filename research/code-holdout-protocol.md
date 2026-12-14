# Fixed-domain programming validation

This prospective extension follows discovery of the HumanEval 129 interaction. It tests a **local** binary32 domain chosen after the earlier case study. The evaluation tasks and seeds below have not been used to tune this domain. The protocol is versioned before inference. There is no independent registry or claim that the models have never seen these benchmark tasks in training.

## Cohort and budget

Exclude HumanEval indices 53, 88, 112, 115, 129 and 146 from the pinned 164-task file, covering the earlier programming runs. For each remaining index $n$, hash the ASCII string consisting of the prefix \`lsm-code-v1/\` and the decimal spelling of $n$ without leading zeros. Sort by increasing SHA-256 digest. The first eight tasks in order are **96, 37, 76, 104, 4, 154, 38 and 117**.

- Primary cohort consists of these eight tasks at seeds 71 and 137. Run the entire first seed before starting the second.
- If the remaining allocation permits, extend tasks 96 and 37 to eight seeds with 42, 2027, 8191, 65537, 409013 and 104729. Keep these exploratory observations separate.
- Keep the original absolute GPU deadline. Start no new task with less than 540 seconds remaining. Limit construction to 300 seconds per task, with no prefix-count cutoff. Include timeouts, missing checks and partial results. A model reference run and saving the map are timed separately.
- Use the strict single-sequence Nanbeige4.3-3B Q4_K_M profile, q4_0 KV, context 18,432, a 16,384-token output cap, top-k 20 and the original programming system message. Enable the embedded template's thinking mode. Check actual completion and reasoning status per answer.

## Domain and execution

Fix the anchor to binary32 (0.6, 0.95, 0). Use all representable temperatures in [0.5995, 0.6005], top-p values in [0.94995, 0.95005] and min-p values in [0, 0.02]. The domain has **16,778 × 1,679 × 1,017,370,379 = 28,659,590,127,469,298** settings. All distances in this study use the rounded spans of this domain. They are not directly comparable to distances normalized using the original wide box.

Obtain an independent native trajectory at the anchor. Build each map using progressive order, record all ordered heads, compare the token sequence and the score bits at every anchor step, and commit the pending partition regularly. Give time spent on the direct run, construction, total prefix requests and replay overhead. If the full task does not complete, count the unknown settings and report the fraction of parent numeric volume that is known. Also record coverage of the closed central boxes at normalized radii 1/8, 1/4 and 1/2. These are secondary analyses. Retain the original parent for every observation.

Extract final answers and evaluate each different program against the corresponding official HumanEval tests on a separate machine. One fresh offline container per unique program and suite. Check the original reference and a submission with no function for each task. A timeout, missing final answer and grader failure are separate from a failed assertion. The tests do not establish the complete correctness of a program or its asymptotic complexity.

## Endpoints

1. Fraction of attempts with a complete original map, and with a complete answer map in each specified subdomain. Give both point counts and numeric volumes. Report the distribution of true sequence lengths and terminations.
2. Number of tasks and seeds with at least one certified grade change. For each mode distinguish known change, known constancy and unresolved. Do not equate constant grades with passing grades. Report raw-token and final-text changes separately.
3. On complete original maps compare nearest distances obtained by the full map with regular grids of width 3, 5 and 9 per axis, random uniform points, and scrambled Sobol points. Give each method the anchor and at most $w^3-1$ additional probes. Keep all coordinates in the same original normalization. Use one deterministic draw stream per task and method. The grid includes the rounded endpoints and center. Record exact hits, detections at greater distance and missed changes. A point method finding the same radius does not by itself certify minimality.
4. Compare the number of unique nonterminal prefixes needed by the complete map and by an ideal trie evaluation of the finite grid. These counts measure work when constructing distinct sets of labels. Do not treat them as equivalent tasks or wall-time speedups.

The primary sampling units are the eight task IDs. Summarize nested seeds within tasks, keep all attempted cases in the denominator of completion rates and disclose the smaller denominator for conditional accuracy or search results. The sample is too small to recommend a universal sampler setting. If there are no grade changes, preserve this negative outcome and report the applicable domain.

## Cohort amendment before programming validation

The large mixture-of-experts model for new experiments is [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). The original Qwen3-30B-A3B pilot ended before this change. Its [historical record](data/thinking/historical-moe.json) is excluded from new experiments and aggregate tables.

Apply the **same eight tasks and two primary seeds** to Qwen4 in a separate series, keeping the local domain and sampler fixed. Use [the pinned UD-IQ4_XS split GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS) with its full Engram table, thinking enabled and the template's default high effort. Verify both shards. Record any placement change explicitly and compare to that single-sequence execution. If the short probe cannot establish the profile, keep the failure and diagnose it before commissioning the series.

Prioritize the two primary series ahead of the optional six extra seeds on two tasks. The two cohorts can finish different amounts of work in the same time. Report them separately and retain every observed cutoff. Cross-model differences can reflect weights, tokenizer, template, quantization and execution. This is a feasibility study of two deployment profiles.
