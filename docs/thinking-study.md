# Reproduce the long tasks

Read the [study design](../research/thinking-protocol.md) and [operating guide](long-runs.md) first. Use a disposable working directory for private traces and maps. All commands presume the pinned engine build and Python package. Install the studies extra for PyArrow. Keep generated source and all model transcripts out of public repositories.

## Inputs

Fetch `nanbeige` with the model manifest and the pinned HumanEval test file with the dataset manifest. For MATH-500 use the [specific test revision](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be), storing test.jsonl as `datasets/math500.jsonl`. Verify its SHA-256, `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132`. Check data terms before reuse. No MATH-500 content is redistributed. The two original programming questions are in [thinking.py](../experiments/thinking.py).

The two historically compared templates received the same system and user content. New runs default to Nanbeige alone. The [Nanbeige](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) and [Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B) templates encode thinking mode differently. The output opening delimiter may already be part of the prompt. The anchor setting is T=0.6, top-p=0.95 and min-p=0. Top-k is 20 and the seed is 42.

## Record, certify and build

~~~sh
python experiments/thinking.py models datasets runs/thinking
python experiments/thinking.py models datasets runs/plain --no-thinking
python experiments/thinking_scan.py runs/thinking runs/thinkscan.jsonl
python experiments/thinking_scan.py runs/plain runs/plainscan.jsonl
python experiments/deep_maps.py models datasets runs/thinking runs/thinkscan.jsonl runs/thermal --kind local --seconds 720
python experiments/deep_maps.py models datasets runs/thinking runs/thinkscan.jsonl runs/longgrid --kind grid --seconds 4300
python experiments/deep_maps.py models datasets runs/plain runs/plainscan.jsonl runs/plaingrid --kind grid --seconds 3400
python experiments/deep_maps.py models datasets runs/thinking runs/thinkscan.jsonl runs/wide --kind progressive --seconds 480 --tasks he129
~~~

Each map command sets a per-case wall-clock limit, never a prefix-count limit. Check the original allocation deadline separately. The optional `--until` accepts a UTC Unix timestamp for the host. Invoke `--resume` only with the original profile and checkpoint. The examples show one invocation per cohort. The measured runs used smaller groups, with 520–720 s for the local boxes and 1,500–4,300 s for the grids. The selection of sequence subsets and worker order can affect timing. GPU inference jobs were serialized. Independent CPU processing and some compilation ran concurrently.

The private binary trace format is 164 bytes per token, little endian. One uint32 output ID is followed by 20 pairs of candidate ID and raw binary32 score. Trace hashes, input hashes, durations and counts are recorded separately. The scan repeats all direct choices along that one path and checks the equality of seven nearest-change values. A direct native replay of a grid corner can be done without any archived logits with [long_controls.py](../experiments/long_controls.py).

The extended ledger experiment uses a 67,584-token context:

~~~sh
python experiments/thinking.py models datasets runs/extendedledger --aliases nanbeige --tasks ledger --limit 65536 --context 67584
python experiments/thinking_scan.py runs/extendedledger runs/extendedscan.jsonl
python experiments/deep_maps.py models datasets runs/extendedledger runs/extendedscan.jsonl runs/maxlength --kind local --seconds 2400 --aliases nanbeige --tasks ledger --context 67584 --check-more
~~~

For each larger architecture, launch `experiments/architectures.py` in a separate process with its manifest alias, model folder, dataset folder, a new output directory and a hard `--until` timestamp. Keep incompatibility, timeout and memory failures in the report. An implementation that can tokenize a GGUF is not automatically able to rewind its model state.

## Grading

No candidate source executes during generation. Grade on a separate local host using the pinned, network-disabled, disposable Docker process in [code_check.py](../experiments/code_check.py). The local harness receives only candidate source and its test program. It is not a generally secure execution service.

For anchor grading, decode the private traces with the original vocabulary. Compile `experiments/text_dump.cpp` as C++20 with the pinned llama.cpp includes and libraries. Pass a model file followed by its binary traces. The executable creates a private `.bin.text` companion for each trace. Copy the two original trace directories, including their summary files, into `runs/baseline`. Use a separate directory for the extended run.

~~~sh
python experiments/deep_grade.py runs/datasets runs/baseline research/data/thinking/anchor-grades.jsonl --cache runs/grade-cache.sqlite3 --baselines
python experiments/deep_grade.py runs/datasets runs/long/thermal runs/graded/thermal --cache runs/grade-cache.sqlite3
python experiments/deep_report.py runs/long runs/graded thermal
python benchmarks/long_report.py --check
~~~

Supply `--context desktop-linux` to the grading script on a Docker Desktop installation using that context. Copy completed raw maps and summary.jsonl into the local `runs/long/<group>` folder before grading. Use a fresh output directory for a new grading policy. The report script expects the corresponding text-free anchor table in the output directory. Set `--anchors plain.jsonl` for the disabled comparison and `--anchors extended-ledger.jsonl` for the larger context. Generate measurements into a separate checkout when preserving earlier tables.

HumanEval checks use test functions from the pinned test split. The first Python block defining the required function is evaluated, falling back to the first code block or the entire final answer. The scheduling checker uses exhaustive subsets on small random instances, equal-score and minimum-count ties, a modular count and 100,000 adjacent jobs. The ledger checker exercises version forks, overlapping updates, empty ranges, random operations checked against dense arrays, large indices and sparse writes. These finite checks cannot prove asymptotic complexity. The mathematics checker requires a terminal line with four hash signs and the target integer. Missing end-of-generation or no final text is ungraded.

Use the grading cache only for identical source, test suite and container image. Failed infrastructure and timeout results are not cached as wrong programs. Review the [original test definitions](../experiments/deep_grade.py) for exact workloads and limits.
