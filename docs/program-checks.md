# Evaluating generated programs

The checker grades the code in a model’s final response. A `fail` verdict identifies a program that did not satisfy the task’s tests. To check whether the map reproduces model inference, use the separate [score and token audit](head-audit.md).

Use the [fixed HumanEval input](../benchmarks/datasets.json), pin the checker and isolate each candidate from network access, user files and the inference process. The study treats the generated text as untrusted. Never import or execute a candidate in the process running the model. The checked-in scripts assume an isolated grading host with a trusted container runtime.

## Two modes of evaluation

For an existing map, `experiments/deep_grade.py` extracts only a completed final response. It picks the first Python block defining the requested function, falls back to the first code block or the whole final response and runs the fixed test suite. Identical source, suite and image can reuse a previous result. A failed assertion and a submission that cannot load a callable count as failures. A length cutoff, timeout and infrastructure error have separate statuses. [The diagnostic](../experiments/code_diagnose.py) can rerun every failing submission to check whether the function loads.

For an online nearest-verdict search, use [the two-role harness](../experiments/live_verdict.py). The experiment fixes HumanEval 129, seed 42, Nanbeige and the original full binary32 domain. It starts without a prior answer table. The inference role searches by increasing distance and sends a request only for a completed final answer. It waits for the result before continuing. This includes transfer latency in the query cost. The working folder belongs to a single experiment and must be new.

## Isolated grader

Review [the container invocation](../experiments/code_check.py) and the [pinned image](../experiments/code_check.py) before use. Preload the image digest on the grader. There are no network downloads at candidate execution time. Each process runs without network, bind mounts or Linux capabilities, as a non-root user, with a read-only root, CPU, PID, memory and wall limits. Source and tests go through standard input. The grader accepts only the expected status messages. Reference and negative controls run before the first live candidate. This is a research harness for benchmark solutions. It has not been validated as a service for intentionally adversarial submissions.

Use a private exchange folder on each machine with an authenticated transport. A host-specific provider credential never belongs in the source tree. No grading service needs a public listener. The protocol is a request followed by a content-keyed reply.

- Copy `current.json` from the inference spool to the grading spool atomically. It contains a fixed suite digest, the final answer and a request ID. The ID is SHA-256 over the canonical UTF-8 JSON object containing the suite and final fields.
- The worker verifies the ID and the local suite, extracts the program and runs the local trusted tests. A request cannot choose an image, path, command or checker.
- Copy the resulting `<id>.answer` back atomically. The producer validates the ID, suite and verdict. Receipts include a source digest and local checker time.
- Relay `finished.json` to stop the worker. A missing reply times out. A transport failure must remain observable. Use a fresh exchange for each run.

Set `STOP` on both hosts to the same absolute Unix deadline. Use a synchronized private spool or implement the transfer as above. Do not mount that folder into the candidate containers.

~~~sh
# Isolated grading host
python experiments/live_verdict.py grade exchange/spool --datasets datasets --until "$STOP"

# Inference host
python experiments/live_verdict.py search runs/live --model models/nanbeige.gguf --datasets datasets --until "$STOP"
~~~

The source folder on the inference host is `runs/live/spool`. On Docker Desktop supply the appropriate `--context` to the grading command. The experiment's model, prompt, checker and program-extraction rules are fixed by the study. For other tasks supply your own deterministic checker through the Python API and use a separate numerical and evaluation record.

## Independent programming cohort

The [prospective protocol](../research/code-holdout-protocol.md) specifies the task IDs, seeds, local bounds, exact coverage requirements and controls. This study grades completed programs after generation. The inference stage has no dependency on a live evaluator.

~~~sh
python experiments/code_holdout.py runs/holdout --until "$STOP" --extended
python experiments/code_holdout.py runs/q4holdout --alias qwen4_35b --until "$STOP"
~~~

Transfer the raw results into a private `runs/long/holdout` folder. Use a new directory for changed checker settings. The following commands run on the grading host. The last two aggregate the text-free evidence.

~~~sh
python experiments/code_review.py runs/datasets runs/long/holdout runs/graded/holdout research/data/code/trials.jsonl --cache runs/grade-cache.sqlite3
python benchmarks/code_report.py
python benchmarks/code_report.py --check
python experiments/code_review.py runs/datasets runs/long/q4holdout runs/graded/q4holdout research/data/code-qwen4/trials.jsonl --cache runs/grade-cache.sqlite3
python benchmarks/code_report.py --root research/data/code-qwen4
python benchmarks/code_report.py --root research/data/code-qwen4 --check
~~~

The command with `--extended` adds the second set of seeds if time remains. The `--partial` review option is for intermediate analysis while files are still being transferred. Omit it for final validation. Preserve the list of missing and incomplete tasks. Do not infer independence from the number of grid points.
