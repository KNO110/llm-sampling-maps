# Qwen4-35B-A3B

This profile uses [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) with the text-only chat template embedded in a pinned [Unsloth UD-IQ4_XS GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS). The publisher describes the network as a hybrid of linear and sparse attention with 35B main parameters, 3B active per token and an additional n-gram embedding table. The separate multi-token prediction component is not used. No speculative sampler is active.

The study key is **`qwen4_35b`**. The pre-existing key `qwen4` identifies Qwen3-4B in early records and must not be used to select this model.

## Inputs and launch

Check applicable model terms before downloading. [The manifest](../benchmarks/models.json) pins both parts by revision, size and digest. The tested text profile uses a single sequence, CPU sampling after native top-k, a fixed context of 18,432 and a 16,384-token output limit.

~~~sh
python benchmarks/fetch.py models qwen4_35b
python benchmarks/preflight.py --model qwen4_35b --probe --scan
lsm build examples/qwen4.toml
lsm status out/qwen4.lsmwork
~~~

The example uses a time budget. Resume it with `lsm resume out/qwen4.lsmwork --max-seconds 300` in the same environment. All results retain the unknown complement if the time budget is reached. A [load and calibration check](../benchmarks/preflight.py) with `--cpu` selects a separate CPU execution profile.

Use the directory containing the numbered GGUFs or its first file as the model path. Keep both original filenames. The [first shard](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) contains the main weights and tokenizer (20,516,282,464 bytes). The [second shard](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) holds 11,520,258,240 bytes of n-gram embeddings. The two files occupy approximately 29.84 GiB combined. On the pinned engine the large embedding table supports lazy reads through the host-side mapping. Allow sufficient local storage, RAM and initial I/O. File size alone cannot determine peak GPU memory. The [quantizer's guide](https://unsloth.ai/docs/models/qwen4) discusses the trade-off for 24 GB GPUs.

## Identity and template handling

For a single file the model identity remains its SHA-256 digest. For split files compute a SHA-256 over the ASCII bytes of `lsm-gguf-set-v1`, one zero byte and the binary SHA-256 digests of all shards in index order. Keep the individual digests as well. Loading rejects a missing numbered part. The preflight checks the complete set against the known [model manifest](../benchmarks/models.json). A missing or changed Engram file is grounds for refusing reuse of previous results.

~~~python
from sampling_maps import LlamaCpp

model = LlamaCpp("models/qwen4_35b", context=18432, kv="q4_0")
prompt = model.render_chat("What is 37 times 9?", thinking=True, reasoning_effort="high")
~~~

The embedded template supports `low`, `high`, `xhigh` and `off`. High is the enabled default. Explicit off requires `thinking=False`. In the enabled mode the template ends at the opening marker without a newline. The parser handles both that form and templates with a trailing line break. The actual generated block determines whether reasoning was active, empty or unfinished.

The text renderer preserves the content of Jinja generation blocks and discards mask annotations. Six text-only HumanEval 129 prompt encodings, including default and explicit effort settings, matched the Transformers 4.57.6 Jinja renderer byte for byte. [Verification records](../research/data/thinking/qwen4-template.json) · [Check script](../experiments/check_template.py)

The vocabulary identifies both thinking delimiters as control tokens. Plain detokenization omits them. The adapter recovers those two exact markers from their vocabulary entries while keeping unrelated controls suppressed. The first Qwen4 run had the correct token labels and an absent closing marker in decoded text. Both repaired texts matched a fresh build. See [the decoder audit](../research/data/thinking/qwen4-decoder.json) and [the measured architecture cases](../research/thinking-results.md).

~~~sh
python experiments/check_template.py models/qwen4_35b datasets runs/qwen4-template.json
python experiments/architectures.py qwen4_35b models datasets runs/arch/qwen4_35b --seconds 1450 --until "$STOP"
~~~

The first command requires the optional Transformers dependency. Set `STOP` to an absolute Unix deadline. The programming study uses a fixed cross-profile sampler contract and an original template per model. The settings are experimental controls, not a recommendation for deployment. Prompt rendering alone does not establish logit invariance or correct branch restoration.

## Execution experiments

The [state-retention results](../research/state-results.md) include a two-answer window and the [whole-map comparison](../research/batch-results.md) includes the three-answer HumanEval/76 map. The [hybrid execution study](../research/qwen4-execution.md) describes the separate interventions for sparse attention, expert dispatch, state copies and loading. A change to a short trajectory on this model can be invisible in decoded text. Compare the ordered score records too.
