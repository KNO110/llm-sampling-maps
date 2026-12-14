# Sampling map file format, version 1

An `.lsmap` file is a self-contained answer index. A viewer needs no model or tokenizer. A file can contain sensitive text, identifiers, answers and derivative information about prompt behavior. A checksum detects accidental corruption. It does not authenticate the producer.

## Layout

All binary integers are unsigned little-endian. The first 44 bytes use the Python struct format `<8sI32s`.

| Offset | Bytes | Meaning |
|---:|---:|---|
| 0 | 8 | ASCII `LSMAP001` |
| 8 | 4 | Byte length of the UTF-8 JSON directory |
| 12 | 32 | Raw SHA-256 digest of the directory |
| 44 | variable | Directory |
| 44 + directory length | variable | Block payloads in directory order |

The directory is an array of entries with exactly six fields. `kind` is `manifest`, `answers` or `regions`. `offset` is relative to the payload start. `size` and `raw` are stored and decoded byte counts. `codec` is `raw` or `zstd`. `sha256` is the lowercase hexadecimal digest of the decoded bytes. Offsets must be contiguous, starting at zero. Trailing bytes are rejected.

The first block is the sole manifest. Each subsequent block contributes to either the answer array or the region array in order. The writer emits independent Zstandard frames with content size and checksum, without dictionaries. Each block can be read separately by `MapReader.block(index)`.

## Manifest

The manifest is a UTF-8 JSON object with `format` equal to 1, plus `domain`, `metadata` and `summary`.

- The axis names are `temperature`, `top_p`, `min_p`. Each axis stores either `{"range":[first,last]}` with inclusive endpoints or `{"grid":[a,b,...]}` with strictly increasing values. All entries are binary32 **bit patterns** encoded as ordinary nonnegative integer values. A singleton range represents a fixed coordinate. Negative zero is canonicalized to zero.
- Metadata identifies the task via the prompt digest, seed, top-k, draw profile, length, model, engine and arithmetic mode. Optional fields include an original example prompt, a certificate or timing observations. A replay without model weights only uses the stored partition. No raw KV state is needed.
- The summary contains `mode`, `complete`, `points`, `unknown`, `covered`, `regions`, `answers` and `stats`. Counts of parameter settings are decimal strings, including for small maps. Use arbitrary precision decimal parsing or BigInt. The other counts are ordinary integers.

## Answers and regions

An answer block is a JSON array with at most 4,096 entries emitted by the writer. Each entry contains an ordered nonempty array of token `ids`, UTF-8 `text`, a `stop` value of `eog` or `limit`, and an optional `verdict`. Allowed grades are null, `ungraded`, `pass`, `fail`, `timeout` and `error`. The ID sequence includes any sampled EOG token. Text omits the terminal EOG piece. Equal text does not imply equal token IDs.

A region record contains seven uint32 fields, 28 bytes in total, with the layout `<7I`.

~~~text
temperature_begin   temperature_end
top_p_begin         top_p_end
min_p_begin         min_p_end
answer_label
~~~

A region uses the product of three half-open **ordinal** intervals. For a range axis the ordinal is the bit pattern minus the first bit pattern. For a grid it is the zero-based coordinate index. Min-p is in the public, increasing order, never reversed or logarithmically transformed on disk.

Label zero means unknown. Positive labels are one-based indices in the concatenation of the answer blocks. Every referenced label must exist. Every answer is used. Duplicated token sequences with the same termination are rejected by the Python reader. Multiple disjoint regions can refer to one answer.

Validate all bounds and disjointness and sum exact integer volumes before trusting geometric coverage. A sum alone cannot detect an overlap paired with an equal-sized gap. For a partial map, unknown regions take part in the same partition check as labeled regions.

### Optional prefix evidence

Strict partial maps may contain a `metadata.frontier_lcp` array. Each entry is an integer quadruple `[start, end, representative, shared]`. The half-open range addresses rows of the concatenated region blocks. Runs are ordered and disjoint. They cover exactly the rows with unknown answer labels. The representative is a one-based completed answer label. The shared length is nonnegative and strictly smaller than the length of that answer.

For any known reference answer, take the minimum of the shared length and its common prefix length with the representative. This gives the first divergence from the unfinished branch. See the [derivation](../research/frontier.md). The optional field affects only token queries. Older readers can ignore it and return weaker bounds. A map with no resolved answers has no such field. On extracting a complete window the original row numbers and descriptors are discarded.

## Limits and compatibility

The Python reader limits directories to 8 MiB, individual decoded blocks to 256 MiB and total decoded payloads to 2 GiB. Reading the manifest alone avoids decoding answers and regions. The browser currently accepts up to 512 MiB input, 512 MiB decoded blocks in aggregate and four million region records, subject to available memory. Geometry and text copies need additional working memory. Treat these as upper limits, not recommended file sizes.

The viewer builds a spatial hierarchy at open time and does not trust a serialized pointer structure. The wire format has no executable code. A viewer never imports JavaScript from the file or renders output as HTML. New incompatible formats require another magic value. Unknown major versions are rejected.

## Working directory

An `.lsmwork` directory is private working state, not an interchange format. The UTF-8 manifest includes the original prompt, local paths and run identity. SQLite stores parent links, tokens, active boxes and completed answers. A SHA-256 digest covers each record and the transaction's state record. The scheduler regenerates the entire draw sequence from the seed and checks its digest. KV state is reconstructed by replaying the necessary paths. The optional prefix cache stores raw score heads separately. Keep both out of source control and use trusted local storage.

If `record_heads` was enabled, the same database also has a `heads` table keyed by node ID. Each little-endian payload contains the ordered token ID and binary32 raw score of each of the top-k candidates. The integrity digest covers the unsigned 64-bit node ID and the payload. Live KV snapshots are process-local. They are never decoded from an external file.
