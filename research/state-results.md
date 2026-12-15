# State restoration on long branches

These measurements follow the [execution protocol](state-protocol.md). The windows and anchor histories were known before these tests. The numerical objective is agreement of every visited ordered candidate list and score bit with the singleton reference. Identical decoded text is insufficient.

## Host KV snapshots on Nanbeige

On a fixed HumanEval 129 history, evaluate through the target depth, move back to depth 16, then return to the original target. The following times include both path switches, with the original history already present. They exclude the work required to generate that first path. Each probe with snapshots performed a verified byte round trip.

| Depth | Restore by replay, s | Save, restore and verify, s | Missing steps avoided |
|---:|---:|---:|---:|
| 128 | 0.715 | 0.088 | 111 |
| 1,024 | 6.425 | 0.186 | 1,007 |
| 4,096 | 27.588 | 0.546 | 4,079 |

The longer return was about 50 times faster on its own. This is a timing for one operation. The main cost remains generating new tokens.

### Whole construction

We built the known 14-answer rectangle four times on the RTX 4090, with increasing distance as the primary queue key. Every run used a fresh checkpoint with recorded heads. Every run matched all 47,792 ordered candidate ID lists and score payloads of the initial reference, and all 149,123,909,877,591,718 setting labels of the original window.

| Order | Profile | Elapsed, s | Replayed tokens | Verified state restores |
|---:|---|---:|---:|---:|
| 1 | Strict | 446.78 | 13,337 | 0 |
| 2 | Experimental snapshots | 363.22 | 0 | 6 |
| 3 | Experimental snapshots | 366.24 | 0 | 6 |
| 4 | Strict | 448.54 | 13,337 | 0 |

The median fell from 447.66 to 364.73 seconds (18.5% less time, 1.23× throughput for this work unit). The snapshot payload and verification scratch occupied up to 3.55 GiB under a 4 GiB budget. Peak observed process RSS rose from 1.05 to 4.60 GiB. Maximum device occupancy was the same in these two configurations, about 4.06 GiB. Saving and checking states cost 4.85 and 5.32 seconds on the two runs.

**The cheaper full-map baseline matters.** A separate depth-first [reconstruction](replay.md) of the same rectangle had no path replay and took 356.89 seconds. It used another adapter build and a different ordering. The snapshot result does not establish a speed advantage over DFS. Its benefit here was preserving the ability to resolve the nearest parameter combinations early at a smaller cost than ordinary distance-first traversal.

The estimate is based on one task, one rectangle and two observations per mode. Model loading and pretrial warm-up are excluded. Some CPU-only control and file activity overlapped the GPU trials. A task-level confidence interval is unavailable. The variant remains experimental. [Raw metrics](data/thinking/snapshots.jsonl) · [Recomputation](../benchmarks/state_report.py)

## Whole-prefix copies on hybrid networks

A recurrent layer may be unable to rewind to the state of an earlier token. The strict backend then repeats the prompt and the required prefix. The experimental backend reserves extra sequence slots and copies whole histories at actual branch points. The active sequence still receives only one generated token per forward. The number of allocated slots and the KV layout can change execution.

The first Qwen3.5-2B CPU case illustrates a failure of a replacement policy. All of these tests used the same 45-point grid, input, 30-token limit and seed. All label maps agreed. Each compared 71 common score heads.

| Extra slots | Occupied-slot policy | Restores | Replayed steps | Head mismatches |
|---:|---|---:|---:|---:|
| 0 | Rebuild path | 0 | 75 | 0 |
| 1 | Replace | 1 | 53 | 0 |
| 2 | Replace | 4 | 7 | 33 |
| 3 | Replace | 4 | 0 | 0 |
| 4 | Replace | 4 | 0 | 0 |
| 2 | Keep original, skip further saves | 4 | 8 | 0 |

This isolates an observed dependence on which states were retained. It does not identify a unique cause in the engine. A capacity of two with no overwrites matched the reference in this case with one additional replayed token. The implementation uses this policy for later tests. The [cache comparison](negative-results.md#identical-outputs-can-conceal-changes-after-a-branch-copy) includes the original mismatch and per-capacity records.

### Eight seeds on one CPU input

The revised policy keeps two slots and skips new saves when both are occupied. Two control profiles used either one active sequence or the extra slots without retention. For each of the eight seeds and each model, every pair of profiles agreed at all 45 settings, all ordered top-20 lists and all score bits. The counts below are per model and profile, summed over seeds.

| Model | Limit | Heads | Rebuild steps | Steps after retention | Restores |
|---|---:|---:|---:|---:|---:|
| [Qwen3.5-2B](data/thinking/seeds35.jsonl) | 30 | 379 | 267 | 8 | 14 |
| [Qwen4-35B-A3B](data/thinking/seeds4.jsonl) | 20 | 383 | 195 | 38 | 22 |

These are short CPU compatibility checks on a single arithmetic question. The trials were grouped by profile and overlapped other work. Their wall times cannot isolate the effect of this policy.

### Long Qwen4 map on the RTX 4090

The [six runs](data/thinking/branch-gpu.jsonl) use the original two-slot implementation. The map has a single fork, so the overwrite case never occurs. All six matched the original 2,937 prefix histories and score payloads. The two terminal sequences and their assignment to all 15,411,823,270,536,963 settings were identical.

| Profile | Run times, s | Repeated decode steps per run | Peak device occupancy, GiB |
|---|---:|---:|---:|
| Singleton | 34.52, 34.47 | 2,208 | 19.40 |
| Two extra slots, retention disabled | 34.49, 34.50 | 2,208 | 19.83 |
| Whole-prefix retention | 20.34, 20.41 | 0 | 19.83 |

The median construction time fell from 34.49 to 20.37 seconds, a 1.69× speedup for this map. The experiment included re-prefill, generation, geometric classification and checkpointing. It excluded model loading, warm-up, one-time arithmetic calibration and portable export. The geometry control had very similar cost to the singleton. The measured saving is consistent with avoiding the long repeated path. Two trials on one known window cannot establish a typical speedup. This remains an experimental numerical profile.
