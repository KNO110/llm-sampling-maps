# Verify every recorded head with a minimal set of native trajectories

The question is how many independent root-to-leaf generations are needed to revisit all **distinct nonterminal prefixes** in an existing recording. Repeating every coordinate usually performs redundant checks. Repeating only the original anchor can miss backend differences on other branches.

## Run

Build a strict checkpoint with [ordered candidate recording](replay.md). The first audit command below computes the plan without inference. The second explicitly loads the provider from the supplied model configuration and verifies the plan.

~~~sh
lsm build examples/recording.toml
lsm audit out/recording.lsmwork
lsm audit out/recording.lsmwork --config examples/recording.toml
~~~

~~~python
from sampling_maps import Synthetic, audit_heads

source = "out/recording.lsmwork"
plan = audit_heads(source)
print(plan["heads"], plan["planned_probes"], plan["planned_observations"])
result = audit_heads(source, Synthetic(4))
print(result["status"], result["verified_heads"])
~~~

The example checks orchestration on synthetic scores. For actual independent sampler verification, pass the original strict llama.cpp profile. The configuration provides only the model. The trusted checkpoint supplies the prompt, draw stream, limit and domain. The provider must match that profile and clear its execution state before each reference trajectory. Recorded providers, head caches and experimental providers are excluded.

The checker compares sampled token IDs, termination on terminal paths, decoded text and every ordered head payload, including raw score bits. It also checks the profile and generated draws. A mismatch fails explicitly. Only a **verified** result covers every planned head. Use \`--max-probes\` or \`--max-seconds\` to obtain a partial check. Limits apply between trajectories. For a pending frontier the check ends at its known prefix when the provider declares that shorter lengths leave the arithmetic invariant. Finishing the audit says nothing about the unseen suffix.

## Minimum number of controls

Let $H$ be the set of prefix histories for which the source has successfully recorded a head. They form a rooted prefix-closed tree. Let $M$ be the elements of $H$ with no child in $H$. A completed answer or pending child of each $m\in M$ supplies a setting through which its parent was reached. Such a child exists because a successful split covers a nonempty parameter set with at least one outgoing token.

**Lower bound.** Any two distinct members of $M$ are incomparable under the prefix relation. A single generation follows a chain of histories and can visit at most one member of $M$. Therefore checking every recorded head by independent point generations requires at least $|M|$ controls.

**Construction.** Choose one reachable setting per member of $M$ and check through that edge. Every element of $H$ is an ancestor of a member of $M$, possibly itself, so the selected generations cover every element. This attains the lower bound. On a partial source with no expanded prefixes there is no evidence to audit and the implementation refuses the request.

This is a basic tree-cover argument related to [structural test coverage](https://www.cs.toronto.edu/~chechik/courses18/csc410/Ch12-13-StructuralAndDataflowTesting.pdf). It does not minimize GPU wall time or guarantee a separate point check on every terminal sibling. The distribution at a shared final head can lead directly to multiple terminal choices. The proof concerns the head set. Correctness at unsampled coordinates additionally relies on [the interval proof](../research/proofs.md) and the assumption that the backend computes scores from the fixed prompt and token prefix alone.

[Implementation](../python/sampling_maps/audit.py) · [Small-tree and altered-score tests](../tests/test_audit.py)
