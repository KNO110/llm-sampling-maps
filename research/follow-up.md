# Follow-up on grade-specific early termination

The initial held-out study used general grading and global distance priority. A subsequent development pass showed that many integer-format failures can be decided on an incomplete text prefix. The following comparison is set before measuring the additional sample. It is an exploratory follow-up, separate from the original protocol.

Use the pinned GSM8K main test split. Remove the 16 items already used in the short external check. From the remaining indices in ascending order, draw 40 without replacement with Python 3.12 Random(1843). Evaluate each item with seeds 42 and 71, Nanbeige4.3-3B Q4_K_M and the registered integer-only prompt. Keep the 16-token limit, k=20, the original three binary32 ranges and the strict, single-sequence b13171 profile.

Interleave three ways of answering a closest opposite-verdict query within every task and seed, using Random(1811) for the order.

- Build a complete answer map in depth-first order and query the resulting verdict radius.
- Use depth-first branch and bound with no checker-specific pruning.
- Use the same search and discard a branch only if an extension-invariant prefix check proves the same verdict as the anchor.

Each method has a 6,000-prefix and 50-second budget per case. Report incomplete cases. Check that the exact radii and absence of change match on all resolved cases. For the optimized search verify the anchor and any opposite-verdict witness via the independent native sampler. Include classification, scheduling, model calls, grading, validation of the returned partition and the offline query. Exclude loading, process-wide numerical calibration, output writes and the verification calls. Report comparisons on paired resolved cases and use a clustered bootstrap over tasks. A substantially faster search on a narrowly specified output format does not imply the same gain for arbitrary grading functions.
