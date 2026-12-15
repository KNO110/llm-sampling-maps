"""Probe one named operation per run, with unchanged final scores as a control."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

from hybrid_layers import compare
from hybrid_probe import records
from hybrid_track import sequence
from profile_decode import source
from sampling_maps import LlamaCpp
from sampling_maps.checkpoint import CheckpointStore
from sampling_maps.storage import require
from stream_probe import mode_switch

BOUNDARIES = [
    "Qcur_full",
    "Qcur",
    "Kcur",
    "Vcur",
    "indexer_k",
    "indexer_q",
    "indexer_top_k",
    "indexer_sel_rows",
    "kq_mask_qsa",
    "q_qsa",
    "kqv",
    "kqv_out",
    "attn_pregate",
    "gate_sigmoid",
    "attn_gated",
    "attn_output",
    "hc_norm",
    "hc_inject",
    "hc_gate",
    "hc_mixed",
    "ffn_moe_logits",
    "ffn_moe_topk",
    "ffn_moe_weights_norm",
    "ffn_moe_gate",
    "ffn_moe_up",
    "ffn_moe_swiglu",
    "ffn_moe_down",
    "ffn_moe_out",
    "ffn_shexp",
    "ffn_shexp_gated",
    "ffn_out",
    "ple_gate",
    "ple_gated_value",
    "ple_conv_out",
]


def run(args, sink):
    model, checkpoint, path = source("qwen4_35b")
    args.prompt = CheckpointStore.read_manifest(checkpoint)["task"]["prompt"]
    paths = records(path.read_bytes(), args.steps, args.width)
    paths = paths[args.first :] + paths[: args.first]
    cuts = [0, 1, *(f"{name}-{args.layer}" for name in args.operations)]
    base = {}
    for group in (False, True):
        mode_switch(0)
        if group:
            options = {}
            if args.pool_rows:
                options = {
                    "pool_rows": args.pool_rows,
                    "stream_width": args.microbatch or args.width,
                }
            engine = LlamaCpp(
                model,
                context=18432,
                parallel=args.width,
                stream_kv=True,
                guarded_top_k=True,
                **options,
            )
        else:
            engine = LlamaCpp(model, context=18432)
        scores = None
        for cut in cuts:
            require(time.time() < args.until - 25, "time limit")
            heads, signals = sequence(
                engine,
                args,
                paths if group else paths[:1],
                args.flags if group else 0,
                depth=args.depth,
                level=cut,
            )
            final = heads[-1][0]
            if cut == 0:
                scores = final
            if not group:
                base[cut] = final, signals, final == scores
                continue
            other, trace, unchanged = base[cut]
            left = [r for r in trace if r[0] == cut]
            right = [r for r in signals if r[0] == cut]
            effect = compare(left, right)
            layers = compare(
                [r for r in trace if r[0].startswith("l_last")],
                [r for r in signals if r[0].startswith("l_last")],
            )
            row = {
                "cut": cut,
                "width": args.width,
                "depth": args.depth,
                "first_path": args.first,
                "flags": args.flags,
                "single_unchanged": unchanged,
                "batch_unchanged": final == scores,
                "scores_equal": other == final,
                "first_layer": next(iter(layers["layer_differences"]), None),
                "comparable": effect["comparable"],
                "differences": effect["first"],
            }
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=sink, flush=True)
            print(
                cut,
                unchanged,
                final == scores,
                other == final,
                row["first_layer"],
                effect["comparable"],
                len(effect["first"]),
                flush=True,
            )
        del engine
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--first", type=int, default=2)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--width", type=int, default=3)
    p.add_argument("--pool-rows", type=int)
    p.add_argument("--microbatch", type=int)
    p.add_argument("--layer", type=int, default=11)
    p.add_argument("--flags", type=int, default=983075)
    p.add_argument("--operations", nargs="+", default=BOUNDARIES)
    p.add_argument("--until", type=int, required=True)
    a = p.parse_args()
    with a.out.open("x") as f:
        run(a, f)
