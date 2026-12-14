#!/usr/bin/env bash
# Run from the measurements directory with the native adapter active.
set -euo pipefail

src="$(dirname "$(realpath "$0")")"
out="${1:?output directory required}"
cutoff="${2:?Unix end time required}"
mkdir -p "$out"
for model in nanbeige qwen4_35b; do
    for depth in 128 2048; do
        if [ "$(date +%s)" -gt "$((cutoff - 210))" ]; then break 2; fi
        base="$out/$model-$depth"
        nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
            --sample=none --cpuctxsw=none --cuda-graph-trace=node --trace=cuda,nvtx \
            --export=sqlite --output="$base" --stats=false \
            python -u "$src/profile_decode.py" "$model" "$base-trace.json" \
            --capture --depth "$depth" --steps 64
        python "$src/../benchmarks/kernel_report.py" "$base.sqlite" "$base-kernels.json"
        python -u "$src/profile_decode.py" "$model" "$base-control.json" \
            --depth "$depth" --steps 64
    done
done
