"""Verify the text-only Qwen4 chat prompt against a separate Transformers renderer."""

import argparse
import hashlib
import json
from pathlib import Path

import transformers
from sampling_maps.llama import model_files
from sampling_maps.thinking import render_template
from thinking import content, template_source
from transformers.utils.chat_template_utils import render_jinja_template


def check(source, system, user):
    rules = [
        (True, None),
        (False, None),
        (True, "low"),
        (True, "high"),
        (True, "xhigh"),
        (False, "off"),
    ]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    rows = []
    for thinking, effort in rules:
        local = render_template(source, user, system, thinking, effort)
        original = render_jinja_template(
            [messages],
            chat_template=source,
            add_generation_prompt=True,
            enable_thinking=thinking,
            reasoning_effort=effort,
        )
        result = original[0][0] if isinstance(original, tuple) else original[0]
        rows.append(
            {
                "thinking": thinking,
                "effort": effort,
                "match": local == result,
                "prompt_sha256": hashlib.sha256(result.encode()).hexdigest(),
            }
        )
    return {
        "version": transformers.__version__,
        "checks": rows,
        "template": hashlib.sha256(source.encode()).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    file = model_files(args.model)[0]
    source = template_source(file)
    system, user, _ = content("he129", args.data)
    record = check(source, system, user)
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    if not all(v["match"] for v in record["checks"]):
        raise SystemExit("prompt mismatch")
