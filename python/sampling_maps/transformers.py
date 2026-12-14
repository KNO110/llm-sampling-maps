"""Local-only Transformers executor with an explicit sampling policy."""

from __future__ import annotations

import hashlib
import struct
import time
from pathlib import Path

from .backends import Head, ModelBackend
from .llama import digest, system_identity
from .storage import canonical


class Transformers(ModelBackend):
    """Single-sequence, full-prefix eager inference with binary32 sampling.

    The RNG and truncation policy are declared here. Results do not claim parity
    with transformers.generate(), which implements a different sampling protocol.
    """

    rng = "libstdc++"

    def __init__(self, model, *, device="cpu", dtype="float32", add_special=False):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        begin = time.perf_counter()
        root = Path(model).resolve(strict=True)
        if not root.is_dir() or not list(root.glob("*.safetensors")):
            raise ValueError("use a local safetensors model directory")
        if dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError("unsupported inference type")
        if device not in ("cuda", "cpu"):
            raise ValueError("unsupported device")
        files = {
            str(p.relative_to(root)): digest(p)
            for p in sorted(root.rglob("*"))
            if p.is_file() and p.suffix in (".safetensors", ".json", ".model", ".txt", ".jinja")
        }
        self.torch = torch
        self.add_special = add_special
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            root, trust_remote_code=False, local_files_only=True
        )
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                root,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=getattr(torch, dtype),
                attn_implementation="eager",
            )
            .to(device)
            .eval()
        )
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.stop = set(eos if isinstance(eos, list) else [eos])
        self.identity = {
            "backend": "transformers",
            "policy": "stable-id-b13171-cdf-v1",
            "model_sha256": hashlib.sha256(canonical(files)).hexdigest(),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "dtype": dtype,
            "device": device,
            "threads": torch.get_num_threads(),
            "system": system_identity(),
            "add_special": add_special,
            "attention": "eager",
            "kv": "disabled",
            "use_cache": False,
            "matmul": torch.get_float32_matmul_precision(),
        }
        self.load_seconds = time.perf_counter() - begin

    def prepare(self, prompt, top_k, max_tokens):
        ids = self.tokenizer.encode(prompt, add_special_tokens=self.add_special)
        if not ids or len(ids) + max_tokens > getattr(
            self.model.config, "max_position_embeddings", 2**31 - 1
        ):
            raise ValueError("empty input or context exceeded")
        self.prompt = tuple(ids)
        self.k = top_k
        self.seconds = 0.0
        self.calls = 0
        return dict(
            self.identity,
            prompt_token_count=len(ids),
            prompt_token_sha256=hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest(),
        )

    def head(self, prefix):
        torch = self.torch
        start = time.perf_counter()
        with torch.inference_mode():
            inp = torch.tensor([self.prompt + prefix], device=self.device, dtype=torch.long)
            scores = (
                self.model(input_ids=inp, use_cache=False, return_dict=True)
                .logits[0, -1]
                .float()
                .cpu()
            )
            if not torch.isfinite(scores).all():
                raise ValueError("nonfinite model logits")
            ids = torch.argsort(scores, stable=True, descending=True)[: self.k]
            head = Head(tuple(ids.tolist()), tuple(scores[ids].tolist()))
        self.calls += 1
        self.seconds += time.perf_counter() - start
        return head

    def eog(self, token):
        return token in self.stop

    def decode(self, ids):
        return self.tokenizer.decode(
            list(ids[:-1] if ids and self.eog(ids[-1]) else ids),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

    def stats(self):
        return {
            "load_s": self.load_seconds,
            "full_prefix_calls": self.calls,
            "forward_and_sort_s": self.seconds,
        }
