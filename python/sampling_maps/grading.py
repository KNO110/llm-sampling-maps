"""Pure output checkers. This module never executes generated source."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Checker:
    kind: str
    expected: object

    def __post_init__(self):
        if self.kind not in ("integer", "exact", "contains", "json", "last_integer", "gsm8k"):
            raise ValueError(f"unknown checker {self.kind}")

    def __call__(self, text):
        s = text.strip()
        if self.kind == "integer":
            ok = bool(re.fullmatch(r"[+-]?[0-9]+", s)) and int(s) == int(self.expected)
        elif self.kind == "last_integer":
            numbers = re.findall(r"[+-]?[0-9]+", s)
            ok = bool(numbers) and int(numbers[-1]) == int(self.expected)
        elif self.kind == "gsm8k":
            match = re.search(r"(?:^|\n)####[ \t]+([+-]?[0-9]+)$", s)
            ok = bool(match) and int(match[1]) == int(self.expected)
        elif self.kind == "json":
            try:
                # Preserve the distinction between true and 1.
                obj = json.loads(s)
                ok = json.dumps(obj, sort_keys=True) == json.dumps(self.expected, sort_keys=True)
            except (ValueError, RecursionError):
                ok = False
        elif self.kind == "contains":
            ok = str(self.expected) in s
        else:
            ok = s == str(self.expected)
        return "pass" if ok else "fail"

    def spec(self):
        return {"kind": self.kind, "expected": self.expected}
