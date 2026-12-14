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
        if self.kind == "integer" and (
            isinstance(self.expected, bool) or not re.fullmatch(r"[+-]?[0-9]+", str(self.expected))
        ):
            raise ValueError("the integer checker requires an integer target")

    @staticmethod
    def _normalize(s):
        digits = s.lstrip("+-").lstrip("0") or "0"
        return ("-" if s.startswith("-") and digits != "0" else "") + digits

    def prefix_verdict(self, text):
        """A non-null answer must remain true under every possible extension."""
        s = text.lstrip()
        if self.kind == "contains" and str(self.expected) in s.strip():
            return "pass"
        if not s:
            return None
        if self.kind == "exact":
            expected = str(self.expected)
            if not expected.startswith(s) and s.rstrip() != expected:
                return "fail"
        if self.kind == "integer":
            if s != s.rstrip():
                # Another non-space would put whitespace inside the integer.
                return "fail" if self(s) == "fail" else None
            if not re.fullmatch(r"[+-]?[0-9]*", s):
                return "fail"
            target = self._normalize(str(self.expected))
            if s[0] == "-" and not target.startswith("-") and target != "0":
                return "fail"
            if s[0] != "-" and target.startswith("-"):
                return "fail"
            digits = s.lstrip("+-").lstrip("0")
            if not target.lstrip("-").startswith(digits):
                return "fail"
        return None

    def __call__(self, text):
        s = text.strip()
        if self.kind == "integer":
            ok = bool(re.fullmatch(r"[+-]?[0-9]+", s)) and self._normalize(s) == self._normalize(
                str(self.expected)
            )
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
