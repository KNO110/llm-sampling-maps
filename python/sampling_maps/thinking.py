"""Support explicit chat-template selection and observables beyond raw token identity."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Completion:
    state: str
    final: str | None


def completion(
    text: str, enabled: bool, *, opened: bool = False, finished: bool = True
) -> Completion:
    """Parse the first thinking block only. Do not equate missing text with a wrong answer."""
    if not enabled:
        return Completion("disabled", text.strip() if finished else None)
    if "</think>" in text:
        before, after = text.split("</think>", 1)
        thought = before.strip().removeprefix("<think>").strip()
        return Completion("active" if thought else "empty", after.strip() if finished else None)
    if opened or text.lstrip().startswith("<think>"):
        return Completion("unfinished", None)
    return Completion("absent", text.strip() if finished else None)


class FinalChecker:
    """Grade only a completed visible response. No assumptions about unfinished reasoning."""

    def __init__(self, checker, enabled=True, opened=False):
        self.checker = checker
        self.enabled = enabled
        self.opened = opened

    def grade(self, text, finished):
        answer = completion(text, self.enabled, opened=self.opened, finished=finished)
        if not answer.final:
            return "ungraded"
        return self.checker(answer.final)

    def __call__(self, text):
        return self.grade(text, True)

    def spec(self):
        return {
            "kind": "final",
            "checker": self.checker.spec(),
            "enabled": self.enabled,
            "opened": self.opened,
        }


def template_environment(template):
    """Support output-mask sections when rendering text without a token mask."""
    from jinja2 import TemplateError, nodes
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(Extension):
        tags = frozenset({"generation"})

        def parse(self, parser):
            line = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.CallBlock(self.call_method("_content"), [], [], body).set_lineno(line)

        def _content(self, caller):
            return caller()

    def invalid(message):
        raise TemplateError(message)

    masks = bool(re.search(r"{%[-+]?\s*generation\b", template))
    env = ImmutableSandboxedEnvironment(
        trim_blocks=masks,
        lstrip_blocks=masks,
        extensions=[Generation, "jinja2.ext.loopcontrols"] if masks else [],
    )
    env.globals["raise_exception"] = invalid
    return env.from_string(template)


def thinking_opened(prompt):
    return prompt.rstrip().endswith("<think>")


def render_template(template, user, system=None, thinking=True, reasoning_effort=None):
    """Render a trusted embedded text-only GGUF template and require a working mode switch."""

    if not template or not isinstance(user, str) or not user or type(thinking) is not bool:
        raise ValueError("expected a chat template, nonempty user text and boolean thinking mode")
    messages = []
    if system is not None:
        if not isinstance(system, str):
            raise ValueError("system message must be a string")
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    fmt = template_environment(template)
    if reasoning_effort is not None:
        if "reasoning_effort" not in template or reasoning_effort not in (
            "low",
            "high",
            "xhigh",
            "off",
        ):
            raise ValueError("unsupported reasoning effort")
        if (reasoning_effort == "off") == thinking:
            raise ValueError("reasoning effort and thinking switch conflict")

    def render(mode):
        options = {}
        if reasoning_effort is not None and mode == thinking:
            options["reasoning_effort"] = reasoning_effort
        return fmt.render(
            messages=messages,
            tools=None,
            add_generation_prompt=True,
            enable_thinking=mode,
            **options,
        )

    rendered = render(thinking)
    if rendered == render(not thinking):
        raise ValueError("template did not distinguish enable_thinking settings")
    return rendered
