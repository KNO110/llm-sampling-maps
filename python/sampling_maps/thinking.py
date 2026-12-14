"""Support explicit chat-template selection and observables beyond raw token identity."""

from __future__ import annotations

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


def render_template(template, user, system=None, thinking=True):
    """Render a trusted embedded text-only GGUF template and require a working mode switch."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    if not template or not isinstance(user, str) or not user or type(thinking) is not bool:
        raise ValueError("expected a chat template, nonempty user text and boolean thinking mode")
    messages = []
    if system is not None:
        if not isinstance(system, str):
            raise ValueError("system message must be a string")
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    env = ImmutableSandboxedEnvironment()
    fmt = env.from_string(template)

    def render(mode):
        return fmt.render(
            messages=messages, tools=None, add_generation_prompt=True, enable_thinking=mode
        )

    rendered = render(thinking)
    if rendered == render(not thinking):
        raise ValueError("template did not distinguish enable_thinking settings")
    return rendered
