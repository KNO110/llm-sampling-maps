"""Human-readable CLI reports. Structured callers can always request --json."""

from __future__ import annotations

import json
import os
import sys
import textwrap
from fractions import Fraction

from .domain import bits


def color(text, code=34, stream=None):
    if (
        (stream or sys.stdout).isatty()
        and "NO_COLOR" not in os.environ
        and os.getenv("TERM") != "dumb"
    ):
        return f"\033[{code}m{text}\033[0m"
    return text


def safe(text):
    # A model completion or an untrusted filename must not control the terminal.
    return "".join(c if c.isprintable() or c in "\n\t" else ascii(c)[1:-1] for c in str(text))


def percent(x):
    return "n/a" if x is None else f"{100 * float(x):.6g}%"


def coordinate(v):
    """Shortest decimal among significant-digit formats that preserves the binary32 point."""
    for digits in range(1, 10):
        token = format(v, f".{digits}g")
        try:
            if bits(float(token)) == bits(v):
                return token
        except OverflowError:
            continue
    return str(v)


def point(coords):
    if isinstance(coords, dict):
        coords = list(coords.values())
    return "   ".join(f"{key} {coordinate(v)}" for key, v in zip(("T", "top-p", "min-p"), coords))


def render(command, result, args):
    lines = []

    def title(text):
        lines.append(color(safe(text), "1;34"))

    def row(label, text):
        lines.append(f"  {safe(label):<20} {safe(text)}")

    def counts(summary):
        stats = summary.get("stats") or {}
        title(f"{'Complete' if summary['complete'] else 'Partial'} map  |  {summary['mode']}")
        row("Settings", f"{int(summary['points']):,}    {int(summary['unknown']):,} unknown")
        if "regions" in summary:
            row("Partition", f"{summary['regions']:,} regions    {summary['answers']:,} answers")
        if stats.get("nodes") is not None:
            row(
                "Traversal",
                f"{stats['nodes']:,} prefixes    {stats.get('seconds', 0):.2f} s    {stats.get('reason', '')}",
            )

    def changes(values):
        for key, name in (
            ("token", "Token sequence"),
            ("final_text", "Final text"),
            ("verdict", "Verdict"),
        ):
            change = values.get(key)
            if not change:
                row(name, "Unavailable")
                continue
            status = change["status"]
            if status == "exact":
                status = f"{percent(change['upper'])}  exact"
            elif status == "bounded":
                status = f"bounded  {percent(change['lower'])} to {percent(change['upper']) if change['upper'] is not None else 'unknown'}"
            row(name, status)
            if change.get("point"):
                row("", point(change["point"]))
            if change.get("first_difference") is not None:
                row("", f"First differing token at index {change['first_difference']:,}")

    if command == "examples":
        title("Recorded examples")
        row("Map", "Model                Seed   Answers   Longest")
        for key, x in result.items():
            row(
                "demo:" + key,
                f"{x['model']:<20} {x['seed']:>4}   {x['answers']:>7}   {x['max_length']:>7,}",
            )
        lines.extend(["", "  lsm summary demo:power", "  lsm view"])
    elif command == "doctor":
        title("LLM Sampling Maps  |  " + result["version"])
        row("Python", result["python"])
        row("Core", result["core"])
        row("RNG", result["rng"])
        for k, name in [
            ("viewer", "Offline viewer"),
            ("llama", "llama.cpp"),
            ("transformers", "Transformers"),
            ("mcp", "MCP server"),
        ]:
            row(name, result[k])
        row("Examples", str(result["examples"]) + " installed")
        for hint in result["hints"]:
            lines.append("  " + safe(hint))
    elif command == "init":
        title("Created " + result["config"])
        row("Backend", result["backend"])
        row("Next", result["next"])
    elif command == "summary":
        counts(result)
        row("Seed", f"{result['seed']}    top-k {result['top_k']}")
        if result["answers"]:
            row(
                "Output length",
                f"{result['min_length']:,} to {result['max_length']:,} tokens    {result['at_limit']:,} at limit",
            )
        row("Answers", "    ".join(f"{n:,} {k}" for k, n in result["verdict_counts"].items()))
        row(
            "Numeric share",
            "    ".join(f"{percent(n)} {k}" for k, n in result["numeric_shares"].items()),
        )
        anchor = result["anchor"]
        row("Reference", point(anchor["point"]))
        row(
            "Result",
            f"{anchor.get('verdict') or anchor['status']}    {anchor.get('tokens', 'n/a')} tokens",
        )
        for key, axis in result["axes"].items():
            row(
                key.replace("_", "-"),
                f"{coordinate(axis['min'])} to {coordinate(axis['max'])}    {axis['count']:,} {axis['kind']} values",
            )
        if result["largest"]:
            lines.append("")
            row("Largest", "Tokens    Verdict     Share")
            for x in result["largest"]:
                row(
                    f"#{x['label']:03}",
                    f"{x['tokens']:>6,}    {x['verdict'] or 'unrated':<11} {percent(x['numeric_share'])}",
                )
    elif command == "query":
        if args.stability:
            title("Nearest changes  |  " + result["status"].replace("_", " "))
            if result.get("point"):
                row("Reference", point(result["point"]))
                if result["status"] == "known":
                    changes(result.get("changes", result))
        else:
            title("Selected point  |  " + result["status"])
            row("Coordinates", point(result["point"]))
            if result["status"] == "known":
                row(
                    "Answer",
                    f"#{result['label']:03}    {result.get('verdict') or 'unrated'}    {result['stop']}",
                )
                row("Tokens", result.get("tokens", len(result.get("ids", []))))
                if "text" in result:
                    text = result.get("final_text", result["text"])
                    if text is None:
                        text = "No completed final answer."
                    lines.extend(["", textwrap.indent(safe(text), "  ")])
            else:
                row("Coverage", "This point has not been computed.")
    elif command in ("view", "export"):
        title("Offline viewer")
        row("HTML", result["file"])
        if command == "view" and not result["opened"]:
            row("Next", "Open the HTML file in a browser.")
    elif command == "compare":
        title("Comparison  |  " + args.field.replace("_", " "))
        for k, n in result.items():
            row(
                k.replace("_", " ").title(),
                percent(Fraction(n)) if args.numeric else f"{int(n):,} settings",
            )
    elif command == "status":
        counts(result)
        row(
            "Progress",
            f"{result['nodes']:,} prefixes    {result['pending']:,} pending    {result['seconds']:.2f} s",
        )
        row("Complete to", f"{result['complete_through']:,} tokens")
    elif command == "audit":
        title("Head audit  |  " + result["status"])
        row("Probes", f"{result['checked_probes']:,} of {result['planned_probes']:,}")
        row("Heads", f"{result['verified_heads']:,} of {result['heads']:,} verified")
    elif command == "measure":
        title("Answer shares")
        row("Label", "Numeric       Coordinates")
        for k, r in result.items():
            row(
                f"#{k:03}" if k else "Unknown",
                f"{percent(r['numeric_share']):<13} {int(r['points']):,}",
            )
    elif command == "growth":
        title("Prefix growth")
        row("Token limit", "Prefixes      Answers       Continuing")
        for x in result:
            row(f"{x['limit']:,}", f"{x['prefixes']:<13,} {x['answers']:<13,} {x['continuing']:,}")
    elif command == "benchmark":
        title("Benchmark")
        row("Method", "Seed     Limit    Prefixes    Seconds   Coverage")
        for r in result["results"]:
            s = r["report"].get("summary", r["report"])
            stats = s["stats"]
            row(
                r["method"],
                f"{r['seed']:<8} {r['limit']:<8} {stats['nodes']:<11,} {stats['seconds']:<9.3f} {percent(1 - Fraction(int(s['unknown']), int(s['points'])))}",
            )
    elif command in (
        "build",
        "search",
        "stability",
        "resume",
        "window",
        "snapshot",
        "replay",
        "verify",
    ):
        counts(result.get("summary", result))
        if "status" in result:
            row("Reference", result["status"].replace("_", " "))
            changes(result)
        if result.get("map"):
            row("File", result["map"])
        if result.get("checkpoint"):
            row("Checkpoint", result["checkpoint"])
    else:
        return json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False)
    return "\n".join(lines)


def hint(exc, command):
    text = str(exc).lower()
    if "viewer unavailable" in text:
        return "Run lsm doctor to inspect the installed features."
    if "outside" in text or "not in" in text or "coordinate" in text:
        return "Use lsm summary MAP to check the axis ranges and grid values."
    if "profile" in text and command == "compare":
        return "Check the prompt, tokenizer and seed before using --cross-profile."
    if "checkpoint" in text or "tree.sqlite3" in text:
        return "Use lsm status WORK to inspect an existing checkpoint."
    if isinstance(exc, FileNotFoundError):
        return "Check the path. TOML file paths are relative to the configuration file."
    return None
