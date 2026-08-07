"""Headless rewriting through the Claude Code CLI.

The UI needs to actually produce a rewrite, and the design rule for this package is
that no hosted API is called. `claude -p` threads that needle: it runs the same
Claude Code that is already installed and authenticated, billing the subscription
rather than per-token API credits, and it needs no key in this codebase.

The subprocess runs with no tools and no MCP servers — it is a pure text
transform. That keeps it fast, keeps it from wandering off to read files, and
means the only thing it can do is return prose.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

DEFAULT_TIMEOUT = 300


@dataclass
class RunResult:
    ok: bool
    text: str = ""
    error: str = ""
    seconds: float = 0.0


def cli_path() -> str | None:
    return shutil.which("claude") or (
        os.path.expanduser("~/.local/bin/claude")
        if os.path.exists(os.path.expanduser("~/.local/bin/claude"))
        else None
    )


def available() -> dict:
    path = cli_path()
    if not path:
        return {
            "available": False,
            "reason": (
                "the `claude` CLI is not on PATH. Install Claude Code, or use the Copy brief "
                "button and paste the brief into any Claude session instead."
            ),
        }
    return {"available": True, "path": path}


SYSTEM_PROMPT = (
    "You are rewriting a document to remove the statistical and stylistic signatures of "
    "AI-generated text, following a brief that was produced by a local analyzer.\n\n"
    "Rules:\n"
    "- Follow every constraint in the brief. The banned-word list and the meaning contract "
    "are hard requirements, not suggestions.\n"
    "- Regenerate each section from its meaning. Do not paraphrase sentence by sentence — "
    "unguided paraphrase increases detectability rather than reducing it.\n"
    "- Use only facts supplied in the brief. Never invent a statistic, date, name, or source. "
    "If a sentence needs a specific you do not have, write it without one and mark [NEEDS FACT].\n"
    "- Preserve numbers, quotes, and URLs from the meaning contract byte-for-byte.\n"
    "- Respect the word-count range in the brief. Do not pad. Adding words without adding "
    "information is itself a signal of generated text.\n\n"
    "Output the rewritten document as markdown and nothing else. No preamble, no commentary, "
    "no code fence around the whole document, no explanation of what you changed."
)


def rewrite(brief_markdown: str, *, timeout: int = DEFAULT_TIMEOUT, model: str = "") -> RunResult:
    """Run a rewrite brief through `claude -p` and return the rewritten document."""
    import time

    path = cli_path()
    if not path:
        return RunResult(ok=False, error=available()["reason"])

    cmd = [
        path,
        "-p",
        "--append-system-prompt", SYSTEM_PROMPT,
        # A pure text transform: no tools to call, no servers to load.
        "--strict-mcp-config",
        "--mcp-config", '{"mcpServers":{}}',
        "--disallowed-tools", "Bash,Read,Write,Edit,WebFetch,WebSearch,Agent,Task",
    ]
    if model:
        cmd += ["--model", model]

    started = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            input=brief_markdown,
            capture_output=True,
            text=True,
            timeout=timeout,
            # Run somewhere inert so no project's CLAUDE.md or settings leak into the rewrite.
            cwd=os.path.expanduser("~"),
        )
    except subprocess.TimeoutExpired:
        return RunResult(
            ok=False,
            seconds=time.monotonic() - started,
            error=f"the rewrite did not finish within {timeout}s. Try a shorter document, "
            "or use the Copy brief button and run it in a Claude session.",
        )
    except OSError as e:
        return RunResult(ok=False, error=f"could not run the claude CLI: {e}")

    seconds = time.monotonic() - started
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:600]
        return RunResult(
            ok=False,
            seconds=seconds,
            error=f"claude exited {proc.returncode}: {detail or 'no output'}",
        )

    text = _strip_wrapper(proc.stdout.strip())
    if not text:
        return RunResult(ok=False, seconds=seconds, error="claude returned an empty response")
    return RunResult(ok=True, text=text, seconds=seconds)


def _strip_wrapper(text: str) -> str:
    """Remove a fence around the whole document, if one was added despite the instruction."""
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return text
