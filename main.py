"""Agentic loop demo: an LLM writes Python code and self-corrects until tests pass."""

from __future__ import annotations

import os
import time
import traceback
from dataclasses import dataclass
from typing import Optional

import openai
from rich import box
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

console = Console()

MODEL = "gpt-5-nano"
MAX_ATTEMPTS = 5

SYSTEM_PROMPT = (
    "You are a coding agent. Write ONLY Python code inside ```python ... ``` blocks. "
    "Do not write any explanations outside the code block."
)

TASK = """\
Write a function `top_words(text, n)` that returns the n most frequent words in text.

Rules:
- Case-insensitive ("Go" and "GO" are the same word).
- Strip leading/trailing non-letter characters from each word ("go!" -> "go").
- Sort result by frequency descending; break ties alphabetically.
- If fewer than n unique words exist, return all of them.

Include these assertions verbatim at the end of your code:

assert top_words("the cat sat on the mat", 3) == ["the", "cat", "mat"]
assert top_words("Go go GO!", 1) == ["go"]
assert top_words("a b c", 5) == ["a", "b", "c"]
print("All tests passed!")
"""


@dataclass
class _GenResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    elapsed: float


def _step(n: int, label: str) -> None:
    console.print(f"  [bold white]Step {n}[/bold white]  [dim]{label}[/dim]")


def _print_banner() -> None:
    console.print()
    console.print(
        Panel(
            Text(TASK.strip(), style="cyan"),
            title="[bold white] TASK [/bold white]",
            border_style="bright_blue",
            box=box.DOUBLE_EDGE,
            padding=(1, 2),
        )
    )
    console.print()


def _print_stats(r: _GenResult) -> None:
    stats = (
        f"[dim]model[/dim] [white]{MODEL}[/white]"
        f"  [dim]·[/dim]"
        f"  [green]{r.prompt_tokens}[/green][dim] prompt[/dim]"
        f"  [dim]+[/dim]"
        f"  [yellow]{r.completion_tokens}[/yellow][dim] completion[/dim]"
        f"  [dim]=[/dim]"
        f"  [bold]{r.prompt_tokens + r.completion_tokens}[/bold][dim] tokens[/dim]"
        f"  [dim]·[/dim]"
        f"  [cyan]{r.elapsed:.1f}s[/cyan]"
    )
    console.print(f"    ↳ {stats}\n")


def _print_summary(
    attempt: int,
    success: bool,
    total_prompt: int,
    total_completion: int,
    total_elapsed: float,
) -> None:
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    table.add_column(style="dim")
    table.add_column()

    outcome = (
        f"[bold green]solved on attempt {attempt}/{MAX_ATTEMPTS}[/bold green]"
        if success
        else f"[bold red]failed after {MAX_ATTEMPTS} attempts[/bold red]"
    )
    table.add_row("Outcome", outcome)
    table.add_row("Model", f"[white]{MODEL}[/white]")
    table.add_row(
        "Total tokens",
        f"[green]{total_prompt}[/green] prompt  +  "
        f"[yellow]{total_completion}[/yellow] completion  =  "
        f"[bold]{total_prompt + total_completion}[/bold]",
    )
    table.add_row("Total time", f"[cyan]{total_elapsed:.1f}s[/cyan]")

    console.print(
        Panel(
            table,
            title="[bold white] Summary [/bold white]",
            border_style="bright_blue",
            box=box.DOUBLE_EDGE,
            padding=(0, 1),
        )
    )
    console.print()


def _has_complete_code_block(text: str) -> bool:
    """Return True once the closing ``` fence has arrived in the stream."""
    if "```python" not in text:
        return False
    return "```" in text.split("```python", 1)[1]


def _make_stream_panel(accumulated: str, done: bool) -> Panel:
    """Build the live-updating code panel from the accumulated stream text."""
    complete = _has_complete_code_block(accumulated)

    if complete or done:
        renderable = Syntax(
            _extract_code(accumulated),
            "python",
            theme="monokai",
            line_numbers=True,
        )
        title = "[bold white] Generated Code [/bold white]"
        border = "bright_blue"
    else:
        renderable = Text(accumulated, style="dim white")
        title = "[bold white] Generating... [/bold white]"
        border = "blue"

    return Panel(renderable, title=title, border_style=border, padding=(0, 1))


def _extract_code(text: str) -> str:
    if "```python" in text:
        return text.split("```python")[1].split("```")[0].strip()
    return text.strip()


def _generate_code(
    task: str,
    history: list[dict[str, str]],
    client: openai.OpenAI,
) -> _GenResult:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": task})

    accumulated = ""
    prompt_tokens = 0
    completion_tokens = 0

    t0 = time.perf_counter()
    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
    )

    with Live(
        _make_stream_panel("", done=False),
        console=console,
        refresh_per_second=15,
        vertical_overflow="visible",
    ) as live:
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                accumulated += chunk.choices[0].delta.content
                live.update(_make_stream_panel(accumulated, done=False))
            if chunk.usage:
                prompt_tokens = chunk.usage.prompt_tokens
                completion_tokens = chunk.usage.completion_tokens
        # Pin the final fully-rendered panel before exiting Live
        live.update(_make_stream_panel(accumulated, done=True))

    elapsed = time.perf_counter() - t0
    return _GenResult(
        content=accumulated,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        elapsed=elapsed,
    )


def run_agentic_loop(task: str) -> Optional[str]:
    """Execute: generate code -> run -> self-correct, repeating up to MAX_ATTEMPTS times."""
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    history: list[dict[str, str]] = []

    total_prompt = 0
    total_completion = 0
    total_elapsed = 0.0

    _print_banner()

    for attempt in range(1, MAX_ATTEMPTS + 1):
        console.rule(
            f"[bold yellow]  Attempt {attempt} / {MAX_ATTEMPTS}  [/bold yellow]"
        )
        console.print()

        # ── Step 1: Reasoning & Action (streaming) ────────────────────────────
        _step(1, "Reasoning & Action")
        result = _generate_code(task, history, client)

        total_prompt += result.prompt_tokens
        total_completion += result.completion_tokens
        total_elapsed += result.elapsed

        _print_stats(result)

        # ── Step 2: Tool Use — Python Interpreter ─────────────────────────────
        _step(2, "Tool Execution  (Python interpreter)")
        code = _extract_code(result.content)
        local_vars: dict = {}
        try:
            exec(code, {}, local_vars)  # noqa: S102
        except Exception as exc:  # noqa: BLE001  # exec runs arbitrary generated code
            error_msg = traceback.format_exc()
            console.print(
                Panel(
                    Text(error_msg.strip(), style="red"),
                    title=f"[bold red] {type(exc).__name__} [/bold red]",
                    border_style="red",
                    padding=(1, 2),
                )
            )
            console.print()

            # ── Step 3: Validator Feedback ────────────────────────────────────
            context_msgs = len(history) + 2  # +2 for the pair we're about to add
            _step(
                3,
                f"Validator Feedback  "
                f"[dim](context will grow to {context_msgs} messages)[/dim]",
            )
            console.print(
                "    [yellow]Sending traceback to agent for self-correction...[/yellow]\n"
            )

            history.append({"role": "assistant", "content": result.content})
            history.append(
                {
                    "role": "user",
                    "content": (
                        "Your code raised an error. Analyze it and rewrite the complete "
                        f"corrected code:\n\n{error_msg}"
                    ),
                }
            )
        else:
            console.print(
                Panel(
                    Text("All assertions passed!", style="bold green"),
                    title="[bold green]  SUCCESS  [/bold green]",
                    border_style="green",
                    box=box.DOUBLE_EDGE,
                    padding=(1, 1),
                )
            )
            console.print()
            _print_summary(attempt, True, total_prompt, total_completion, total_elapsed)
            return code

    _print_summary(MAX_ATTEMPTS, False, total_prompt, total_completion, total_elapsed)
    return None


if __name__ == "__main__":
    if not os.environ.get("OPENAI_API_KEY"):
        console.print(
            "[bold red]Error:[/bold red] OPENAI_API_KEY environment variable is not set."
        )
    else:
        run_agentic_loop(TASK)
