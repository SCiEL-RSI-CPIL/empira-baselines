"""Plain terminal output: colours when attached to a terminal, aligned tables, compact numbers."""
from __future__ import annotations

import os
import shutil
import sys

TTY = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if TTY else s


def bold(s): return _c("1", s)
def dim(s): return _c("2", s)
def green(s): return _c("32", s)
def red(s): return _c("31", s)
def yellow(s): return _c("33", s)
def blue(s): return _c("34", s)


def title(s): print("\n" + bold(s))
def ok(s): print(green("✓ ") + s)
def fail(s): print(red("✗ ") + s)
def warn(s): print(yellow("! ") + s)
def note(s): print(dim("  " + s))
def step(s): print(blue("→ ") + s)


def money(x) -> str:
    if x is None:
        return "—"
    x = float(x)
    return f"${x:.2f}" if x >= 0.995 or x == 0 else f"${x:.3f}"


def num(x, digits: int = 6) -> str:
    if x is None:
        return "—"
    if isinstance(x, int) or float(x).is_integer() and abs(x) < 1e12:
        return f"{int(x):,}"
    return f"{float(x):.{digits}g}"


def duration(s) -> str:
    if s is None:
        return "—"
    s = float(s)
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.0f} min"
    return f"{s / 3600:.1f} h"


def confirm(question: str, default: bool = False, assume_yes: bool = False) -> bool:
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        fail(question + "  (not asked: no terminal. Pass --yes to go ahead.)")
        return False
    ans = input(f"{question} [{'Y/n' if default else 'y/N'}] ").strip().lower()
    return default if not ans else ans in ("y", "yes")


def visible_len(s: str) -> int:
    n, skip = 0, False
    for ch in s:
        if ch == "\033":
            skip = True
        elif skip:
            skip = ch != "m"
        else:
            n += 1
    return n


def table(headers: list[str], rows: list[list], right: set | None = None, max_width: int | None = None):
    """Print rows under headers; columns in `right` are right-aligned. The last column is cut to the terminal width."""
    right = right or set()
    width = max_width or shutil.get_terminal_size((160, 40)).columns
    cells = [[str(c) for c in r] for r in rows]
    w = [max([len(h)] + [visible_len(r[i]) for r in cells]) for i, h in enumerate(headers)]
    used = sum(w[:-1]) + 2 * (len(w) - 1)
    w[-1] = max(8, min(w[-1], width - used))

    def fmt(vals, head=False):
        out = []
        for i, v in enumerate(vals):
            if i == len(vals) - 1 and visible_len(v) > w[i]:
                v = v[: w[i] - 1] + "…"
            pad = " " * max(0, w[i] - visible_len(v))
            out.append(pad + v if i in right else v + pad)
        line = "  ".join(out).rstrip()
        return dim(line) if head else line

    print(fmt(headers, head=True))
    for r in cells:
        print(fmt(r))


def bar(done: int, total: int, width: int = 12) -> str:
    total = max(total, 1)
    n = round(width * min(done, total) / total)
    return "█" * n + dim("░" * (width - n))
