#!/usr/bin/env python3
"""List the facts of a guide page that a rewrite lost.

A rewrite of a page of ``docs/guide/`` (the physics-first shape of
``.claude/rules/user-docs-style.md``) must keep every formula, call, number,
link and refusal of the old page. This script compares the page at a git ref
with the working copy (or with a second ref) and lists, per kind, what is on the
old page and nowhere on the new one:

- inline code spans; one still counts as present if the same text is inside a
  fenced block of the new page;
- links and images, by target;
- numbers, with their unit where one follows (``0.12 mRy``, ``1.2x``); these are
  taken from prose, formulas and fenced blocks alike, since a printed output is a
  fence; integers below 10 with no unit are not counted;
- formulas, display and inline, compared with all whitespace removed whatever
  their delimiters, so a formula that moved from display to inline is kept;
- admonition titles (``!!! note "..."``, ``??? example "..."``).

Every missing item is printed as ``kind<TAB>item``, the form an allow file takes:
one item per line, a tab, and a non-empty reason (a rerun output, a deliberate
correction). Lines starting with ``#`` are comments. The exit status is 0 when
every missing item is allowed, 1 when one is not, and 2 when the page cannot be
read at the ref or the allow file is malformed.

    python3 tools/guide_facts_diff.py docs/guide/spirals.md --old master
    python3 tools/guide_facts_diff.py docs/guide/spirals.md --old 85dd2403 --new HEAD
    python3 tools/guide_facts_diff.py docs/guide/spirals.md --allow spirals.allow

It reads text only and imports nothing from ``defuqumat``.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("code", "link", "number", "formula", "admonition")

FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
INLINE_CODE = re.compile(r"(`+)(.+?)\1")
ADMONITION = re.compile(r"^[ \t]*(?:!!!|\?\?\?\+?)[ \t]+[\w-]+(?:[ \t]+[\w-]+)*"
                        r"[ \t]+\"([^\"]*)\"")
LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
REF_LINK = re.compile(r"^[ \t]*\[[^\]]+\]:[ \t]*<?(\S+?)>?(?:[ \t]+.*)?$", re.M)
AUTOLINK = re.compile(r"<(https?://[^>\s]+)>")
DISPLAY_MATH = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", re.S)
INLINE_MATH = re.compile(r"(?<![\\$])\$(?!\$)((?:\\\$|[^$\n])+?)(?<!\\)\$|\\\((.+?)\\\)")

UNITS = ("mRy", "Ry", "meV", "eV", "Ha", "mHa", "bohr", "Bohr", "angstrom", "Å",
         "nm", "pm", "fs", "ps", "ms", "s", "min", "h", "K", "GPa", "kbar", "THz",
         "GHz", "cm^-1", "cm⁻¹", "mu_B", "μ_B", "\\mu_B", "μB", "MB", "GB", "kB",
         "KB", "%", "x", "deg", "°", "rad", "V", "mV", "T", "Ry/bohr", "eV/Å",
         "C/m^2", "e")
UNIT = "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True))
NUMBER = re.compile(r"(?<![\w.\-−+/\\])([-−+]?\d+(?:\.\d+)?(?:[eE][-+−]?\d+)?)")
AFTER = re.compile(r"(?:[ \t]*\$)?[ \t]*(?:\\,|~)?[ \t]*(" + UNIT + r")(?![\w])")


def _blank(match: re.Match) -> str:
    """Replace a match by spaces and newlines, so line numbers survive."""
    return re.sub(r"[^\n]", " ", match.group(0))


def _line(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


SCI = re.compile(r"(?:(\d+(?:\.\d+)?)[ \t]*\\times[ \t]*)?10\^\{?([-−]?\d+)\}?")


def _sci(m: re.Match) -> str:
    """``3\\times 10^{-6}`` as ``3e-6``, padded so positions do not move."""
    token = f"{m.group(1) or '1'}e{m.group(2).replace('−', '-')}"
    return token + " " * (len(m.group(0)) - len(token))


def _numbers(text: str, offset_line, out: dict) -> None:
    text = SCI.sub(_sci, text)
    for m in NUMBER.finditer(text):
        token = m.group(1).replace("−", "-").lstrip("+")
        rest = text[m.end():]
        if rest[:1].isalpha() or rest[:1] == "_":
            unit = AFTER.match(rest)
            if not unit or unit.start(1) != 0:
                continue        # glued to a word: angle2, 3D, 8f
        if rest[:1] == "." and rest[1:2].isalnum():
            continue            # a file name or a version: h-chain.in, 7.5.1
        unit = AFTER.match(rest)
        if unit and unit.group(1) == "x" and unit.start(1) != 0:
            unit = None         # 4 x 4 is a mesh; 1.2x is a ratio
        if unit:                # 1.2x and 50% glued, 0.12 mRy spaced
            glue = "" if unit.group(1) in ("x", "%") else " "
            token = f"{token}{glue}{unit.group(1)}"
        if not unit and re.fullmatch(r"-?\d", token):
            continue
        out.setdefault(token, offset_line(m.start()))


def extract(text: str) -> dict[str, dict[str, int]]:
    """Every fact of a page, as ``{kind: {item: first line on the page}}``.

    The extra key ``"fenced"`` holds the text of the fenced blocks, which is
    where a code span may have moved to.
    """
    facts = {kind: {} for kind in KINDS}
    fenced, prose = [], []
    fence = None
    for n, line in enumerate(text.splitlines(), 1):
        m = FENCE.match(line)
        if fence is not None:
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) \
                    and not line.strip()[len(m.group(1)):].strip():
                fence = None
            else:
                fenced.append(line)
                _numbers(line, lambda _pos, n=n: n, facts["number"])
            prose.append("")
            continue
        if m:
            fence = m.group(1)
            prose.append("")
            continue
        prose.append(line)
        t = ADMONITION.match(line)
        if t and t.group(1).strip():
            facts["admonition"].setdefault(t.group(1).strip(), n)
    facts["fenced"] = "\n".join(fenced)

    body = "\n".join(prose)
    for m in INLINE_CODE.finditer(body):
        facts["code"].setdefault(m.group(2).strip(), _line(body, m.start()))
    body = INLINE_CODE.sub(_blank, body)

    # Display math: the formula, and its numbers, then it is blanked.
    for m in DISPLAY_MATH.finditer(body):
        inner = m.group(1) if m.group(1) is not None else m.group(2)
        _formula(inner, _line(body, m.start()), facts)
        _numbers(inner, lambda pos, s=m.start(): _line(body, s + pos), facts["number"])
    body = DISPLAY_MATH.sub(_blank, body)
    # Inline math: the formula, then only its delimiters are blanked, so that
    # "$-1.403$ meV" is read by the prose scan as a number with its unit.
    for m in INLINE_MATH.finditer(body):
        inner = m.group(1) if m.group(1) is not None else m.group(2)
        _formula(inner, _line(body, m.start()), facts)
    body = INLINE_MATH.sub(_unwrap, body)

    for pattern in (LINK, REF_LINK, AUTOLINK):
        for m in pattern.finditer(body):
            facts["link"].setdefault(m.group(1), _line(body, m.start()))
    body = re.sub(r"\]\([^)]*\)", _blank, body)        # targets; the text stays
    body = REF_LINK.sub(_blank, body)
    body = AUTOLINK.sub(_blank, body)
    body = re.sub(r"<[^>\n]+>", _blank, body)          # HTML tags
    body = re.sub(r"&#?\w+;", _blank, body)             # entities
    body = re.sub(r"^[ \t]*(?:\d+\.|#+)[ \t]", _blank, body, flags=re.M)  # list numbers
    _numbers(body, lambda pos: _line(body, pos), facts["number"])
    return facts


def _unwrap(m: re.Match) -> str:
    """Inline math with its delimiters turned into spaces, its content kept."""
    g = 1 if m.group(1) is not None else 2
    return (" " * (m.start(g) - m.start()) + m.group(g)
            + " " * (m.end() - m.end(g)))


def _formula(inner: str, line: int, facts: dict) -> None:
    key = re.sub(r"\s+", "", inner).rstrip(".,;")
    key = re.sub(r"\{([A-Za-z0-9])\}", r"\1", key)     # \mathbf{q} is \mathbf q
    if key and not NUMBER.fullmatch(key.replace("−", "-")):   # $-2.73$ is a number
        facts["formula"].setdefault(key, line)


def _present(kind: str, item: str, new: dict) -> bool:
    if item in new[kind]:
        return True
    if kind == "code":
        return re.search(rf"(?<![\w]){re.escape(item)}(?![\w])", new["fenced"]) is not None
    if kind == "formula":
        return any(item in f for f in new["formula"])
    return False


def diff(old: str, new: str):
    """What the new page lost: ``({kind: [(item, old line)]}, {kind: count on old})``."""
    a, b = extract(old), extract(new)
    missing = {kind: sorted(((item, line) for item, line in a[kind].items()
                             if not _present(kind, item, b)), key=lambda x: x[1])
               for kind in KINDS}
    return missing, {kind: len(a[kind]) for kind in KINDS}


def read_allow(text: str) -> dict[tuple[str, str], str]:
    """``{(kind, item): reason}`` from an allow file; raise on a bad line."""
    allowed = {}
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.strip("\n").split("\t")
        parts[0] = parts[0].strip()
        reason = "\t".join(parts[2:]).strip()
        if len(parts) < 3 or parts[0] not in KINDS or not reason \
                or reason.startswith("(old line"):
            raise ValueError(f"allow file line {n}: want kind<TAB>item<TAB>reason, "
                             f"with kind one of {', '.join(KINDS)}: {line!r}")
        allowed[(parts[0], parts[1])] = reason
    return allowed


def report(missing, counts, allowed, label: str) -> tuple[str, int]:
    """The text of the report and the exit status."""
    out = [f"guide_facts_diff: {label}"]
    bad = 0
    used = set()
    for kind in KINDS:
        items = missing[kind]
        out.append(f"{kind}: {counts[kind]} on the old page, {len(items)} missing")
        for item, line in items:
            reason = allowed.get((kind, item))
            if reason is None:
                bad += 1
                out.append(f"  {kind}\t{item}\t(old line {line})")
            else:
                used.add((kind, item))
                out.append(f"  allowed: {kind}\t{item}\t{reason}")
    for kind, item in sorted(set(allowed) - used):
        out.append(f"allow entry that matched nothing: {kind}\t{item}")
    if not any(counts.values()):
        out.append("the old page has no facts at all; is it the right page?")
        bad += 1
    elif not any(missing.values()):
        out.append("nothing missing")
    elif bad:
        out.append(f"{bad} missing and not allowed")
    else:
        out.append("every missing item is allowed")
    return "\n".join(out), int(bad > 0)


def _git_show(ref: str, path: str) -> str:
    run = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT,
                         capture_output=True, text=True)
    if run.returncode != 0:
        raise FileNotFoundError(f"cannot read {path} at {ref}: {run.stderr.strip()}")
    return run.stdout


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("page", help="the page, e.g. docs/guide/spirals.md or spirals.md")
    parser.add_argument("--old", default="master", help="the ref of the old page")
    parser.add_argument("--new", default=None,
                        help="the ref of the new page (default: the working copy)")
    parser.add_argument("--allow", default=None, help="the allow file")
    args = parser.parse_args(argv)

    page = Path(args.page).resolve() if Path(args.page).is_absolute() else Path(args.page)
    if page.is_absolute():
        page = page.relative_to(ROOT.resolve())
    if len(page.parts) == 1:
        page = Path("docs/guide") / page
    try:
        old = _git_show(args.old, page.as_posix())
        if args.new is None:
            new = (ROOT / page).read_text()
            label = f"{page}, {args.old} -> working copy"
        else:
            new = _git_show(args.new, page.as_posix())
            label = f"{page}, {args.old} -> {args.new}"
        allowed = read_allow(Path(args.allow).read_text()) if args.allow else {}
    except (FileNotFoundError, ValueError, OSError) as err:
        print(f"guide_facts_diff: {err}", file=sys.stderr)
        return 2
    missing, counts = diff(old, new)
    text, status = report(missing, counts, allowed, label)
    print(text)
    return status


if __name__ == "__main__":
    sys.exit(main())
