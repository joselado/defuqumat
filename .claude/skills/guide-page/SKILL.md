---
name: guide-page
description: The procedure for rewriting one page of defuqumat's user guide (docs/guide/*.md, the mkdocs website) in the physics-first shape the user accepted on the pilot spirals.md - who owns which files when agents work in parallel, the order of the sections, the schematics (two to four, physically checked, light and dark, code folded), the snippets moved to Calculator.from_keywords and rerun, no new computations, heavy snippets sent to D22, the finish checks (mkdocs build --strict, check_guide.py, guide_facts_diff.py, the guide tests) and what goes in the report. Use whenever a guide page is rewritten, reshaped or given a sketch. Triggers - "rewrite the guide page", "the guide shape", "make the page teach the physics", "add a sketch to the guide".
---

# Rewriting a guide page

A rewritten page teaches the physics first and uses the code after. It keeps every
fact of the old page: every formula, call, number, link, refusal and printed output.
Reference text is folded, never deleted.

Read these first, in this order:

1. `.claude/rules/user-docs-style.md`, the whole file. Its last section, "The shape of
   a guide page", is the binding rule and wins over this skill where they differ.
2. `plans/guide-pedagogy.md`: the entry of your page in section 1, section 2, the
   schematics of your page in section 4, and the user's decisions in section 8.
3. `docs/guide/spirals.md`, the pilot the user accepted, as the model of the shape.
4. `docs/figures/spirals_sketch_bloch/plot.py` and `docs/figures/spirals_sketch_dm/plot.py`,
   as the model of a schematic, and `docs/figures/README.md` for the figure pipeline.

## Ownership

When several agents rewrite pages at once, each works in its own worktree and edits
only the pages and the figure folders it was given. Do not edit, unless the brief
names the file:

- `mkdocs.yml`, `docs/guide/index.md`, `paths.md`, `what-dft-describes.md`;
- `docs/figures/plot.py`, `docs/figures/style.py`, `docs/build_guide_pdf.py`;
- the rule files under `.claude/rules/`, `README.md`, `PLAN.md`.

A link to an anchor on another page may break when that page is rewritten. Link to
pages, not to anchors, unless the anchor is on a page you own. If a shared file needs
a change, say so in the report instead of making it.

## The order of the page

The rule lists the nine parts. In short:

1. The physical question as the first sentence, then "In this page we ...", naming the
   phenomenon, a material and an experiment before a call.
2. The table `| | In short |` of four rows: what we compute, what measures it, where it
   appears, the calls.
3. The simplest picture: 250 to 450 words on the simplest model, with a sketch, before
   the working equation. The effect is named after the mechanism.
4. Where it appears: three to five systems, as a catalogue.
5. The equation read in words, the calculation, reading the result. The toy cell first,
   then one real material where the repository already has it.
6. What the approximation leaves out, 100 to 150 words.
7. The Limits note: three to six visible limits, then
   `??? note "All the limits of ..., as tables"` and
   `??? note "What we checked, and the numbers"`.
8. Two "Things to try", each a small change of a snippet on the page.
9. The notebooks.

The voice is the rule's: simple English as a condensed matter physicist writes it,
"we", never "I", no contractions, no em-dashes, no semicolons in prose, mathematics
typeset.

## Sketches

Give every section whose mechanism can be drawn its own sketch, so two to four per
page.

- A sketch is `docs/figures/<page>_sketch_<name>/plot.py` and nothing else in the folder
  (no `compute.py`, no `data.npz`). It ends with `style.main(draw)` and writes
  `docs/guide/img/<page>_sketch_<name>.png` and `-dark.png`. Draw it with
  `python3 docs/figures/plot.py <page>_sketch_<name>`, with `docs/figures` on the path.
- On the page, the light and dark images come as a pair, as in the pilot, and the code
  folds under them as `??? example "Code of this figure (docs/figures/<id>/)"` with the
  `--8<--` include of `plot.py`.
- Read every sketch aloud in the text after it: what each panel shows, what to look at.
- Open both PNGs and look at them. Fix overlaps, cut labels and text that is unreadable
  on the dark theme.
- **A sketch must be physically right. A wrong sketch is worse than none.** Check each
  sign, direction, sense of rotation, axis label and limiting case against the code's
  convention, in its source and in `PLAN.md`, and against the physics. Write the
  convention as a comment in `plot.py` where it decides the picture (the pilot's
  "the moment turns by -q n, the sense of the code"). The pilot's own spinor equation
  had the phases of the two components exchanged against `system/spiral.py`, so check
  the old page's equations too, not only the new drawing.

## Snippets

- Every snippet builds its crystal with `Calculator.from_keywords` (angstrom and eV, the
  rule of 2026-10-22) and is executed again. Paste the real printed output, stdout only
  (no `[defuqumat] ...` line).
- If the keywords cannot express something (a `HUBBARD` card, a k-path card), the file
  stays, with one sentence on the page saying why.
- **If an output moves, find out whether the keywords caused it.** Run the old form of
  the snippet (the file route) on the same commit. If it moves the same way, the change
  is in the code since the page was written, not in the keywords, and the report says
  so with both numbers. The pilot's `-1.40272` meV became `-1.40350`, and the old file
  route gave `-1.40350` too.
- An existing figure's `compute.py` may be rerun when it is cheap.
- **No new computations** (decision 10 of the plan): no new materials, no new runs
  beyond the page's own snippets and figures. A real-material figure the page would like
  goes in the report as a proposal for the user.
- Name only materials whose physics you are certain of. Numbers from the published
  record are "about", with no years. Every claim about what the code does or refuses is
  checked in the source or in the current page, never written from memory.

## Where the runs go

On the workstation, one Python runs at a time under a 4 GB cap: every Python command
(pytest, mkdocs, matplotlib, a text-edit script) goes through the workstation wrapper
`tools/local/py1.sh` where it is present, with `PY1_WAIT=1800`. Batch the runs into a
few scripts, since the lock is shared. `defuqumat` is installed editable from the main
checkout, so a script run from a worktree needs `PYTHONPATH=<worktree>` (and
`<worktree>/docs/figures` for a figure); print `defuqumat.__file__` once.

A snippet of more than about a minute or about 2 GB goes to D22 through its shared CPU
queue. The recipe (bundles, the queue, logs, what to write down afterwards) is the
`remote-runs` skill; load it before any ssh. Never run tests marked slow. Do not push
and do not merge. Commit on your branch.

## Finish checks

Run all of them, and all must pass. On the workstation each goes through the wrapper
(`tools/local/py1.sh -m mkdocs build --strict`, `tools/local/py1.sh tools/check_guide.py`),
and one script that runs the four in turn takes the lock once.

```bash
mkdocs build --strict
python3 tools/check_guide.py
python3 tools/guide_facts_diff.py docs/guide/<page>.md --old master --allow <page>.allow
python3 -m pytest -m 'not slow' -q tests/unit/test_check_guide.py \
    tests/unit/test_facade_documentation.py tests/unit/test_guide_facts_diff.py
```

- `check_guide.py` checks coverage, includes, images and their dark twins, the sketch
  folders, the width of every table row (a `|` inside `$...$` in a table cell silently
  cuts the row, and the built HTML cannot show it), the nav and the prose.
- `guide_facts_diff.py` lists the code spans, links, numbers, formulas and admonition
  titles of the old page that are nowhere on the new one. Account for each item. Either
  bring it back, or put it in the allow file, one line per item,
  `kind<TAB>item<TAB>reason`, the first two fields copied from the report. A reason is a
  rerun output with its old and new value, or a deliberate correction you name. Keep the
  allow file in the scratchpad: it is evidence for the report, not a committed file.

## The report

Short, and in this order:

- the branch and the commit;
- each page with its outline and the words per section;
- each sketch by path, and what you checked in it against which source line;
- each snippet with its old and its new output, and for a moved output the old form's
  number on the same commit;
- the facts check: what `guide_facts_diff.py` listed, and the reason for each item;
- the claims you could not verify (these should have been left out of the page);
- anything a shared file needs.

After the writer, a second model rechecks the physics: the `guide-physics-checker` agent
on Fable with `effort: "high"`, given the page and the source but not the writer's
report. Its findings go back to the writer before the page goes to the user.
