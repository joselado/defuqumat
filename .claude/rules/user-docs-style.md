---
paths:
  - "README.md"
  - "docs/**"
  - "notebooks/**"
  - "performance/README.md"
---

*Set by the user on 2026-10-13, after the README was rewritten in this style (the
first rewrite they approved). It is the voice for every user-facing text in this
project, and it wins over the global voice file (long chained sentences) wherever
the two disagree. The long-term goal is that all user-facing text reads this way:
any user-facing text that is written new, or rewritten for any reason, is written
in this style.*

## The style for user-facing text: simple English, written by a physicist

**Who reads it.** A condensed matter physicist who knows the physics and some
Python. **Who writes it.** A physicist whose English is good but not native: plain
words, short sentences, nothing idiomatic. The physics stays exact; only the
language gets simpler.

**What it covers.** `README.md`, the user guide `docs/guide/` and anything else under `docs/`
meant for a user, the prose cells of the notebooks and `notebooks/README.md`,
`performance/README.md`. It does **not** cover `PLAN.md`, `OPEN.md`, `notes/`,
`PERFORMANCE.md`, code, comments or docstrings: those are the record, and they stay
exact, technical and numeric as `CLAUDE.md` says.

### Sentences
- One fact per sentence. Most sentences are 8 to 20 words.
- No chains of clauses joined by colons, semicolons or "which is". Start a new
  sentence instead.
- Small connectors carry the logic: "so", "also", "then", "for example", "because",
  "this is", "here". Example: "Also `conv_thr` has the same meaning, so the SCF
  stops at the same point as in `pw.x`."
- A definition starts with "This is ..." or "It says how ...", not an appositive
  hung on the end of a long sentence.
- A question can open a paragraph: "What does a scanning-tunnelling microscope see?"
- No contractions, no em-dashes, no exclamation marks, no emojis.

### Words
- Common words over literary ones: "normal" not "ordinary", "if you do not give X"
  not "X defaults to", "shows step by step" not "walks through", "gives an error"
  not "is refused" (in running prose; "refuses" is fine as a section word),
  "creates" not "induces", "is zero" not "vanishes", "pushes up" not "raises".
- No idioms or phrasal flourishes: "point at", "read off", "carry on", "on the way
  out", "put back", "worth its cost".
- No possessive chains on things: "the header of the pseudopotential file", not
  "the dataset's header"; "the D2 pair sum of Grimme" is fine, as is the plain
  "Grimme's D2" in a table cell.
- Physics vocabulary stays exactly as it is: SCF, namelist, card, pseudopotential,
  Berry curvature, clamped-ion, Stoner continuum, k-mesh, variational. The reader
  knows these words; simplifying them would be wrong.
- "We" for what the code and the authors do ("we compared", "we solve"), "you" for
  the reader's choice ("you choose", "you need"), "the code" when "we" would be
  unclear.

### What stays
- Every formula, every call, every input variable, every number, every link and
  every table row. A rewrite in this style changes the language, never the content.
- Formulas are introduced by a short sentence that ends in a colon and followed by
  one or two sentences that say what they mean.
- In a catalogue (a bulleted list of features), each bullet starts with the bold
  name, then short sentences, then the call and the notebook at the end.

### Before and after
Before: "The pseudopotentials are read from the names on the `ATOMIC_SPECIES` card,
in UPF format, from `pseudo_dir`, which defaults to the input file's own directory;
a crystal of your own is an input file you write and the UPF files you fetched put
in that directory."

After: "The pseudopotentials are UPF files. The code reads their names from the
`ATOMIC_SPECIES` card and looks for them in `pseudo_dir`. If you do not give
`pseudo_dir`, the code looks in the folder of the input file. So, to compute your
own crystal, you write an input file and put the UPF files in that folder."

`README.md` as of 2026-10-13 is the reference example of the whole style.

### The user guide speaks as "we" (the user's decision, 2026-10-15)

For the user guide website (`docs/guide/*.md`) the user asked for first person and simple
English "like 'here we will compute...', similar to how it is in pyqula user guide". The
model is `documentation/guide/` of the pyqula repository (`bands-and-dos.md`,
`mean-field.md`). What that changes from the rule above, for the guide only:

- A page opens with the physical question, and "In this page we compute ..." comes
  second (the user's decision of 2026-11-27, which changes this sentence of
  2026-10-15), a section with what we do next ("We
  now ...", "Let us now ...", "Here we take ..."), and the code is introduced by "We
  compute it with `calc.get_x()`". "We" is the default subject, "you" is the reader's own
  choice, never "I".
- Sentences stay simple but are not choppy: two facts may be joined with ", so", "and",
  "which is", "meaning that", or an appositive ("the density of states, the number of
  states at each energy"). A long run of very short sentences is what to avoid now. No
  semicolons and no long colon chains, as before.
- Everything under "What stays" above still holds: every formula, call, number, link and
  printed output is kept exactly.

### Examples use the keyword input (the user's decision, 2026-10-22)

The user's words: "from now on, any example will use this input type, and the docs will
be adapted to it when we have time". So every **new** example (a snippet in the README or
the guide, a notebook cell, a `compute.py` of a guide figure) builds its crystal with
`Calculator.from_keywords`, in angstrom and eV, and not with a `pw.x` file.

- **The existing examples are not rewritten now.** They move to keywords when the user
  asks for that pass, or when a page is rewritten for another reason. Until then a page
  may show both forms.
- **Where the keywords cannot say it, the file stays.** The `qe` dictionary reaches only
  the namelists, so a `HUBBARD` card, a k-path card or any other card that
  `pw_input_text` does not write still needs an input file (`PLAN.md` P159, "What is
  outstanding"). Such an example says in one sentence why it uses a file. The better fix
  is a keyword for that card, so record the case in P159 rather than working around it.
- **The `pw.x` file route stays documented**, in its own section of `own-crystal.md`,
  because a reader with an existing QE input still needs it.

### The shape of a guide page (the user's decisions of 2026-11-27, pilot `spirals.md`)

The user asked for a guide that teaches the physics first ("what does it mean physically,
which types of systems one can describe, which types of phenomena"), with schematics,
materials and phenomenology, "and of course to use the code after". The plan is
`plans/guide-pedagogy.md`, its section 8 holds the ten decisions, and `docs/guide/spirals.md`
is the pilot the user read and accepted ("looks good, some additional sketch can also be
nice"). Every page that is rewritten takes this shape, in this order:

1. **The question first.** The first sentence is the physical question. "In this page we
   ..." is the second sentence, and it names the phenomenon, a material and an experiment
   before a call.
2. **A table of four rows**, header `| | In short |`: what we compute, what measures it,
   where it appears (materials), the calls.
3. **The simplest picture.** One section of 250 to 450 words before the working equation
   of the page. It builds the mechanism on the simplest model (two levels, a chain, two
   spins), shows a schematic, and names the effect after the mechanism.
4. **Where it appears.** A catalogue of three to five systems: the material, what is seen
   in it, which experiment sees it. Numbers from the published record are "about", with no
   year citations. Name only materials whose physics is certain.
5. **The equation read in words, the calculation, reading the result.** The toy cell first,
   then one real material where the repository already has it. Snippets use
   `Calculator.from_keywords` and are executed again, with the real printed output.
6. **What the approximation leaves out.** 100 to 150 words on the physics this calculation
   gets wrong or misses (the functional, the adiabatic assumption, temperature), which is
   not the same as what the code refuses.
7. **The Limits note, short and visible**: the three to six limits a reader meets first,
   then `??? note "All the limits of ..., as tables"` with every refusal as a row
   (combination, what the code does, why or what to do), then
   `??? note "What we checked, and the numbers"` with the check numbers. Nothing is
   deleted: every refusal and number of the old note is in one of the three.
8. **Two "Things to try"**, each a small change of a snippet on the page with a physical
   question.
9. **The notebooks.**

**Schematics** are matplotlib sketches in `docs/figures/<page>_sketch_<name>/plot.py` (no
`compute.py`), light and dark, with their code folded under the figure. The user asked for
more of them after the pilot: give every section whose mechanism can be drawn its own sketch,
so in practice two to four per page, each read aloud in the text after it.

The procedure for rewriting a page is the `guide-page` skill, with the agents
`guide-page-writer` (Opus) and `guide-physics-checker` (Fable). `tools/guide_facts_diff.py
docs/guide/<page>.md --old <ref>` lists every code span, link, number, formula and admonition
title of the old page that the new one lost, and `tools/check_guide.py` checks the sketch
folders and the cell count of every table row.
