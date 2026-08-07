---
name: humanizer
description: Analyze and rewrite content that reads as AI-generated, using the local Humanizer MCP server. Use this whenever someone wants to know why a draft sounds like AI, has been flagged by a detector (GPTZero, Originality, Turnitin, Copyleaks, Pangram), asks to "humanize" or "de-AI" text, wants a draft to sound more human or more like their own voice, or asks you to check content before publishing. Also use it for managing that knowledge base — adding folders of their writing, facts, banned words, or style rules — and whenever they mention voice, tone consistency, or making marketing copy sound less generic. Reach for this even when they don't name the tool, as long as the underlying need is "this reads like a machine wrote it."
---

# Humanizer

Humanizer is a local MCP server that scores content the way AI detectors do, explains
sentence by sentence what would flag, and helps rewrite it grounded in the user's own
writing and facts. Everything runs on their machine; no text is uploaded and no API key
is involved.

## The one thing to get right

**`humanize` does not rewrite anything. You do.**

It analyzes the draft, extracts what each section must preserve, retrieves the user's
voice and facts, and returns all of that as `instructions` — a brief. You then write the
rewrite yourself and call `verify_rewrite` to check it.

This is deliberate. The server contains no language model, which is what makes it free to
run under a Claude Code subscription instead of a metered API. If you paste the brief back
to the user as though it were the finished text, you have skipped the actual work.

## Before you start

Call `kb_status`. It tells you which project is active and whether the knowledge base can
actually support a rewrite. The `readiness` field is the part that matters — and it matters
much more for rewriting than for analysis:

| readiness | Effect on analysis | Effect on rewriting |
|---|---|---|
| `READY` | Judged against their own writing | Proceed normally |
| `VOICE ONLY` | Judged against their own writing | Voice matches, but there are no real specifics to swap in, so it will still read generic. Offer to add facts. |
| `THIN` | Baselines are shipped estimates | Voice matching is weak |
| `EMPTY` | Baselines are shipped estimates; findings are still accurate | No voice to match and no facts to inject. The result will be competent generic prose, not *theirs*. |

**Analysis works fine with an empty knowledge base** — the rules and statistics don't depend
on it, and only the predictability verdict softens to "provisional." So don't lead with a
warning on an analysis-only request; a sentence noting the baselines are generic is enough.

For a **rewrite**, say it up front if you can. If you only get one turn to report, say it
clearly alongside the result instead — the point is that they know before they publish, not
that it arrives in a particular order.

## The workflow

### 1 · Analyze

```
analyze(text=..., content_type="blog")
```

`content_type` is one of `blog`, `email`, `linkedin`, `newsletter`, `proposal`, `docs`,
`generic`. It selects which baseline to judge against — marketing copy is allowed
vocabulary that would be damning in a memo, so picking the right one matters. Infer it
from context; ask only if genuinely ambiguous.

Pass `file_path` instead of `text` for `.md`, `.txt`, or `.docx` on disk.

You get back a risk score, findings ranked by severity, and a path to an HTML report with
a sentence heatmap. Each finding carries `title`, `explanation` (why detectors react),
`fix` (what to do instead), and `examples` (the actual spans).

**If they only asked why it sounds like AI, stop here.** That's a complete answer, not half
of one. Lead with the through-line — the one sentence that explains what's actually wrong —
then the specific findings in the user's terms, each with the fix. Quote the flagged spans;
they're far more convincing than the category names. If the request was to give someone else
feedback, translate findings into things a writer can act on rather than metric names.

Don't offer a rewrite if they've declined one. Do offer if they haven't said either way and a
rewrite would obviously help.

### 2 · Get the brief

```
humanize(text=..., content_type="blog", strength="standard")
```

| strength | Use when |
|---|---|
| `light` | Structure is right, you just want the tells gone. Sentence-level fixes only. |
| `standard` | The default. Re-flow paragraphs, rewrite openers and closers, inject facts. |
| `deep` | The draft is structurally formulaic, not just badly worded. Re-outline sections. |

**Let the knowledge base temper that choice.** `deep` re-outlines a section from its meaning
contract, which works when you have facts and voice samples to rebuild *with*. On an `EMPTY`
or `THIN` knowledge base, prefer `standard` even when the structure is formulaic — otherwise
you are reconstructing from nothing, and fluent-but-hollow prose is the failure mode that
replaces the one you set out to fix.

Read the returned `instructions` in full before writing. It contains, per section: the
original text, a meaning contract (claims, entities, numbers, quotes, URLs, keywords that
must survive), the specific findings in that section, passages of the user's own writing
to match, and facts you may use.

Also check `kb_warning` — if it's set, the knowledge base is thin and you should mention
that when you report results.

### 3 · Write the rewrite

Follow the brief. The constraints that matter most, and why:

- **Regenerate, don't paraphrase.** Rebuild each section from its meaning rather than
  swapping words in existing sentences. Unguided paraphrase measurably *increases*
  detectability — it keeps the underlying rhythm and adds a second fingerprint on top.
- **Never invent a specific.** Use only facts supplied in the brief. If a sentence needs a
  number or a source you don't have, write it without one and mark `[NEEDS FACT]`.
  Fabricated statistics are the single fastest way to discredit the output.
- **Preserve the contract verbatim.** Numbers, quotes, and URLs come through byte-identical.
  The contract's *entity* list is extracted mechanically from capitalised words, so it
  sometimes catches an ordinary word from a heading. When an "entity" is also on the banned
  list, it's an extraction artifact and **the banned list wins**. Genuine proper nouns —
  people, companies, products — always survive.
- **Vary sentence length deliberately.** Uniform sentence length is the most-used detector
  signal. Every paragraph should contain at least one sentence noticeably shorter than its
  neighbours.
- **Respect the word-count range** in the brief. Padding to sound thorough is itself a tell.
  When the brief also asks for a concrete anchor in every paragraph and you have no facts to
  supply one, **cut rather than pad** — coming in under the range is fine, inventing filler to
  reach it is not. Specificity beats length every time.
- **Honour the banned-word list**, and don't substitute a different word from the same family.
  This list is broader than the vocabulary findings from `analyze`: it merges the user's own
  banned terms with every flagged word in the document, so a word can appear here without a
  corresponding finding.

### What to do with `[NEEDS FACT]`

Leave the markers **inline** where the gap is, and also list them at the end of your reply so
they can't be missed. Say plainly that they must be filled or cut before publishing.

They aren't a failure — they're the honest output of refusing to invent a statistic, and they
point at exactly the places where a real number would do more for the piece than any further
rewriting. If there are several, that's a strong signal to suggest adding facts to the
knowledge base rather than running another rewrite round.

### 4 · Verify

```
verify_rewrite(original=..., rewrite=..., content_type="blog", strength="standard")
```

Pass the same `strength` you rewrote at — it scales how strictly drift is judged, because a
deep rework is *supposed* to move the wording.

`passed` reflects the blocking gates only:

| Gate | Blocking | Catches |
|---|---|---|
| `contract_coverage` | yes | A claim from the original vanished |
| `verbatim_preservation` | yes | A number, quote, or URL was dropped or altered |
| `fact_integrity` | yes | A specific appears that traces to neither the original nor the KB |
| `readability` | yes | Prose collapsed into telegraphic, elementary-school register |
| `meaning_preservation` | no | Overall surface drift |
| `section_meaning_preservation` | no | Which sections moved most |
| `banned_words` | no | House style violated |
| `length` | no | Padded or over-cut |

**The two drift gates will often fail, at every strength, and that is expected.** Regenerating
from meaning necessarily drives surface similarity down — it is the same behaviour the skill
asks you for, measured from the other side. `contract_coverage` is the gate that decides
whether meaning was actually lost. If it passes and the drift gates fail, you rebuilt the
piece rather than damaged it. Read the drift numbers, mention them if they're extreme, and
don't rewrite toward them.

That gate is also coarse — it uses static embeddings and warns as much in its own output. If
it names a claim as dropped, check the rewrite yourself before acting; a claim carried in
different words sometimes scores low.

### 5 · Fix and re-verify, at most three times

If `passed` is false, fix only what the failing gates and `still_flagged` name, then verify
again.

`passed: true` with a non-empty `still_flagged` is a normal outcome: the rewrite is
deliverable, but some `critical` or `high` findings survived. One more targeted pass is
worth it if the remaining findings are cheap to fix — a formulaic closer, a repeated opener.
It is not worth it if fixing them would mean padding or inventing. Use judgement, and count
the pass toward the three.

**Stop after three rounds.** Past that, quality degrades faster than the score improves —
report what still flags and let the user decide.

## Reporting results

Give the before/after risk score and say plainly what still flags. Two honesty rules that
matter more than they might seem:

- **The score is not a detector score.** It's a local approximation of what commercial
  classifiers measure. It cannot tell you what Pangram or GPTZero would say. For anything
  high-stakes, suggest checking against a real detector before publishing.
- **Never describe the output as "undetectable"** or promise it will pass. The strongest
  detectors catch most rewritten AI text. What this tool does is make writing genuinely
  more specific and more the user's own; lower detection is a consequence, not a guarantee.

Risk bands: under 20 clean · 20–40 cosmetic tells · 40–70 would flag on strict detectors ·
above 70 reads as machine-generated.

## Managing the knowledge base

The knowledge base is what separates this from a generic rewrite, so improving it is often
more useful than another rewrite round. See `references/knowledge-base.md` for the details
of projects, directory indexing, calibration thresholds, and troubleshooting a calibration
that won't run.

Quick reference:

- `kb_add_fact(statement=..., source=..., as_of_date="2026-03")` — the highest-leverage
  action available. A rewrite can only be as specific as the facts it has.
- `kb_set_style(kind="banned", key="leverage", value="say use")` — kinds are `banned`,
  `terminology`, `tone`, `pillar`, `channel_rule`.
- `kb_projects(activate="Client A")` — projects are isolated knowledge bases. The active one
  is shared with the web UI.
- `kb_scan()` then `kb_calibrate()` — after the user adds writing to a registered folder.
- `kb_search(query=...)` — preview what a rewrite would retrieve.

To register a *new* folder of writing, direct the user to the web UI (`humanizer ui`) or
`humanizer source --add <path> --type <type>`. Registration is deliberately not an MCP tool,
since it means pointing the tool at a directory and that's the user's call to make.

## If the tools aren't there

If no `humanizer` tools are available, the MCP server isn't connected. Tell the user to run:

```bash
claude mcp add humanizer -s user -- /path/to/humanizer/.venv/bin/humanizer-mcp
```

and restart their session. If they haven't installed it at all, the project is at
https://github.com/crashdi86/humanizer — clone it and `uv pip install -e '.[embed,oracle,docs]'`.

## Deeper reference

- `references/analysis-signals.md` — what the analyzer detects and why each signal matters.
  `analyze` already returns a usable `explanation` per finding, so read this only when that
  isn't enough: the user disputes a finding, asks how the scoring works, wants to know why
  the predictability number barely moved, or asks about tricks the tool deliberately avoids.
- `references/knowledge-base.md` — projects, directories, facts, style, calibration
  thresholds. Read this when setting up a knowledge base or when calibration won't run.
