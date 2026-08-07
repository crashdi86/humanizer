# The knowledge base

Read this when setting up or improving a user's knowledge base, or when calibration won't
run and you need to explain why.

## Contents

- [Why it is the whole game](#why-it-is-the-whole-game)
- [Projects](#projects)
- [Directories](#directories)
- [Facts](#facts)
- [Style rules](#style-rules)
- [Calibration and its thresholds](#calibration-and-its-thresholds)
- [Common problems](#common-problems)

## Why it is the whole game

Rewrites are capped by what's in here. An empty knowledge base produces output that reads
generic and may flag anyway — the tool can restructure sentences, but it has nothing
specific to say and no voice to imitate.

If a user is unhappy with rewrite quality, improving the knowledge base is almost always a
better move than another rewrite round. Adding three real facts changes output more than a
third verification loop will.

## Projects

A project is an isolated knowledge base — its own writing, facts, style rules, and measured
baselines. One client's voice never leaks into another's.

```
kb_projects()                      # list, and see which is active
kb_projects(activate="Client A")   # switch
```

The active project is **shared with the web UI**. Switching it here changes what the UI
shows, and vice versa. Every other tool operates on whichever project is active, so check it
before doing work on behalf of a specific client or brand.

Creating a project is done in the UI or with `humanizer projects --create "Name"`.

## Directories

Users register **folder paths**, not uploads. Files are read where they live — nothing is
copied out, and nothing in their folders is ever modified, moved, or renamed.

Registration is deliberately **not** an MCP tool. Pointing the tool at a directory is the
user's decision to make explicitly, so direct them to the web UI or:

```bash
humanizer source --add ~/writing/blog --type blog
```

Each directory carries one content type, inherited by subfolders, so a 500-file folder is
one decision rather than 500. Users who write several kinds of content should register
several directories.

Once registered, you can re-index from a session:

```
kb_scan()            # incremental — skips unchanged files by timestamp and size
kb_scan(force=true)  # re-read everything
```

Indexing is fast: roughly 489 files in 1.4 seconds, and a re-scan of unchanged files in
hundredths of a second.

**Indexed:** `.md`, `.markdown`, `.mdx`, `.txt`, `.rst`, `.docx`
**Skipped:** `.git`, `node_modules`, `__pycache__`, `.venv`, `dist`, `build`, `.obsidian`
and similar; dotfiles; files under 60 words; files over 2 MB.

One thing worth saying to users: the tool learns whatever it's pointed at, **including bad
habits**. Registering a folder of drafts they're not proud of will teach it those patterns.

## Facts

The highest-leverage input in the entire tool.

```
kb_add_fact(
  statement="Median time to first data import fell from 11 days to 3 after the importer shipped.",
  source="internal retention review",
  as_of_date="2026-03",
)
```

The reasoning: the strongest signal of machine writing is **genericness** — claims that
could appear in any competitor's blog. "Many companies struggle with onboarding" is a
sentence nobody needed to write. Facts are what a rewrite swaps that for.

This also raises unpredictability with real information, which is the one thing that moves
both the detection score and the actual quality. Synonym-swapping moves neither.

What makes a good fact:

- **Self-contained** — it should make sense on its own, out of context.
- **Specific** — a number, a date, a name. "Onboarding improved" is useless.
- **Sourced** — so a rewrite can cite it.
- **Dated** — facts older than 18 months are flagged stale and withheld from briefs rather
  than used silently.

When a user has just told you something concrete in conversation ("we cut onboarding from
11 days to 3"), that's a good moment to offer to save it as a fact. It will improve every
future rewrite.

## Style rules

```
kb_set_style(kind="banned", key="leverage", value="say use instead")
```

| kind | key | value |
|---|---|---|
| `banned` | the word to ban | why (shown in the brief) |
| `terminology` | word to avoid | use this instead |
| `tone` | attribute | description |
| `pillar` | pillar name | the message |
| `channel_rule` | rule name | the rule |

Banned words are merged into the analyzer's vocabulary list, so they're flagged on the way
in *and* forbidden on the way out, and re-checked by the gates afterwards.

## Calibration and its thresholds

```
kb_calibrate()
```

This measures the user's writing and replaces the shipped statistical baselines with ones
derived from how they actually write. It also calibrates the predictability oracle, which
matters more than the rule metrics — absolute perplexity is meaningless across domains, so
"unusually predictable" only becomes a real claim once there's a human reference.

Run it after a meaningful amount of new writing is indexed.

Four thresholds are in play, and they're the usual source of confusion:

| Threshold | Meaning |
|---|---|
| **60 words** | Minimum for a file to be indexed as a retrievable voice sample |
| **120 words** | Minimum for a piece to be used as a statistical baseline sample |
| **5 pieces** | Per content type, to replace shipped baselines with measured ones |
| **~20 pieces** | Per content type, the target for good voice matching |

The 60/120 gap is deliberate: a 90-word note is useful for showing what someone's phrasing
looks like, but has too few sentences to give a meaningful length-variance measurement.

## Common problems

**Calibration returns nothing.** Read the `reason` field — it says which threshold was
missed. The two usual cases: fewer than 5 pieces of any one content type, or pieces that
are indexed but all under 120 words. A vault of short notes will help voice matching but
won't calibrate baselines; they need some full-length pieces.

**Retrieval says "lexical fallback".** The semantic embedding model isn't installed or its
first download stalled. Retrieval still works but on word overlap rather than meaning, and
the meaning-preservation gate loosens its threshold to compensate rather than passing
drifted rewrites silently. Fix: `uv pip install -e '.[embed]'` and restart.

**The oracle is unavailable.** mlx-lm isn't installed, or the machine isn't Apple Silicon.
Rules and statistics still run; only the perplexity layer is skipped. Analysis remains
useful — say so rather than treating it as broken.

**A rewrite still reads generic despite a full knowledge base.** Check what
`kb_search(query=...)` actually returns for the topic. If the retrieved exemplars are
off-topic, the knowledge base may not cover this subject area, and the honest answer is
that the user needs to write about it once themselves before the tool can imitate them on it.
