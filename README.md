# Humanizer

**Local-only analysis and detector-guided rewriting of AI-drafted content, with a web UI and an MCP server for Claude Code.**

Humanizer scores a piece of writing the way AI detectors do, shows you sentence by sentence what would flag and why, then rewrites it — grounded in your own writing and your own facts — and checks the result against quality gates before calling it done.

Everything runs on your machine. No text is uploaded anywhere, there is no hosted database, and **no API key is required**: rewrites run through the Claude Code CLI you already have, billed to your subscription rather than a paid API.

---

## Contents

- [Why it works this way](#why-it-works-this-way)
- [Requirements](#requirements)
- [Install](#install)
- [Quickstart](#quickstart)
- [Connect it to Claude Code](#connect-it-to-claude-code)
- [Core concepts](#core-concepts)
- [The UI](#the-ui)
- [MCP tools](#mcp-tools)
- [CLI](#cli)
- [How the analysis works](#how-the-analysis-works)
- [The rewrite pipeline](#the-rewrite-pipeline)
- [Quality gates](#quality-gates)
- [Calibration and thresholds](#calibration-and-thresholds)
- [Configuration](#configuration)
- [Data and privacy](#data-and-privacy)
- [Repository layout](#repository-layout)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Honest limitations](#honest-limitations)
- [References](#references)

---

## Why it works this way

Two design decisions drive everything else.

### It regenerates, it does not paraphrase

The research is counterintuitive: **paraphrasing makes detection worse.** Unguided paraphrase was measured *increasing* detectability by 8.6–15% (arXiv:2506.07001), because it preserves the underlying rhythm and structure while adding a second learnable fingerprint. Major detectors now specifically identify the output of thirteen-plus commercial "humanizer" tools — Pangram reports catching 98.8% of it.

So Humanizer reconstructs each section from its *meaning* plus real material from your knowledge base. That is the same operation as making the writing genuinely better and more specifically yours. Where it also lowers detection, that is a consequence rather than a trick.

Explicitly out of scope: Unicode and homoglyph tricks (detectors normalize; GPTZero lost 0.3% accuracy to homoglyph attacks in RAID), typo injection, and academic-integrity evasion.

### The server never calls a language model

An MCP server cannot borrow Claude Code's model. The protocol has a feature for it — `sampling/createMessage`, where the client serves model calls back to the server — and Claude Code does not implement it. A design where the server does its own generation therefore forces an API key and per-token billing.

So the responsibility is inverted:

| Layer | Who does it | Cost |
|---|---|---|
| Rule-based stylometry, statistics, baselines | This package, deterministically | free |
| Perplexity / predictability oracle | This package, local MLX model | free |
| Knowledge base retrieval | This package, local embeddings | free |
| Judging blandness and writing the rewrite | **Claude Code** — in your session, or `claude -p` from the UI | your subscription |
| Quality gates on the result | This package, deterministically | free |

`humanize()` does not rewrite anything. It analyzes the text, extracts a meaning contract per section, retrieves voice exemplars and facts, turns the document's own findings into negative constraints, and returns all of it as a **brief**. Claude executes the brief; `verify_rewrite()` checks what came back.

---

## Requirements

- **macOS on Apple Silicon** for the predictability oracle (MLX). Everything else runs anywhere Python does; without MLX the rule and statistical layers still work and only the perplexity layer is skipped.
- **Python 3.11+**
- **[uv](https://docs.astral.sh/uv/)** (or pip)
- **[Claude Code](https://claude.com/claude-code)** — optional, but required for the MCP integration and for running rewrites inside the UI
- ~16 GB RAM is comfortable; the default oracle model is a 0.6B 4-bit model (~400 MB)

---

## Install

```bash
git clone https://github.com/crashdi86/humanizer.git && cd humanizer
```

```bash
uv venv && uv pip install -e '.[embed,oracle,docs]'
```

The extras are all optional, and each degrades gracefully:

| Extra | Gives you | Without it |
|---|---|---|
| `embed` | model2vec static embeddings (~30 MB, CPU-only) for retrieval and the meaning gates | Falls back to hashed bag-of-words — lexical overlap only, meaningfully worse. **Recommended.** |
| `oracle` | mlx-lm for the local predictability model (Apple Silicon) | The perplexity layer is skipped; rules and statistics still run |
| `docs` | `.docx` reading | `.docx` files are skipped |

First run downloads the embedding and oracle models from Hugging Face. The embedding load is wrapped in a 60-second deadline so a slow download degrades to the fallback rather than hanging; re-run once the download completes.

### Windows and Linux

Everything runs except the predictability oracle, which is built on Apple's MLX framework and is Apple-Silicon-only. Install without that extra:

```powershell
uv venv
uv pip install -e ".[embed,docs]"
```

```powershell
claude mcp add humanizer -s user -- "C:\path\to\humanizer\.venv\Scripts\humanizer-mcp.exe"
```

Note the entry point is `.venv\Scripts\humanizer-mcp.exe` on Windows, not `.venv/bin/humanizer-mcp`.

**What still works:** every rule and statistical finding, per-content-type baselines calibrated from your own writing, directory indexing, semantic retrieval, the full rewrite pipeline, all eight quality gates, HTML reports, the web UI, and every MCP tool.

**What you lose:** the perplexity layer — two finding types (the document-level predictability verdict and the sentence-level "the model could have written this verbatim" flags), and the oracle's contribution to the risk score. `kb_calibrate` still measures your statistical baselines and reports that the oracle was skipped rather than failing.

The degradation is deliberate and tested: with MLX absent, `analyze` returns normally with `oracle.available: false` and a reason string.

**If you want the perplexity layer on Windows**, the oracle is isolated behind one module (`humanizer/analysis/oracle.py`) with a small interface — `score()` returning per-token surprise and entropy. A `transformers` + PyTorch backend would run the same maths on CPU or CUDA. That's a real piece of work, not a config flag, but nothing else in the codebase would need to change.

Two platform gotchas worth knowing:

- **Symlinked source folders** need Developer Mode or an elevated shell on Windows. Registering real directories is unaffected.
- **Long paths**: deeply nested vaults can exceed the 260-character limit unless long-path support is enabled.

These paths are implemented portably but have not been exercised on Windows hardware — the code is cross-platform by construction rather than by testing.

---

## Quickstart

```bash
.venv/bin/humanizer ui
```

Opens `http://127.0.0.1:8765`. The **Start here** tab has a live setup checklist that ticks itself off as you go, and the tab shows a badge with how many steps remain.

The short version:

1. **Register a folder of your own writing** on the Knowledge base tab. Preview first — it reports how many files it would pick up before indexing anything.
2. **Calibrate baselines** once you have five or more full-length pieces of one content type.
3. **Add a few facts** — real, sourced, dated specifics about your work.
4. **Analyze** a draft, or go straight to **Rewrite** for the full loop.

You can analyze from an empty knowledge base and still get accurate findings. The knowledge base is what lets a *rewrite* be grounded in your material.

---

## Connect it to Claude Code

```bash
claude mcp add humanizer -s user -- "$(pwd)/.venv/bin/humanizer-mcp"
```

Then, in any Claude Code session:

> Humanize this draft — it's a blog post.

Claude calls `analyze`, then `humanize`, writes the rewrite from the returned brief, calls `verify_rewrite`, and iterates until the gates pass or three attempts are up.

The **active project is shared** between the UI and the MCP server, so whichever knowledge base you have selected in the UI is the one your Claude session uses — no need to name it. `kb_projects` switches it from a session too.

Works with both `mcp` 1.x (`FastMCP`) and 2.x (`MCPServer`); the import adapts.

### The agent skill

The repo ships a [Claude Code skill](https://docs.claude.com/en/docs/claude-code/skills) at
`.claude/skills/humanizer/`. Clone the repo and any Claude Code session started inside it
picks the skill up automatically. To make it available everywhere:

```bash
cp -r .claude/skills/humanizer ~/.claude/skills/
```

The skill teaches an agent the workflow, the constraints that make a rewrite worth doing,
how to read the quality gates, and — most importantly — that `humanize` returns a *brief*
the agent must execute rather than a finished rewrite. It also carries two reference
documents it loads on demand: one on what each detection signal means, one on managing the
knowledge base.

This is the piece to share if you want a colleague's agent to use your Humanizer install
correctly without reading this README.

---

## Core concepts

### Projects

A project is an isolated knowledge base: its own writing, facts, style rules, and measured baselines. One client's voice never leaks into another's. Create one per brand, client, or body of work.

### Directories, not uploads

You register **folder paths**. Files are read where they live — nothing is copied out, and nothing in your folders is ever modified, moved, or renamed. The only state Humanizer keeps is in `~/.humanizer`.

Each registered directory carries **one content type**, inherited by subfolders, so a 500-file folder is one decision rather than 500. Register several directories if you write several kinds of content.

Re-scans reconcile the index against disk: unchanged files are skipped by modified-time and size, changed files are re-chunked, deleted files lose their chunks. Measured on a 2024 Apple Silicon Mac:

| | first index | re-scan |
|---|---|---|
| 120 files | 1.0 s | 0.01 s |
| 489 files | 1.4 s | 0.02 s |

**Indexed:** `.md`, `.markdown`, `.mdx`, `.txt`, `.rst`, `.docx`
**Skipped:** `.git`, `node_modules`, `__pycache__`, `.venv`, `dist`, `build`, `.obsidian` and similar noise folders; dotfiles; files under 60 words; files over 2 MB.

### Facts

Atomic, sourced, dated specifics. This is the highest-leverage input in the whole tool.

The strongest signal of machine writing is **genericness** — claims that could appear in any competitor's blog. "Many companies struggle with onboarding" is a sentence nobody needed to write. Facts are what a rewrite swaps that for: "when we migrated Acme, onboarding dropped from 11 days to 3."

Rewrites may only use facts from the knowledge base. If Claude needs a number it does not have, it is instructed to leave a `[NEEDS FACT]` marker rather than invent one. Facts older than 18 months are flagged stale and withheld from briefs rather than used silently.

### Style rules

Five kinds, all of which become hard constraints in every brief and are re-checked by the gates:

| Kind | Meaning |
|---|---|
| `banned` | A word you never want to see. Merged into the analyzer's lexicon, so it is flagged on the way in and forbidden on the way out. |
| `terminology` | Say this, not that. |
| `tone` | How you want to sound, in your own words. |
| `pillar` | A message you want to keep returning to. |
| `channel_rule` | A format constraint, e.g. "LinkedIn: no headers, hook in the first line." |

---

## The UI

Bound to `127.0.0.1` only, no authentication, single user. Five tabs.

**Start here** — what the tool does, the live setup checklist, how to read the risk score, and a glossary.

**Knowledge base** — register directories and watch scan status; manage facts and style rules; calibrate baselines. Every section carries a short explanation with a collapsible *Why this matters* beneath it.

**Analyze** — paste text or give a file path. Returns the risk score, ranked findings with evidence and fixes, and a link to a standalone HTML report with a sentence-level heatmap.

**Rewrite** — builds the grounded brief, runs it through Claude, lets you edit the result, then verifies it. Each quality gate explains what it catches.

**History** — every report generated so far.

Long operations (scanning, calibration, rewriting) run as background jobs the page polls, with live progress, so nothing hangs on an HTTP timeout.

---

## MCP tools

| Tool | What it does |
|---|---|
| `analyze` | Ranked findings with evidence, why each flags, and the fix. Writes an HTML report. |
| `humanize` | Returns the grounded rewrite brief for Claude to execute. **Does not rewrite.** |
| `verify_rewrite` | Re-scores, diffs, and gates a rewrite on meaning, facts, readability, and verbatim preservation. |
| `kb_projects` | List projects, or switch which one is active. |
| `kb_scan` | Re-index the active project's directories. |
| `kb_calibrate` | Recompute baselines from your own writing. |
| `kb_status` | What is in the knowledge base and whether it is ready to support rewriting. |
| `kb_search` | Preview what the rewriter would retrieve for a query. |
| `kb_add_exemplar` | Add a single piece of writing without registering a directory. |
| `kb_add_fact` | Add a sourced, dated fact. |
| `kb_set_style` | Add a style rule. |

---

## CLI

For batch work outside a conversation.

```bash
.venv/bin/humanizer analyze draft.md --type blog
```

```bash
.venv/bin/humanizer projects --create "Client A"
```

```bash
.venv/bin/humanizer source --add ~/writing/blog --type blog && .venv/bin/humanizer calibrate
```

| Command | Purpose |
|---|---|
| `humanizer ui` | Launch the web UI (`--port`, `--no-open`) |
| `humanizer analyze PATH` | Analyze a file (`--type`, `--json`, `--no-oracle`, `--limit`) |
| `humanizer projects` | List, `--create NAME`, `--use NAME_OR_ID` |
| `humanizer source` | `--add PATH --type TYPE`, `--force` to re-index everything |
| `humanizer add PATHS...` | Add individual files as exemplars |
| `humanizer fact STATEMENT SOURCE` | Add a fact (`--date`, `--tags`) |
| `humanizer calibrate` | Recompute baselines |
| `humanizer status` | Knowledge base status as JSON |
| `humanizer serve` | Run the MCP server on stdio |

---

## How the analysis works

Three layers, cheapest first. Every finding carries character offsets into the original text, a plain-English reason detectors react to it, and a fix that can be pasted into a rewrite instruction verbatim.

### 1 · Rules and stylometry

Vocabulary whose frequency measurably jumped once LLMs became widespread — *delve*, *underscore*, *pivotal*, *leverage*, *tapestry* — weighted by strength and scored per 1,000 words against a per-content-type baseline. Plus fingerprinted constructions:

- the "not just X but Y" antithesis frame
- trailing participial clauses — "…, highlighting the importance of…"
- "In today's fast-paced world" openers and "In conclusion" closers
- metaphorical copulas — "stands as a testament to"
- em-dash density, bold-phrase density, bullet ratio, uniformly curly quotes
- invisible characters and homoglyphs, which mark text that has already been through a commercial humanizer

### 2 · Statistics

Burstiness (sentence-length variance), plus **runs of consecutive near-identical sentences** that a whole-document average would hide. Paragraph and section uniformity. Sentence-opener diversity. Verbatim n-gram reuse. Sections that end by restating themselves.

### 3 · Local predictability oracle

A small MLX model scores every token for how surprised it was (`nll`) against how uncertain it expected to be (`entropy`). Human text sits above that expectation; machine text tracks it. The ratio is a single-model approximation of Binoculars (arXiv:2401.12070) — set `HUMANIZER_ORACLE_OBSERVER` to a second model of the same family for the real two-model score.

Measured separation on reference texts with the default 0.6B model:

| | mean surprise (log perplexity) | perplexity |
|---|---|---|
| AI-drafted marketing prose | 2.56 | 12.9 |
| Human business writing | 4.11 | 61.1 |

### The risk score

A 0–100 composite. Roughly: under 20 clean, 20–40 cosmetic tells, 40–70 would flag on strict detectors, above 70 reads as machine-generated. Evidence points are squashed through `1-exp(-raw/115)` so the top of the range stays usable instead of pinning every flawed document at 100.

Measured discrimination on three reference documents: **8** (human), **58** (human text with AI-isms grafted in), **92** (fully AI-drafted).

---

## The rewrite pipeline

1. **Extract and plan** — parse into sections; per section pull claims, entities, numbers, quotes, URLs, and SEO keywords into a *meaning contract*: the checklist the rewrite must satisfy.
2. **Retrieve** — top-k voice exemplars of the same content type, relevant facts, and style rules.
3. **Constrain** — the document's own findings become negative constraints, alongside a target sentence-length range and a word-count band.
4. **Write** — Claude executes the brief, in your session or via `claude -p`.
5. **Gate** — see below.

**Strength** controls how far structure may move, and also scales how strictly drift is judged afterwards:

| Strength | What may change |
|---|---|
| `light` | Sentence-level fixes only; paragraphs, headings, and order stay put |
| `standard` | Re-flow paragraphs within sections, rewrite openers and closers, inject facts |
| `deep` | Re-outline each section; only the meaning contract survives |

---

## Quality gates

`verify_rewrite` blocks on the critical and high gates and reports the rest as advisory.

| Gate | Severity | Catches |
|---|---|---|
| `contract_coverage` | critical | Claims from the original with no counterpart in the rewrite |
| `verbatim_preservation` | critical | Dropped or altered numbers, quotes, URLs, emails |
| `fact_integrity` | critical | New specifics traceable to neither the original nor the knowledge base |
| `readability` | high | Prose chopped into telegraphic, elementary-school register |
| `meaning_preservation` | advisory | Overall surface drift, scaled by strength |
| `section_meaning_preservation` | advisory | Which sections drifted most |
| `banned_words` | advisory | House-style violations |
| `length` | advisory | Padding or over-cutting |

Thresholds come from measured distributions, not intuition, and the test suite pins them. Three worth knowing:

- **Meaning similarity is strength-scaled.** A deep rework is supposed to move the wording; holding it to a light touch's floor makes the gate fire every time and trains you to ignore it. Blocking is decided by claim coverage, not surface similarity.
- **A lower reading grade is a success, not a failure.** Measured on reference texts, human business writing lands at grade 6.4–7.2 and AI-drafted corporate prose at 12.6–13.2, inflated by nominalizations. Real degeneracy looks different — grade near 4 with telegraphic sentences — and that is what the gate targets.
- **Claim coverage uses a measured floor.** With the default embedding model, unrelated sentences score 0.09–0.21 and genuinely-covered-but-reworded claims score 0.35–0.75. The floor sits at 0.30, in the gap. A threshold set by eye lands inside the "covered" band and flags everything.

---

## Calibration and thresholds

Baselines answer "what does normal look like *for you*". Until you calibrate, findings are compared against shipped estimates and every report says so. Once calibrated, "too uniform" or "em-dash heavy" means heavy compared to how you actually write — which removes most false alarms on things you do deliberately.

Two different word thresholds are in play, for two different jobs:

| Threshold | Purpose |
|---|---|
| **60 words** | Minimum to index a file as a retrievable voice sample |
| **120 words** | Minimum to use a piece as a statistical baseline sample — a 90-word note has too few sentences for a meaningful length variance |
| **5 pieces** | Per content type, to replace shipped baselines with measured ones |
| **~20 pieces** | Per content type, the target for good voice matching |

If calibration cannot run, it tells you which threshold was missed rather than returning an empty result. A vault of short notes will index and help voice matching but will not calibrate baselines; you need some full-length pieces for that.

Calibrating also measures the predictability oracle against your writing, which matters more than the rule metrics: absolute perplexity is meaningless across domains and models, so "unusually predictable" only becomes a real claim once there is a human reference. Until then the oracle uses provisional bands, says so in every finding, and refuses to raise a critical flag on uncalibrated evidence. Calibration samples up to 25 documents rather than all of them, since running a local model over 500 files would take minutes for no extra accuracy.

---

## Configuration

All optional; sensible defaults throughout.

| Variable | Default | Purpose |
|---|---|---|
| `HUMANIZER_HOME` | `~/.humanizer` | Where the database and reports live |
| `HUMANIZER_EMBED_MODEL` | `minishlab/potion-base-8M` | Embedding model |
| `HUMANIZER_EMBED_TIMEOUT` | `60` | Seconds before a stalled model download falls back to lexical |
| `HUMANIZER_ORACLE_MODEL` | `mlx-community/Qwen3-0.6B-4bit` | Predictability model |
| `HUMANIZER_ORACLE_OBSERVER` | *(unset)* | Second model for a true two-model Binoculars score |
| `PANGRAM_API_KEY` | *(unset)* | Enables the Pangram adapter for final verification only |
| `WINSTON_API_KEY` | *(unset)* | Enables the Winston adapter |

External detectors are **off by default and never used inside the rewrite loop** — only once at the end, cached by text hash. Review each provider's terms before enabling them.

---

## Data and privacy

- **Nothing leaves your machine.** No telemetry, no uploads, no external calls unless you explicitly set a detector API key.
- **Your folders are read-only to this tool.** It never writes, moves, renames, or deletes anything inside a registered directory.
- All state lives in `HUMANIZER_HOME` (default `~/.humanizer`): one SQLite database and a `reports/` folder.
- **Reports contain the full text of what you analyzed.** They are plain HTML files on disk. The `.gitignore` covers `*.db` and `reports/`, but if you point `HUMANIZER_HOME` somewhere unusual, check it is not inside a repo you push.
- The web UI has no authentication because it binds to localhost for a single user. **Do not bind it to `0.0.0.0`.**

---

## Repository layout

```
humanizer/
  analysis/    lexicon, rules, statistics, baselines, local oracle, engine
  kb/          projects, directory indexing, embeddings, facts, style, retrieval
  rewrite/     meaning contracts, grounded briefs, quality gates
  report/      standalone HTML reports (heatmap + diff)
  web/         Starlette API, job runner, single-file UI
  agent.py     headless rewriting through the Claude Code CLI
  server.py    MCP tools
  cli.py       batch entry point
tests/
```

The data model mirrors a Postgres schema — table and column names are kept portable — so the storage layer could move to a server database without rewriting queries. Embeddings are stored as float32 blobs and searched by brute-force cosine in numpy, which is faster than an index below roughly 50k chunks and avoids depending on SQLite extension loading.

---

## Testing

```bash
uv pip install -e '.[dev]' && .venv/bin/python -m pytest tests/ -q
```

28 tests. The calibration tests matter most: the thresholds here were set from measured distributions, and a well-meaning tweak to a weight or a severity can quietly destroy the separation between machine and human text. Several tests exist specifically to pin numbers that were wrong on the first attempt.

---

## Troubleshooting

**"Nothing calibrated."** Read the reason it gives. Usually either fewer than 5 pieces of one content type, or pieces that are indexed but under 120 words.

**Retrieval says "lexical fallback".** model2vec is not installed or its first download stalled. `uv pip install -e '.[embed]'` and restart; the download continues in the background, so a retry usually succeeds.

**The oracle is unavailable.** mlx-lm is missing or you are not on Apple Silicon. Rules and statistics still run; only the perplexity layer is skipped.

**Rewriting in the UI is disabled.** The `claude` CLI is not on `PATH`. Use **Copy brief** and paste it into any Claude conversation instead.

**A rewrite takes several minutes.** Expected for a full document — the brief is large. Shorter documents are proportionally faster.

**UI changes don't appear.** The page is served with `no-store`, so a plain reload is enough. If you edited Python, restart the server.

---

## Honest limitations

**The local score is not a detector score.** It approximates the statistical property commercial classifiers are built on and works well as a fast, free, deterministic gradient to optimize against — but it will not tell you what Pangram or GPTZero would say. For a high-stakes piece, check it against a real detector before publishing.

**Nothing here promises a pass.** Pangram reports catching 98.8% of output from thirteen commercial humanizers, and GPTZero and Turnitin both ship dedicated humanizer detection. This is an arms race and detectors retrain. The approach that survives is the one that converges toward genuinely human-quality writing — real facts, real voice, regeneration rather than paraphrase. Never describe output from this tool as "undetectable."

**Rewrites are capped by the knowledge base.** An empty knowledge base produces generic output that may flag anyway. Garbage in, generic out.

**The tool learns whatever you point it at,** including bad habits. Register writing you would be happy to have imitated.

---

## References

- Adversarial Paraphrasing, NeurIPS 2025 — [arXiv:2506.07001](https://arxiv.org/abs/2506.07001)
- DAMAGE: paraphraser fingerprinting — [arXiv:2501.03437](https://arxiv.org/abs/2501.03437)
- Binoculars: zero-shot LLM detection — [arXiv:2401.12070](https://arxiv.org/abs/2401.12070)
- Kobak et al., excess vocabulary in scientific writing — [arXiv:2406.07016](https://arxiv.org/abs/2406.07016)
- RAID benchmark, ACL 2024 — [arXiv:2405.07940](https://arxiv.org/abs/2405.07940)
- Wikipedia, "Signs of AI writing"

---

## License

No license has been chosen yet, which under default copyright means all rights reserved. Add a `LICENSE` file if you want others to be able to use, modify, or distribute this.
