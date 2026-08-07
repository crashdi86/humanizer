# What the analyzer detects, and why

Read this when you need to explain *why* something flagged, beyond the one-line
`explanation` the tool returns — or when a user pushes back on a finding and you need the
reasoning behind it.

## Contents

- [The three layers](#the-three-layers)
- [Layer 1 — rules and stylometry](#layer-1--rules-and-stylometry)
- [Layer 2 — statistics](#layer-2--statistics)
- [Layer 3 — local predictability oracle](#layer-3--local-predictability-oracle)
- [The risk score](#the-risk-score)
- [Why baselines matter](#why-baselines-matter)
- [What is deliberately not detected](#what-is-deliberately-not-detected)

## The three layers

Cheapest first. Every finding carries character offsets into the original text, so anything
flagged can be pointed at. Findings have `category` (which signal class) and `layer`
(`rules`, `stats`, or `oracle`).

## Layer 1 — rules and stylometry

**Vocabulary.** Words whose frequency measurably jumped in text written after LLMs became
widespread — one study identified 454 such excess words. Examples: *delve, underscore,
showcase, pivotal, tapestry, myriad, leverage, seamless, robust, landscape, testament*.
Each carries a weight; the rate per 1,000 words is compared against a per-content-type
baseline, so a marketing piece isn't punished for vocabulary that's normal in marketing.

A single high-signal word repeated four or more times is flagged separately, because
repetition is a stronger tell than overall rate. Humans vary their word choice; models
settle on a favourite and reuse it.

**Constructions.** Multi-word patterns that are heavily fingerprinted:

| Pattern | Why it flags |
|---|---|
| "not just X, but Y" | The single most fingerprinted LLM construction. Classifiers weight it heavily and human editors spot it instantly. |
| "…, highlighting the importance of…" | Trailing participial clause — appends an interpretive summary to a sentence that already made its point. |
| "In today's fast-paced world" | Highest-frequency LLM article opener in every published corpus study. |
| "plays a crucial role" | Asserts importance without evidence. |
| "stands as a testament to" | Ornamental metaphor slot. |
| "In conclusion" / "To sum up" | Explicit summary markers are rare in professional human prose. |
| "Whether you're A or B" | Audience-hedging to avoid committing to a reader. |
| "a wide range of" | Non-committal quantifier — a specificity failure. |

**Punctuation and format.** Em-dash density, bold-phrase density, bullet ratio, and
uniformly curly quotes with no straight quotes anywhere (a paste artifact from a chat UI).

**Hygiene.** Zero-width characters and Cyrillic homoglyphs. These are the signature of text
that has already been through a commercial humanizer. They buy nothing — detectors
normalize Unicode before scoring — but they mark the text as tampered with. Flagged as
critical, and `analyze` returns a cleaned version.

## Layer 2 — statistics

**Burstiness.** Variance in sentence length. This is the most widely used explainer metric
across the detector industry. Human writing swings between very short and very long
sentences; models regress to a comfortable middle.

The analyzer also finds **runs of consecutive near-identical sentences** — four or more
sentences whose lengths cluster within a three-word band. This matters because a
whole-document variance score can look acceptable while a specific passage is metronomic,
and that passage is what a reader hears as "AI."

**Uniformity.** Paragraph-length variation and section symmetry. Models draft sections of
eerily equal size because they plan by slot rather than by argument. Human section length
follows what each section has to do.

**Repetition.** Share of sentences opening with the same word, share opening with generic
determiners (The/This/It/There), verbatim three-word phrase reuse, and discourse-marker
density (*moreover, furthermore, additionally*).

**Section-ending restatement.** A section's last sentence that opens with an abstract
subject and contains no number, name, or quote. Closing each section by summarizing it is a
hallmark of generated structure, and human reviewers flag it faster than any classifier.

## Layer 3 — local predictability oracle

A small language model runs locally over the text. For each token it computes how surprised
the model was (`nll`) against how uncertain it expected to be (`entropy`).

Human text sits above that expectation — a person writes things the model would not itself
have chosen. Machine text tracks it closely. The ratio approximates Binoculars
(arXiv:2401.12070) with a single model.

Measured separation on reference texts with the default model:

| | mean surprise | perplexity |
|---|---|---|
| AI-drafted marketing prose | 2.56 | 12.9 |
| Human business writing | 4.11 | 61.1 |

The oracle also flags individual sentences it found almost entirely predictable. **These are
the best rewrite targets** — they carry the least information in the piece.

Two important caveats when reporting oracle results:

1. Absolute perplexity is meaningless across domains and models. The verdict is only a real
   claim once the knowledge base has been calibrated against the user's writing. Until then
   the finding says "vs provisional defaults" and won't raise a critical flag.
2. Raising unpredictability works through **content, not noise**. Concrete numbers, proper
   nouns, dates, a specific anecdote, an opinion with a stake in it. Synonym-swapping does
   not move this metric; new information does.

## The risk score

A 0–100 composite of all three layers. Evidence points are squashed through an exponential
curve so the top of the range stays usable rather than pinning every flawed document at 100.

Measured discrimination on three reference documents: **8** for human writing, **58** for
human text with AI-isms grafted in, **92** for fully AI-drafted.

Bands: under 20 clean · 20–40 cosmetic tells · 40–70 would flag on strict detectors · above
70 reads as machine-generated.

### How much the oracle actually contributes

Rule and statistical findings dominate the score. The oracle enters as an **adjustment**, not
as an equal third: predictability below the human reference pushes the score up steeply, and
predictability comfortably above it pulls the score down slightly.

The practical consequence surprises people: **once the predictability ratio is above ~1.0,
the oracle stops adding anything to the risk score** — past ~1.05 it only subtracts a little.
A document can go from 97 to 0 on rule and statistical fixes while the oracle number barely
moves, and that is correct behaviour rather than a residual warning. The oracle was never
flagging it.

So when reporting, treat a flat oracle number across a rewrite as "predictability was never
the problem here" — the problem was vocabulary, construction, and structure. Say that rather
than implying something is unresolved.

The oracle is the signal that matters most when a document is *stylistically* clean but still
feels hollow: no banned words, varied sentences, and yet every sentence is one a model would
have produced. That's when the sentence-level predictability flags are the useful output.

## Why baselines matter

Every statistical finding is compared against a baseline for that content type. Until the
user calibrates, those baselines are shipped estimates and every report says so.

Once calibrated from their own writing, "too uniform" means uniform *compared to them*. This
removes most false alarms on things they do deliberately. If a user disputes a finding and
their knowledge base isn't calibrated, that's usually the explanation — and the fix is to
index more of their writing and run `kb_calibrate`.

## What is deliberately not detected

Three things are out of scope by design, and it's worth being able to explain why if a user
asks for them:

- **Unicode and homoglyph substitution.** All major detectors normalize Unicode. GPTZero lost
  only 0.3% accuracy to homoglyph attacks in the RAID benchmark, and the trick is trivially
  exposed by copy-paste. The analyzer flags these as tampering rather than using them.
- **Typo and error injection.** Produces visibly degraded prose and is itself fingerprinted.
- **Academic-integrity evasion.** Different risk profile, hardest detectors, and not what this
  tool is for. If a user asks for help passing academic plagiarism or AI-detection checks on
  work they're submitting as their own, decline that specific use and offer the legitimate
  ones instead.
