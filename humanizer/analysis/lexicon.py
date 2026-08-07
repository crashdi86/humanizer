"""AI-typical vocabulary and phrase constructions.

Seeded from Kobak et al. (excess vocabulary in 2024 LLM-influenced abstracts,
arXiv:2406.07016), Wikipedia's "Signs of AI writing" field guide, and Copyleaks'
published "AI Phrases" categories. Weights are relative nudge factors, not
probabilities: 3 = near-tell, 2 = strong, 1 = mild and often legitimate.

Rates are always compared against a per-content-type baseline (see stats.py),
because marketing copy legitimately uses words that would be damning in a memo.
"""

from __future__ import annotations

import re

# --- single words / short collocations -------------------------------------
# weight: how AI-typical the token is in isolation
AI_WORDS: dict[str, int] = {
    # Kobak et al. top excess verbs/adjectives
    "delve": 3, "delves": 3, "delving": 3,
    "underscore": 3, "underscores": 3, "underscoring": 3,
    "showcase": 2, "showcases": 2, "showcasing": 2,
    "pivotal": 3, "intricate": 3, "intricacies": 3,
    "realm": 2, "realms": 2,
    "testament": 3, "tapestry": 3, "myriad": 3,
    "bolster": 2, "garner": 2, "garnered": 2,
    "elucidate": 3, "encompass": 2, "encompasses": 2, "encompassing": 2,
    "holistic": 2, "nuanced": 2, "paradigm": 2,
    "unveil": 2, "unveiling": 2, "unravel": 2, "unraveling": 2,
    "harness": 2, "harnessing": 2, "embark": 3, "embarking": 3,
    "multifaceted": 3, "meticulous": 2, "meticulously": 2,
    "profound": 2, "transformative": 2, "unprecedented": 2,
    "commendable": 3, "noteworthy": 2, "invaluable": 2,
    "burgeoning": 3, "quintessential": 3, "indelible": 3,
    # business/marketing AI-isms
    "leverage": 2, "leveraging": 2, "leverages": 2,
    "robust": 2, "seamless": 2, "seamlessly": 2,
    "landscape": 2, "streamline": 2, "streamlining": 2,
    "empower": 2, "empowering": 2, "empowers": 2,
    "unlock": 2, "unlocking": 2, "elevate": 2, "elevating": 2,
    "redefine": 2, "redefining": 2, "revolutionize": 2, "revolutionizing": 2,
    "cutting-edge": 3, "game-changer": 3, "game-changing": 3,
    "synergy": 2, "synergies": 2, "actionable": 1,
    "cornerstone": 2, "catalyst": 2, "beacon": 3,
    "vibrant": 2, "dynamic": 1, "innovative": 1,
    "comprehensive": 1, "crucial": 1, "vital": 1, "essential": 1,
    "significant": 1, "substantial": 1, "notably": 1,
    "foster": 2, "fostering": 2, "navigate": 1, "navigating": 2,
    "ensure": 1, "ensuring": 1, "facilitate": 2, "facilitating": 2,
    "optimize": 1, "optimizing": 1, "utilize": 2, "utilizing": 2,
    "underpin": 2, "underpinned": 2, "spearhead": 2, "spearheaded": 2,
    "paramount": 2, "myriad-of": 3, "plethora": 3,
    # discourse markers over-used by LLMs
    "moreover": 2, "furthermore": 2, "additionally": 1,
    "consequently": 1, "nevertheless": 1, "nonetheless": 1,
    "ultimately": 1, "importantly": 1, "arguably": 1,
}

# --- multi-word constructions ----------------------------------------------
# (regex, label, weight, why it flags, how to fix)
Construction = tuple[re.Pattern[str], str, int, str, str]


def _c(pattern: str, label: str, weight: int, why: str, fix: str) -> Construction:
    return (re.compile(pattern, re.IGNORECASE), label, weight, why, fix)


CONSTRUCTIONS: list[Construction] = [
    _c(
        r"\bnot (?:just|only|merely|simply)\b[^.?!]{3,80}?\bbut\b",
        "antithesis: 'not just X but Y'",
        3,
        "The negation-then-elevation frame is the single most fingerprinted LLM "
        "construction; classifiers weight it heavily and human editors spot it instantly.",
        "State the positive claim directly. Delete the strawman half.",
    ),
    _c(
        r"\bit'?s not (?:about|that)\b[^.?!]{3,80}?\bit'?s\b",
        "antithesis: \"it's not about X, it's about Y\"",
        3,
        "Same negation-elevation pattern in its rhetorical-question form.",
        "Make the assertion once, without the setup.",
    ),
    _c(
        r"\bmore than just\b",
        "'more than just'",
        2,
        "Compressed form of the same antithesis frame.",
        "Say what it is, not what it exceeds.",
    ),
    _c(
        r",\s+(?:highlighting|underscoring|emphasizing|showcasing|reflecting|"
        r"demonstrating|illustrating|ensuring|allowing|enabling|making|"
        r"solidifying|paving|shedding)\s+\w+",
        "trailing participial clause",
        3,
        "The '…, highlighting the importance of…' tail is a canonical LLM cadence: "
        "it appends an interpretive summary to a sentence that already made its point.",
        "Cut the clause, or promote it to its own sentence with a real subject.",
    ),
    _c(
        r"\bin today'?s\s+(?:fast[- ]paced|ever[- ]changing|ever[- ]evolving|"
        r"digital|modern|competitive|dynamic)\b",
        "formulaic opener: \"in today's … world\"",
        3,
        "Highest-frequency LLM article opener in every published corpus study.",
        "Open with a specific fact, number, or moment instead of a scene-setting abstraction.",
    ),
    _c(
        r"\b(?:in|the)\s+ever[- ]evolving\s+(?:landscape|world|realm|field)\b",
        "'ever-evolving landscape'",
        3,
        "Stock LLM scene-setter; near-zero frequency in human business writing.",
        "Name the actual change and when it happened.",
    ),
    _c(
        r"\bwhether you'?re\b[^.?!]{3,80}?\bor\b",
        "'whether you're A or B' opener",
        2,
        "Audience-hedging construction LLMs use to avoid committing to a reader.",
        "Pick the one reader you're writing for and address them.",
    ),
    _c(
        r"\bin conclusion\b|\bto sum up\b|\bin summary\b|\bto wrap up\b",
        "formulaic closer",
        2,
        "Explicit summary markers are rare in professional human prose and common in LLM output.",
        "End on the strongest concrete point; delete the label.",
    ),
    _c(
        r"\bit'?s (?:worth|important) (?:noting|to note|to remember|to mention)\b",
        "hedging meta-comment",
        2,
        "Filler that signals machine-generated caution rather than a real caveat.",
        "Either the point matters — state it — or cut it.",
    ),
    _c(
        r"\bwhen it comes to\b",
        "'when it comes to'",
        2,
        "Contentless topic-shift phrase heavily over-represented in LLM text.",
        "Name the topic as the subject of the sentence.",
    ),
    _c(
        r"\bplays? a (?:crucial|vital|key|pivotal|significant|major) role\b",
        "'plays a crucial role'",
        3,
        "Stock LLM predicate that asserts importance without evidence.",
        "Say what it actually does, with a mechanism or a number.",
    ),
    _c(
        r"\b(?:is|stands|serves) as a (?:testament|beacon|cornerstone|reminder|"
        r"catalyst|bridge|gateway)\b",
        "metaphorical copula",
        3,
        "Ornamental metaphor slot; classifiers treat these as strong AI signal.",
        "Replace with the literal claim.",
    ),
    _c(
        r"\b(?:let'?s|we'?ll) (?:dive|delve|explore|unpack|take a (?:deep )?dive)\b",
        "'let's dive in'",
        2,
        "Conversational LLM transition into a section.",
        "Start the section with its first real point.",
    ),
    _c(
        r"\bat the end of the day\b|\bthe bottom line is\b",
        "stock summarizer",
        1,
        "Cliché wrap-up; weak on its own but compounds with other closers.",
        "Give the conclusion without the runway.",
    ),
    _c(
        r"\bby (?:leveraging|harnessing|embracing|understanding|implementing)\b[^.?!]{3,60}?"
        r",\s*(?:you|we|businesses|organizations|companies)\b",
        "'by X-ing …, you can' recipe frame",
        2,
        "Instructional frame that LLMs default to when told to be helpful.",
        "Give the instruction as an imperative with a concrete object.",
    ),
    _c(
        r"\bpaving the way for\b|\bshedding light on\b|\bopens the door to\b",
        "transition cliché",
        2,
        "Stock LLM connective imagery.",
        "State the causal link plainly.",
    ),
    _c(
        r"\bnavigating the (?:complexities|challenges|landscape|world|nuances)\b",
        "'navigating the complexities'",
        3,
        "Compound of two flagged tokens; very high AI prior.",
        "Say what is hard and why, specifically.",
    ),
    _c(
        r"\bfrom\b[^.?!]{3,40}\bto\b[^.?!]{3,40}\b,\s*(?:the|these|this|it)\b",
        "'from X to Y, …' sweep opener",
        1,
        "Range-sweep opener LLMs use to imply coverage without specifics.",
        "Replace the sweep with the one example that matters.",
    ),
    _c(
        r"\b(?:a )?(?:wide|broad|vast) (?:range|array|variety) of\b",
        "vague quantifier",
        2,
        "Non-committal quantity phrase; a specificity failure detectors and readers both catch.",
        "Give the actual number or the actual list.",
    ),
    _c(
        r"\bthis (?:approach|strategy|method|process|solution) (?:not only|allows|ensures|helps)\b",
        "abstract-subject summary sentence",
        2,
        "Section-summary sentence with an abstract subject — a structural LLM tell.",
        "Attach the claim to a person, product, or event that did something.",
    ),
]

# Terms whose *presence* means the text has been through another humanizer or a
# chat UI — worth surfacing separately from AI-ness (spec §6.1 Unicode hygiene).
SUSPICIOUS_CHARS = {
    "​": "zero-width space",
    "‌": "zero-width non-joiner",
    "‍": "zero-width joiner",
    "⁠": "word joiner",
    "﻿": "byte-order mark",
    " ": "non-breaking space",
    " ": "line separator",
    "е": "Cyrillic 'е' homoglyph",
    "а": "Cyrillic 'а' homoglyph",
    "о": "Cyrillic 'о' homoglyph",
    "р": "Cyrillic 'р' homoglyph",
    "с": "Cyrillic 'с' homoglyph",
}


def word_weight(token: str) -> int:
    return AI_WORDS.get(token.lower(), 0)
