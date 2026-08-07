"""Humanizer — local-only analysis and detector-guided rewriting of AI-drafted content.

Design rule: nothing in this package calls a hosted LLM. Deterministic analysis
happens here; all language generation is handed back to the calling agent
(Claude Code) as a structured brief. See README.md §Architecture.
"""

__version__ = "0.1.0"
ENGINE_VERSION = "0.1.0"
