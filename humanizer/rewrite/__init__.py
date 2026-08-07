"""Rewrite pipeline: meaning contracts, KB-grounded briefs, and quality gates.

Nothing here generates language. The brief is handed to the calling agent
(Claude Code), which writes the rewrite using the user's subscription; the gates
then verify what came back. See README.md §Why no LLM calls live here.
"""
