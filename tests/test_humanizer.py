"""Tests for the invariants that are easy to break by accident.

The calibration tests matter most: the thresholds in this package were set from
measured distributions, not intuition, and a well-meaning tweak to a weight or a
severity can quietly destroy the separation between machine and human text.
"""

from __future__ import annotations

import os
import tempfile

import pytest

os.environ.setdefault("HUMANIZER_HOME", tempfile.mkdtemp(prefix="humanizer-test-"))

from humanizer.analysis import engine  # noqa: E402
from humanizer.kb import projects, sources, store  # noqa: E402
from humanizer.rewrite import gates  # noqa: E402
from humanizer.rewrite.contract import build as build_contracts  # noqa: E402
from humanizer.rewrite.gates import readability  # noqa: E402
from humanizer.text import parse, preserved_tokens  # noqa: E402

MACHINE = """# Why Onboarding Matters More Than Ever

In today's fast-paced digital landscape, customer onboarding has become a pivotal
component of sustainable growth. Companies across a wide range of industries are
beginning to realize that the first few weeks play a crucial role in retention.

## The Hidden Cost

Many organizations struggle with onboarding because they treat it as a technical
handoff rather than a strategic opportunity. This approach not only frustrates users
but also creates downstream burdens. It's not just about losing a customer — it's
about losing the compounding value that customer would have generated.

## Building a Framework

By leveraging these principles, teams can transform onboarding into a genuine
competitive advantage, unlocking value that was previously inaccessible. This approach
ensures that every customer receives attention, highlighting the importance of
treating onboarding as an ongoing commitment.

## Conclusion

In conclusion, onboarding represents one of the most underutilized levers available.
Whether you're a startup or an enterprise, investing in a robust, seamless experience
is essential for navigating the complexities of today's marketplace.
"""

HUMAN = """# What we got wrong about onboarding

We rebuilt onboarding twice in 2024. The first attempt failed, and the reason it failed
is worth writing down.

Our original theory was that people churned because the product was confusing. So we
built a tour. Seven steps, tooltips, the whole thing. Completion rate was 68%, which we
were pleased about for roughly a month, until someone pulled the retention curve for
tour-completers versus everyone else and the two lines were on top of each other.

The tour taught people where the buttons were. Nobody was churning because they
couldn't find the buttons.

What actually predicted retention was whether a team had imported real data in their
first week. Not sample data. Their data. Teams that did that stuck around at roughly
three times the rate of teams that didn't.

So we threw out the tour and built an importer instead. It took a quarter. Most of it
was writing parsers for other people's CSV exports, and one memorable week went
entirely to how Excel mangles dates.
"""


@pytest.fixture(scope="module")
def machine():
    return engine.analyze(MACHINE, "blog", use_oracle=False)


@pytest.fixture(scope="module")
def human():
    return engine.analyze(HUMAN, "blog", use_oracle=False)


# --- segmentation -----------------------------------------------------------

def test_sentence_offsets_index_the_original_string():
    doc = parse(MACHINE)
    for s in doc.sentences:
        assert MACHINE[s.start:s.end] == s.text or MACHINE[s.start:s.end].strip() == s.text


def test_abbreviations_and_decimals_do_not_split_sentences():
    doc = parse("Dr. Smith joined in 2019. Revenue grew 3.5% that year. That was it.")
    assert len(doc.sentences) == 3


def test_headings_start_sections():
    doc = parse(MACHINE)
    assert len(doc.sections) == 4
    assert doc.sections[0].title.startswith("Why Onboarding")


def test_preserved_tokens_finds_numbers_and_urls():
    tokens = preserved_tokens("We grew 14% and shipped at https://example.com/x on 2025-10-01.")
    assert any("14" in n for n in tokens["numbers"])
    assert tokens["urls"] == ["https://example.com/x"]


# --- discrimination ---------------------------------------------------------

def test_machine_text_scores_far_above_human_text(machine, human):
    assert machine.risk > 70, f"machine text scored only {machine.risk}"
    assert human.risk < 25, f"human text scored {human.risk} — false positive"
    assert machine.risk - human.risk > 45


def test_score_does_not_saturate():
    """A compressive curve must leave headroom, or every flawed doc pins at 100."""
    doubled = engine.analyze(MACHINE + "\n\n" + MACHINE, "blog", use_oracle=False)
    assert doubled.risk < 100


def test_findings_carry_evidence_spans_that_resolve(machine):
    for f in machine.findings:
        for e in f.evidence:
            assert 0 <= e.start < e.end <= len(MACHINE)


def test_known_constructions_are_caught(machine):
    titles = " ".join(f.title.lower() for f in machine.findings)
    assert "not just x but y" in titles
    assert "in today's" in titles
    assert "trailing participial" in titles


def test_every_finding_has_an_actionable_fix(machine):
    for f in machine.findings:
        assert len(f.fix) > 20
        assert len(f.explanation) > 40


# --- meaning contracts ------------------------------------------------------

def test_entities_do_not_span_line_breaks():
    contracts = build_contracts(parse(MACHINE))
    for c in contracts:
        for entity in c.entities:
            assert "\n" not in entity


def test_claims_are_whitespace_normalized():
    for c in build_contracts(parse(MACHINE)):
        for claim in c.claims:
            assert "\n" not in claim
            assert "  " not in claim


# --- gates ------------------------------------------------------------------

FAITHFUL = """# Why onboarding matters

Onboarding decides whether a sale becomes a relationship. The first few weeks set the
retention curve, and most of what happens later is that curve playing out.

## The hidden cost

Most teams treat onboarding as a technical handoff. Credentials get provisioned, a
welcome email goes out, the account moves to whoever owns renewals. Customers who never
reach a first real outcome churn far more often than customers who do. Losing the
customer is the visible part; losing what that customer would have compounded into is
the expensive part.

## Building a framework

Name the outcome for each segment. Instrument the path to it, because friction you have
not measured is friction you have only assumed. Give the people closest to the customer
permission to intervene early.

## Conclusion

Onboarding is one of the few levers where the work is unglamorous and the effect is
measurable.
"""

GUTTED = """# Onboarding

Onboarding is important. We think about it a lot. It matters to us.

## Notes

We have opinions on this topic and will share them later.
"""


def test_faithful_rewrite_passes_the_gates():
    _, summary = gates.check(MACHINE, FAITHFUL, "blog", "standard")
    assert summary["passed"], f"faithful rewrite failed: {summary['critical_failures']}"


def test_gutted_rewrite_fails_on_contract_coverage():
    _, summary = gates.check(MACHINE, GUTTED, "blog", "deep")
    assert not summary["passed"]
    assert "contract_coverage" in summary["critical_failures"]


def test_drift_tolerance_scales_with_strength():
    """A deep rework must not be held to a light touch's similarity floor."""
    light = {g.name: g for g in gates.check(MACHINE, FAITHFUL, "blog", "light")[0]}
    deep = {g.name: g for g in gates.check(MACHINE, FAITHFUL, "blog", "deep")[0]}
    assert light["meaning_preservation"].data["threshold"] > deep["meaning_preservation"].data["threshold"]


def test_dropped_numbers_fail_verbatim_preservation():
    original = "Retention rose 14 points after the importer shipped in Q3."
    rewrite = "Retention rose noticeably after the importer shipped."
    result = {g.name: g for g in gates.check(original, rewrite)[0]}
    assert not result["verbatim_preservation"].passed


def test_invented_statistics_fail_fact_integrity():
    original = "Onboarding time improved after we shipped the importer."
    rewrite = "Onboarding time fell 47% after we shipped the importer, saving $250,000."
    result = {g.name: g for g in gates.check(original, rewrite)[0]}
    assert not result["fact_integrity"].passed
    assert result["fact_integrity"].data["unbacked"]


def test_readability_gate_allows_a_lower_grade_than_the_original():
    """AI drafts inflate reading level; a good rewrite lowers it. That must not fail."""
    result = {g.name: g for g in gates.check(MACHINE, FAITHFUL, "blog", "standard")[0]}
    after = result["readability"].data["after"]
    assert after["grade"] < readability(MACHINE)["grade"]
    assert result["readability"].passed


def test_readability_gate_catches_flattened_prose():
    original = (
        "The architectural consequence of this decision propagates through every "
        "downstream subsystem, complicating subsequent migration efforts considerably."
    )
    rewrite = "It is bad. We must fix it. It will be hard. We will try."
    result = {g.name: g for g in gates.check(original, rewrite)[0]}
    assert not result["readability"].passed


# --- projects and directory sources -----------------------------------------

@pytest.fixture
def kb_dir(tmp_path):
    """A small directory of human-ish writing, plus files that must be skipped."""
    root = tmp_path / "writing"
    (root / "posts").mkdir(parents=True)
    for i in range(6):
        (root / "posts" / f"p{i}.md").write_text(HUMAN.replace("2024", f"202{i}"))
    (root / "posts" / "stub.md").write_text("Too short.")
    (root / ".hidden.md").write_text(HUMAN)
    (root / "node_modules").mkdir()
    (root / "node_modules" / "junk.md").write_text(HUMAN)
    (root / "image.png").write_bytes(b"\x89PNG")
    return root


def test_scan_indexes_prose_and_skips_noise(kb_dir):
    project_id = projects.create(f"scan-{kb_dir.name}-{id(kb_dir)}")["id"]
    source = sources.register(project_id, str(kb_dir), "blog")
    result = sources.scan(source["id"])
    assert result.indexed == 6, f"expected 6 indexed, got {result.indexed}"
    assert result.skipped == 1          # the stub, for being too short
    assert result.errors == 0
    indexed = [f["path"] for f in sources.problem_files(source["id"])]
    assert not any("node_modules" in p for p in indexed)


def test_rescan_is_incremental_then_notices_a_change(kb_dir):
    project_id = projects.create(f"rescan-{id(kb_dir)}")["id"]
    source = sources.register(project_id, str(kb_dir), "blog")
    sources.scan(source["id"])

    # 7 files are tracked: the 6 indexed plus the too-short stub, which stays recorded
    # as skipped so it is not re-read on every scan.
    again = sources.scan(source["id"])
    assert again.indexed == 0 and again.updated == 0
    assert again.unchanged == 7

    target = kb_dir / "posts" / "p0.md"
    target.write_text(HUMAN + "\n\nAn extra paragraph that changes the file's size and mtime.\n")
    changed = sources.scan(source["id"])
    assert changed.updated == 1
    assert changed.unchanged == 6


def test_deleted_files_lose_their_chunks(kb_dir):
    project_id = projects.create(f"delete-{id(kb_dir)}")["id"]
    source = sources.register(project_id, str(kb_dir), "blog")
    sources.scan(source["id"])
    (kb_dir / "posts" / "p1.md").unlink()
    result = sources.scan(source["id"])
    assert result.removed == 1


def test_projects_isolate_their_knowledge_bases(kb_dir):
    a = projects.create(f"iso-a-{id(kb_dir)}")["id"]
    b = projects.create(f"iso-b-{id(kb_dir)}")["id"]
    store.add_fact("Project A fact about importers.", "src", "2026-01", project=a)
    store.add_fact("Project B fact about billing.", "src", "2026-01", project=b)

    a_facts = [f["statement"] for f in store.all_facts(a)]
    b_facts = [f["statement"] for f in store.all_facts(b)]
    assert any("importers" in f for f in a_facts)
    assert not any("importers" in f for f in b_facts)

    source = sources.register(a, str(kb_dir), "blog")
    sources.scan(source["id"])
    assert store.retrieve_exemplars("onboarding tour", "blog", 3, project=a)
    assert store.retrieve_exemplars("onboarding tour", "blog", 3, project=b) == []


def test_active_project_round_trips():
    a = projects.create(f"active-{id(object())}")["id"]
    projects.set_active(a)
    assert projects.active_id() == a
    assert projects.resolve(None) == a


def test_citing_a_facts_own_source_and_date_is_not_fabrication():
    """The brief hands the writer each fact's source and date; citing them is correct."""
    project_id = projects.create(f"cite-{id(object())}")["id"]
    store.add_fact("Median time to first import fell from 11 days to 3.",
                   "internal retention review", "2026-03", project=project_id)
    original = "Onboarding time improved after we shipped the importer."
    rewrite = ("Median time to first import fell from 11 days to 3. We stopped debating it "
               "after the March 2026 retention review.")
    result = {g.name: g for g in gates.check(original, rewrite, project=project_id)[0]}
    assert result["fact_integrity"].passed, result["fact_integrity"].detail


def test_a_stray_year_is_surfaced_but_does_not_block():
    project_id = projects.create(f"year-{id(object())}")["id"]
    original = "We shipped the importer and things improved."
    rewrite = "We shipped the importer in 2019 and things improved."
    result = {g.name: g for g in gates.check(original, rewrite, project=project_id)[0]}
    assert result["fact_integrity"].passed
    assert result["fact_integrity"].data["stray_years"] == ["2019"]


def test_an_invented_statistic_still_blocks():
    project_id = projects.create(f"stat-{id(object())}")["id"]
    original = "We shipped the importer and things improved."
    rewrite = "We shipped the importer and retention rose 47%, saving $250,000."
    result = {g.name: g for g in gates.check(original, rewrite, project=project_id)[0]}
    assert not result["fact_integrity"].passed
    assert result["fact_integrity"].data["unbacked"]


def test_calibration_explains_itself_when_it_cannot_run(tmp_path):
    """A silent empty result is the bug: say which threshold was missed."""
    root = tmp_path / "shorts"
    root.mkdir()
    for i in range(6):
        # Long enough to index for retrieval, too short to be a baseline sample.
        (root / f"n{i}.md").write_text(
            f"# Note {i}\n\n" + "We shipped the importer and retention moved. " * 12
        )
    project_id = projects.create(f"short-{id(tmp_path)}")["id"]
    source = sources.register(project_id, str(root), "blog")
    scan = sources.scan(source["id"])
    assert scan.indexed == 6, "these should still be indexed for voice retrieval"

    result = store.recompute_baselines(include_oracle=False, project=project_id)
    assert result["calibrated_types"] == []
    assert result["too_short_for_baselines"] == 6
    assert str(store.MIN_BASELINE_WORDS) in result["reason"]
    assert "voice retrieval" in result["reason"]


def test_calibration_succeeds_on_full_length_pieces(tmp_path):
    root = tmp_path / "posts"
    root.mkdir()
    for i in range(6):
        (root / f"p{i}.md").write_text(HUMAN.replace("2024", f"202{i}"))
    project_id = projects.create(f"full-{id(tmp_path)}")["id"]
    source = sources.register(project_id, str(root), "blog")
    sources.scan(source["id"])

    result = store.recompute_baselines(include_oracle=False, project=project_id)
    assert result["calibrated_types"] == ["blog"]
    assert result["reason"] == ""
    assert store.load_baseline_overrides("blog", project_id)
