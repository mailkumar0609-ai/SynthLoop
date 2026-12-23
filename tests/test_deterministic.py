"""Unit tests for SynthLoop's deterministic layer.

These nodes are the parts of the pipeline that can be checked without an LLM,
an API key or a network call, so they are the parts worth pinning down. The
imports below work because workflow.py defers litellm and langgraph.
"""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from synthloop.agents.auditor import audit_hypotheses
from synthloop.agents.workflow import (
    GENE_MATCH_DAMPING,
    audit_node,
    canonical_drug_index,
    display_drug_name,
    drug_pinning_node,
    memory_rescoring_node,
    rule_bearing_on,
)
from synthloop.memory.graph_memory import GraphMemory
from synthloop.tools.clinicaltrials_client import ClinicalTrialsClient
from synthloop.tools.dossier_exporter import citation_link
from synthloop.tools.pubmed_client import PubMedClient, SEED_CORPUS, corpus_filename


TARGETS_DB = {
    "MET": {
        "gene_symbol": "MET",
        "ensembl_id": "ENSG00000105976",
        "approved_name": "MET proto-oncogene",
        "pathways": [{"id": "R-HSA-6806834", "name": "Signaling by MET", "category": "Signal Transduction"}],
        "known_drugs": [
            {"name": "TEPOTINIB", "chembl_id": "CHEMBL3402762", "drug_type": "Small molecule", "max_stage": 4},
            {"name": "SGX-523", "chembl_id": "CHEMBL1readable", "drug_type": "Small molecule", "max_stage": 1},
        ],
        "depmap_crispr": {"strongest_gene_effect": -1.2, "is_strongly_essential": True},
    },
    "PTPN11": {
        "gene_symbol": "PTPN11",
        "pathways": [{"id": "R-HSA-112412", "name": "SOS-mediated signalling", "category": "Signal Transduction"}],
        "known_drugs": [{"name": "BATOPROTAFIB", "chembl_id": "CHEMBL4594311"}],
    },
    "BROKEN": {"error": "Target not found"},
}


def _hypothesis(**over):
    base = {
        "rank": 1,
        "primary_drug": "Adagrasib",
        "partner_drug": "Tepotinib",
        "target_bypass_gene": "MET",
        "biological_rationale": "MET amplification drives resistance.",
        "supporting_pmids": ["34953682"],
        "confidence_score": 0.9,
    }
    base.update(over)
    return base


# ── drug pinning ──────────────────────────────────────────────────────────────

def test_canonical_index_keys_on_upper_case():
    index = canonical_drug_index(TARGETS_DB)
    assert index["TEPOTINIB"]["chembl_id"] == "CHEMBL3402762"
    assert index["TEPOTINIB"]["gene"] == "MET"
    # A target that failed to resolve must not contribute drugs.
    assert all(entry["gene"] != "BROKEN" for entry in index.values())


def test_display_name_titlecases_words_but_leaves_codes():
    assert display_drug_name("TEPOTINIB") == "Tepotinib"
    assert display_drug_name("SGX-523") == "SGX-523"


@pytest.mark.parametrize(
    "proposed,expected_status,expected_name",
    [
        ("TEPOTINIB", "VERIFIED", "Tepotinib"),
        ("Batoprtafib", "CORRECTED", "Batoprotafib"),   # the real typo this node exists for
        ("Imaginarib", "UNVERIFIED", "Imaginarib"),
    ],
)
def test_pinning_classifies_and_rewrites(proposed, expected_status, expected_name):
    state = {"targets_db": TARGETS_DB, "final_report": {"hypotheses": [_hypothesis(partner_drug=proposed)]}}
    h = drug_pinning_node(state)["final_report"]["hypotheses"][0]
    assert h["drug_verification"] == expected_status
    assert h["partner_drug"] == expected_name
    assert h["partner_drug_proposed"] == proposed


def test_pinning_does_not_mutate_input_state():
    state = {"targets_db": TARGETS_DB, "final_report": {"hypotheses": [_hypothesis(partner_drug="TEPOTINIB")]}}
    before = copy.deepcopy(state)
    drug_pinning_node(state)
    assert state == before


# ── memory rescoring ──────────────────────────────────────────────────────────

def test_rule_bearing_prefers_exact_pair_over_gene():
    rule = {"source_feedback": "Adagrasib + Tepotinib (VALIDATED)", "target_gene": "MET"}
    assert rule_bearing_on(rule, _hypothesis()) == ("exact pair", 1.0)


def test_rule_bearing_damps_gene_level_generalisation():
    rule = {"source_feedback": "Sotorasib + Erlotinib (REJECTED)", "target_gene": "MET"}
    basis, factor = rule_bearing_on(rule, _hypothesis())
    assert basis == "MET target" and factor == GENE_MATCH_DAMPING


def test_rule_bearing_returns_none_when_unrelated():
    assert rule_bearing_on({"source_feedback": "A + B (REJECTED)", "target_gene": "EGFR"}, _hypothesis()) is None


def test_rescoring_clamps_to_unit_interval_and_records_provenance():
    rules = [{"rule_id": "RULE-002", "rule_type": "BOOST", "weight_adjustment": 0.5,
              "source_feedback": "Adagrasib + Tepotinib (VALIDATED)", "target_gene": "MET"}]
    state = {"learned_rules": rules, "final_report": {"hypotheses": [_hypothesis(confidence_score=0.9)]}}
    h = memory_rescoring_node(state)["final_report"]["hypotheses"][0]
    assert h["base_confidence_score"] == 0.9
    assert h["confidence_score"] == 1.0            # 0.9 + 0.5 clamped, not 1.4
    assert h["memory_adjustments"][0]["rule_id"] == "RULE-002"
    assert h["memory_adjustments"][0]["basis"] == "exact pair"


def test_rescoring_reranks_and_keeps_ties_stable():
    rules = [{"rule_id": "RULE-001", "rule_type": "PENALIZE", "weight_adjustment": -0.4,
              "source_feedback": "Adagrasib + Tepotinib (REJECTED)", "target_gene": "MET"}]
    hypotheses = [
        _hypothesis(rank=1, confidence_score=0.80),                                  # penalised to 0.40
        _hypothesis(rank=2, partner_drug="Batoprotafib", target_bypass_gene="PTPN11", confidence_score=0.60),
    ]
    out = memory_rescoring_node({"learned_rules": rules, "final_report": {"hypotheses": hypotheses}})
    ranked = out["final_report"]["hypotheses"]
    assert [h["rank"] for h in ranked] == [1, 2]
    assert ranked[0]["partner_drug"] == "Batoprotafib"   # the penalty actually moved it
    assert ranked[1]["confidence_score"] == 0.4


# ── audit gate ────────────────────────────────────────────────────────────────

def test_audit_strips_pmids_absent_from_the_corpus():
    h = _hypothesis(supporting_pmids=["34953682", "99999999"])
    out = audit_hypotheses([h], [{"pmid": "34953682"}], TARGETS_DB)
    assert out[0]["supporting_pmids"] == ["34953682"]
    assert any("unverified PMID" in f for f in out[0]["audit_flags"])


def test_audit_attaches_depmap_and_confirms_known_partner():
    out = audit_hypotheses([_hypothesis()], [{"pmid": "34953682"}], TARGETS_DB)
    assert out[0]["drug_target_verified"] is True
    assert out[0]["depmap_essentiality"]["is_strongly_essential"] is True


def test_audit_runs_exactly_once_per_pipeline_pass():
    """Regression: audit_hypotheses was wired into three nodes, and because its
    penalties are not idempotent the same two defects were charged three times
    (0.90 -> 0.45 -> 0.10). audit_node must apply them once."""
    state = {
        "papers": [{"pmid": "34953682"}],
        "targets_db": TARGETS_DB,
        "learned_rules": [],
        "final_report": {"hypotheses": [_hypothesis(partner_drug="Imaginarib", supporting_pmids=["99999999"])]},
    }
    once = audit_node(state)["final_report"]["hypotheses"][0]["confidence_score"]
    assert once == pytest.approx(0.45)   # 0.90 - 0.25 (no PMID) - 0.20 (unknown drug)

    twice = audit_hypotheses(
        copy.deepcopy(audit_node(state)["final_report"]["hypotheses"]),
        state["papers"], state["targets_db"],
    )[0]["confidence_score"]
    assert twice < once, "audit is not idempotent, so it must be called only once"


def test_audit_does_not_apply_learned_rules():
    """Rule enforcement belongs to memory_rescoring_node alone. The gate used to
    apply rules too, so every run charged each rule twice under two different
    formulas."""
    state = {
        "papers": [{"pmid": "34953682"}],
        "targets_db": TARGETS_DB,
        "learned_rules": [{"rule_id": "RULE-001", "rule_type": "PENALIZE", "weight_adjustment": -0.4,
                           "source_feedback": "Adagrasib + Tepotinib (REJECTED)", "target_gene": "MET"}],
        "final_report": {"hypotheses": [_hypothesis(confidence_score=0.9)]},
    }
    h = audit_node(state)["final_report"]["hypotheses"][0]
    assert h["confidence_score"] == pytest.approx(0.9), "audit must leave rule weighting to rescoring"
    assert not any("RULE-001" in f for f in h["audit_flags"])
    # The rule still lands, once, in the node that records provenance for it.
    rescored = memory_rescoring_node({"learned_rules": state["learned_rules"],
                                      "final_report": {"hypotheses": [h]}})["final_report"]["hypotheses"][0]
    assert rescored["confidence_score"] == pytest.approx(0.5)
    assert rescored["memory_adjustments"][0]["rule_id"] == "RULE-001"


def test_audit_preserves_the_display_cased_partner_name():
    """drug_pinning_node owns naming; the gate used to overwrite its title-cased
    name with OpenTargets' upper-cased one, so dossiers read TEPOTINIB."""
    h = audit_node({
        "papers": [{"pmid": "34953682"}],
        "targets_db": TARGETS_DB,
        "final_report": {"hypotheses": [_hypothesis(partner_drug="Tepotinib")]},
    })["final_report"]["hypotheses"][0]
    assert h["partner_drug"] == "Tepotinib"
    assert h["drug_target_verified"] is True


# ── graph payloads ────────────────────────────────────────────────────────────

def test_targets_payload_skips_unresolved_targets():
    rows = GraphMemory.targets_payload(TARGETS_DB)
    assert {r["gene_symbol"] for r in rows} == {"MET", "PTPN11"}   # BROKEN excluded
    met = next(r for r in rows if r["gene_symbol"] == "MET")
    assert {d["name"] for d in met["drugs"]} == {"TEPOTINIB", "SGX-523"}


def test_rules_payload_parses_drug_pair_out_of_source_feedback():
    rows = GraphMemory.rules_payload([{
        "rule_id": "RULE-001", "rule_type": "PENALIZE", "weight_adjustment": -0.4,
        "target_gene": "egfr", "source_feedback": "Sotorasib + Erlotinib (REJECTED)",
    }])
    assert rows[0]["drugs"] == ["SOTORASIB", "ERLOTINIB"]
    assert rows[0]["gene_symbol"] == "EGFR"


def test_rules_payload_drops_rules_without_an_id():
    assert GraphMemory.rules_payload([{"rule_type": "BOOST"}]) == []


def test_hypothesis_id_is_stable_so_reruns_update_rather_than_duplicate():
    report = {"target_query": "KRAS G12C", "hypotheses": [_hypothesis()]}
    first = GraphMemory.hypotheses_payload(report)[0]["hypothesis_id"]
    second = GraphMemory.hypotheses_payload(copy.deepcopy(report))[0]["hypothesis_id"]
    assert first == second == "KRAS G12C|ADAGRASIB+TEPOTINIB"


# ── clients (no network) ──────────────────────────────────────────────────────

def test_novelty_label_uses_the_true_total_not_the_page_size():
    """Regression: trial_count was len(page), capped at pageSize, so a pair with
    12 registered trials reported 5 and 'CROWDED (5+)' was the hard ceiling."""
    sample = [{"phase": "PHASE3"}] + [{"phase": "PHASE1"}] * 4
    assert "12 trials" in ClinicalTrialsClient.classify(12, sample)
    assert ClinicalTrialsClient.classify(0, []).startswith("NOVEL WHITE-SPACE")
    assert "1 trial," in ClinicalTrialsClient.classify(1, [{"phase": "PHASE3"}])


def test_each_query_caches_to_its_own_corpus_file():
    """Regression: fetch_and_cache defaulted to the KRAS seed corpus, so any
    fetch_fresh run on another query silently overwrote it (and data/ is
    gitignored, so the loss was unrecoverable)."""
    a = corpus_filename("KRAS G12C resistance")
    b = corpus_filename("EGFR osimertinib resistance")
    assert a != b and a.startswith("corpora/") and a.endswith(".json")
    assert SEED_CORPUS not in a and SEED_CORPUS not in b
    assert corpus_filename("  Mixed CASE / slashes  ") == "corpora/mixed-case-slashes.json"
    assert corpus_filename("") == "corpora/corpus.json"
    # A time-split run must not overwrite the unbounded corpus for the same query.
    assert corpus_filename("kras", max_date="2021/12/31") != corpus_filename("kras")
    assert "2021" in corpus_filename("kras", max_date="2021/12/31")


def test_search_pmids_sends_a_bounded_date_range(monkeypatch):
    """Both ends are required by E-utilities, so one-sided input is filled."""
    captured = {}

    class FakeResponse:
        def raise_for_status(self): pass
        def json(self): return {"esearchresult": {"idlist": ["1"]}}

    def fake_get(url, params=None, headers=None, timeout=None):
        captured.update(params)
        return FakeResponse()

    monkeypatch.setattr("synthloop.tools.pubmed_client.requests.get", fake_get)
    PubMedClient().search_pmids("kras", max_results=5, max_date="2021/12/31")
    assert captured["datetype"] == "pdat"
    assert captured["maxdate"] == "2021/12/31"
    assert captured["mindate"] == "1800/01/01"


def test_search_pmids_omits_date_params_when_unbounded(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self): pass
        def json(self): return {"esearchresult": {"idlist": []}}

    monkeypatch.setattr(
        "synthloop.tools.pubmed_client.requests.get",
        lambda url, params=None, headers=None, timeout=None: (captured.update(params), FakeResponse())[1],
    )
    PubMedClient().search_pmids("kras")
    assert "mindate" not in captured and "datetype" not in captured


# ── citation links ────────────────────────────────────────────────────────────

def test_citation_links_carry_their_path_separators():
    """Regression: the inline builder produced europepmc.org<id> and
    nih.gov/<pmid>, and the expression contained literal \\x27 escapes that made
    the module unimportable on every Python version."""
    assert citation_link("34953682") == "[PMID:34953682](https://pubmed.ncbi.nlm.nih.gov/34953682/)"
    assert citation_link("PPR:PPR123456") == "[PPR123456](https://europepmc.org/article/PPR/PPR123456)"
    for link in (citation_link("34953682"), citation_link("PPR:PPR1")):
        assert "://" in link and ".org/" in link or "nih.gov/" in link
        assert "org1" not in link and "govPPR" not in link
