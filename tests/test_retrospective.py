"""Tests for retrospective scoring. No network: the registry is faked."""

import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from synthloop.tools.clinicaltrials_client import ClinicalTrialsClient, parse_registry_date
from synthloop.validation.retrospective import (
    HIT, MISS, PRIOR_ART, _as_date, baseline_pairs, clinical_stage_rank,
    drug_name_variants, drug_to_gene_index, evaluate, observed_partner_genes,
    pair_co_tested, precision_at_k, score_pair, score_targets, summarise,
    target_precision_at_k, to_markdown,
)

CUTOFF = date(2021, 12, 31)


def _payload(pair, trials, total=None):
    return {"pair": pair, "trial_count": total if total is not None else len(trials), "trials": trials}


def _trial(nct, start, phase="PHASE2", study_type="INTERVENTIONAL", arms=None,
           interventions=None):
    """A trial that genuinely co-tests A and B unless told otherwise."""
    return {"nct_id": nct, "start_date": start, "first_posted": "", "phase": phase,
            "study_type": study_type,
            "arms": [["A", "B"]] if arms is None else arms,
            "interventions": interventions if interventions is not None else ["A", "B"],
            "url": f"https://clinicaltrials.gov/study/{nct}"}


# ── date parsing ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,expected", [
    ("2021-03-15", date(2021, 3, 15)),
    ("2021-03", date(2021, 3, 1)),      # earliest point in the window
    ("2021", date(2021, 1, 1)),
    ("", None),
    ("not-a-date", None),
    ("2021-13-99", None),               # out of range, not silently clamped
])
def test_registry_dates_parse_or_return_none(raw, expected):
    assert parse_registry_date(raw) == expected


def test_cutoff_accepts_slashed_and_dashed_forms():
    assert _as_date("2021/12/31") == _as_date("2021-12-31") == date(2021, 12, 31)
    assert _as_date("2021") == date(2021, 1, 1)
    with pytest.raises(ValueError):
        _as_date("last tuesday")


# ── per-pair scoring ──────────────────────────────────────────────────────────

def test_trial_started_before_cutoff_is_prior_art_not_a_hit():
    """The combination was already on the registry, so proposing it is recall of
    public record, not a prediction."""
    row = score_pair(_payload("A + B", [_trial("NCT1", "2019-01-09")]), CUTOFF, "A", "B")
    assert row["outcome"] == PRIOR_ART
    assert row["trials_before_cutoff"] == ["NCT1"]


def test_trial_started_after_cutoff_is_a_hit_with_its_first_date():
    row = score_pair(_payload("A + B", [_trial("NCT2", "2023-05-01"), _trial("NCT3", "2022-02-01")]), CUTOFF, "A", "B")
    assert row["outcome"] == HIT
    assert row["first_trial_after_cutoff"] == "2022-02-01"      # earliest first
    assert [t["nct_id"] for t in row["trials_after_cutoff"]] == ["NCT3", "NCT2"]


def test_no_registered_trial_is_a_miss():
    assert score_pair(_payload("A + B", []), CUTOFF, "A", "B")["outcome"] == MISS


def test_a_single_prior_trial_outweighs_later_ones():
    """Any pre-cutoff trial makes the pair prior art, however many came later."""
    row = score_pair(_payload("A + B", [_trial("NCT1", "2020-01-01"), _trial("NCT2", "2024-01-01")]), CUTOFF, "A", "B")
    assert row["outcome"] == PRIOR_ART


def test_trial_on_the_cutoff_day_counts_as_prior_art():
    assert score_pair(_payload("A + B", [_trial("NCT1", "2021-12-31")]), CUTOFF, "A", "B")["outcome"] == PRIOR_ART


def test_undated_trials_are_reported_and_never_create_a_hit():
    """Missing metadata must not be scored as a post-cutoff trial."""
    row = score_pair(_payload("A + B", [_trial("NCT9", "")]), CUTOFF, "A", "B")
    assert row["outcome"] == MISS
    assert row["undated_trials"] == ["NCT9"]


def test_first_posted_is_used_when_start_date_is_absent():
    trial = _trial("NCT4", "")
    trial["first_posted"] = "2023-07-01"
    assert score_pair(_payload("A + B", [trial]), CUTOFF, "A", "B")["outcome"] == HIT


# ── aggregate metrics ─────────────────────────────────────────────────────────

def _scored(*outcomes):
    return [{"rank": i, "outcome": o} for i, o in enumerate(outcomes, start=1)]


def test_precision_excludes_prior_art_from_both_numerator_and_denominator():
    assert precision_at_k(_scored(PRIOR_ART, HIT, MISS), 3) == 0.5      # 1 hit of 2 scorable
    assert precision_at_k(_scored(HIT, MISS, MISS), 3) == pytest.approx(0.333)


def test_precision_is_none_not_zero_when_nothing_is_scorable():
    """An all-prior-art top-k means the metric is undefined, which is a finding
    in itself and must not be reported as a score of 0."""
    assert precision_at_k(_scored(PRIOR_ART, PRIOR_ART), 2) is None
    assert precision_at_k([], 3) is None


def test_precision_at_1_respects_rank_order():
    assert precision_at_k(_scored(HIT, MISS, MISS), 1) == 1.0
    assert precision_at_k(_scored(MISS, HIT, HIT), 1) == 0.0


def test_summary_counts_every_outcome_class():
    s = summarise(_scored(HIT, PRIOR_ART, MISS), ks=(1, 3))
    assert s["counts"] == {HIT: 1, MISS: 1, PRIOR_ART: 1}
    assert s["pairs_scored"] == 3


# ── baseline ──────────────────────────────────────────────────────────────────

BASE_TARGETS = {
    "MET": {"known_drugs": [{"name": "TEPOTINIB", "max_stage": "APPROVAL"},
                            {"name": "SGX-523", "max_stage": "PHASE_1"},
                            {"name": "ODDBALL", "max_stage": "NOT_AN_ENUM_MEMBER"}]},
    "EGFR": {"known_drugs": [{"name": "ERLOTINIB", "max_stage": "APPROVAL"}]},
    "BROKEN": {"error": "Target not found"},
    "NODRUGS": {"known_drugs": []},
}
BASE_PAPERS = [
    {"title": "MET amplification drives resistance", "abstract": "MET MET met signalling"},
    {"title": "EGFR feedback", "abstract": "EGFR reactivation"},
]


def test_baseline_ranks_by_corpus_mentions_then_picks_most_advanced_drug():
    pairs = baseline_pairs(BASE_PAPERS, BASE_TARGETS, "Sotorasib", top_n=2)
    assert pairs == [("Sotorasib", "TEPOTINIB"), ("Sotorasib", "ERLOTINIB")]


def test_baseline_skips_unresolved_and_drugless_targets():
    pairs = baseline_pairs(BASE_PAPERS, BASE_TARGETS, "Sotorasib", top_n=9)
    assert all(partner not in ("", None) for _, partner in pairs)
    assert len(pairs) == 2      # BROKEN and NODRUGS contribute nothing


def test_baseline_ignores_genes_absent_from_the_corpus():
    assert baseline_pairs([{"title": "unrelated", "abstract": "nothing"}], BASE_TARGETS, "X") == []


def test_baseline_is_deterministic():
    a = baseline_pairs(BASE_PAPERS, BASE_TARGETS, "Sotorasib", top_n=2)
    b = baseline_pairs(BASE_PAPERS, BASE_TARGETS, "Sotorasib", top_n=2)
    assert a == b


# ── evaluate / report ─────────────────────────────────────────────────────────

class FakeClient(ClinicalTrialsClient):
    def __init__(self, by_pair):
        super().__init__()
        self.by_pair = by_pair
        self.calls = []

    def combination_trials(self, primary_drug, partner_drug, page_size=50):
        self.calls.append((primary_drug, partner_drug))
        pair = f"{primary_drug} + {partner_drug}"
        trials = self.by_pair.get(partner_drug, [])
        for t in trials:                      # arms must name the real drugs
            t.setdefault("study_type", "INTERVENTIONAL")
            t["arms"] = [[primary_drug, partner_drug]]
        return _payload(pair, trials)


def test_evaluate_preserves_rank_order_and_labels_each_pair():
    client = FakeClient({"Tepotinib": [_trial("NCT2", "2023-01-01")], "Erlotinib": []})
    scored = evaluate([("Adagrasib", "Tepotinib"), ("Adagrasib", "Erlotinib")], CUTOFF, client)
    assert [r["rank"] for r in scored] == [1, 2]
    assert [r["outcome"] for r in scored] == [HIT, MISS]
    assert client.calls == [("Adagrasib", "Tepotinib"), ("Adagrasib", "Erlotinib")]


def test_markdown_report_states_both_arms_and_the_limitations():
    client = FakeClient({"Tepotinib": [_trial("NCT2", "2023-01-01")]})
    scored = evaluate([("Adagrasib", "Tepotinib")], CUTOFF, client)
    report = {
        "generated_at": "2026-12-23T00:00:00+00:00",
        "config": {"query": "q", "cutoff": "2021/12/31", "paper_count": 5, "newest_paper_year": "2021"},
        "pipeline": {"scored": scored, "summary": summarise(scored)},
        "baseline": {"scored": [], "summary": summarise([])},
    }
    md = to_markdown(report)
    assert "pipeline" in md and "baseline" in md
    assert "n/a" in md                      # undefined baseline precision, not 0.000
    assert "Limitations" in md and "training data postdates the cutoff" in md


# ── clinical stage ordering ───────────────────────────────────────────────────

def test_stage_rank_orders_the_opentargets_enum():
    """Regression: max_stage is a string enum, not a number. The baseline sorted
    on -(max_stage or 0) and crashed on real data with TypeError, while the test
    fixture's invented integers passed."""
    order = ["APPROVAL", "PHASE_3", "PHASE_2_3", "PHASE_2", "PHASE_1_2", "PHASE_1", "UNKNOWN"]
    ranks = [clinical_stage_rank(v) for v in order]
    assert ranks == sorted(ranks, reverse=True), ranks


def test_stage_rank_tolerates_unknown_members_and_legacy_numbers():
    assert clinical_stage_rank("SOMETHING_NEW") == 0
    assert clinical_stage_rank(None) == 0
    assert clinical_stage_rank(4) > clinical_stage_rank("PHASE_1")   # legacy numeric phase


def test_baseline_survives_an_unrecognised_stage_value():
    pairs = baseline_pairs(BASE_PAPERS, BASE_TARGETS, "Sotorasib", top_n=1)
    assert pairs == [("Sotorasib", "TEPOTINIB")]   # ODDBALL sorts last, does not raise


def test_baseline_never_pairs_the_index_drug_with_itself():
    """Regression: KRAS is the most-mentioned gene and Adagrasib is an approved
    KRAS drug, so the baseline proposed 'Adagrasib + ADAGRASIB'. Its registry
    query then matched all 40 Adagrasib trials and scored as prior art."""
    targets = {
        "KRAS": {"known_drugs": [{"name": "ADAGRASIB", "max_stage": "APPROVAL"}]},
        "MET": {"known_drugs": [{"name": "TEPOTINIB", "max_stage": "APPROVAL"}]},
    }
    papers = [{"title": "KRAS KRAS KRAS resistance via MET", "abstract": "KRAS MET"}]
    pairs = baseline_pairs(papers, targets, "Adagrasib", top_n=3)
    assert pairs == [("Adagrasib", "TEPOTINIB")]
    assert all(partner.upper() != "ADAGRASIB" for _, partner in pairs)


# ── target-level scoring ──────────────────────────────────────────────────────

TARGETS_FOR_INDEX = {
    "EGFR": {"known_drugs": [{"name": "CETUXIMAB"}, {"name": "DACOMITINIB"}]},
    "MET": {"known_drugs": [{"name": "TEPOTINIB"}]},
    "BROKEN": {"error": "Target not found"},
}


def test_drug_gene_index_is_upper_cased_and_skips_unresolved_targets():
    index = drug_to_gene_index(TARGETS_FOR_INDEX)
    assert index["CETUXIMAB"] == "EGFR" and index["TEPOTINIB"] == "MET"
    assert "BROKEN" not in index.values()


class FakeDrugTrials(ClinicalTrialsClient):
    def __init__(self, trials):
        super().__init__()
        self._trials = trials

    def drug_trials(self, drug, page_size=200, max_pages=5):
        return self._trials


def test_observed_genes_keeps_only_post_cutoff_trials_and_drops_the_primary():
    trials = [
        {"nct_id": "NCT_A", "start_date": "2023-01-01", "first_posted": "",
         "interventions": ["Sotorasib", "Cetuximab"]},
        {"nct_id": "NCT_OLD", "start_date": "2020-01-01", "first_posted": "",
         "interventions": ["Sotorasib", "Tepotinib"]},
    ]
    observed = observed_partner_genes("Sotorasib", CUTOFF, TARGETS_FOR_INDEX, FakeDrugTrials(trials))
    assert set(observed) == {"EGFR"}              # MET came from a pre-cutoff trial
    assert observed["EGFR"][0]["drug"] == "Cetuximab"


def test_observed_genes_ignores_interventions_that_map_to_no_gene():
    trials = [{"nct_id": "N1", "start_date": "2023-01-01", "first_posted": "",
               "interventions": ["Sotorasib", "Computed Tomography", "Pembrolizumab"]}]
    assert observed_partner_genes("Sotorasib", CUTOFF, TARGETS_FOR_INDEX, FakeDrugTrials(trials)) == {}


def test_right_target_wrong_modality_is_a_target_hit_and_a_pair_miss():
    """The whole point of the metric: proposing an EGFR TKI when the registry
    tested an EGFR antibody is right about the biology and wrong about the drug
    class, which pair-level precision scores identically to nonsense."""
    scored = [{"rank": 1, "outcome": MISS, "pair": "Sotorasib + Dacomitinib"}]
    hypotheses = [{"target_bypass_gene": "EGFR"}]
    observed = {"EGFR": [{"drug": "Cetuximab", "nct_id": "N1", "start_date": "2023-01-01"}]}
    out = score_targets(scored, hypotheses, observed)
    assert out[0]["outcome"] == MISS
    assert out[0]["target_outcome"] == HIT
    assert out[0]["target_evidence"][0]["drug"] == "Cetuximab"


def test_target_precision_counts_genes_once_not_per_pair():
    """Two hypotheses naming the same gene must not double-count one target."""
    scored = [
        {"rank": 1, "bypass_gene": "MET", "target_outcome": HIT},
        {"rank": 2, "bypass_gene": "MET", "target_outcome": HIT},
        {"rank": 3, "bypass_gene": "EGFR", "target_outcome": MISS},
    ]
    assert target_precision_at_k(scored, 3) == 0.5      # 1 of 2 distinct genes
    assert target_precision_at_k(scored, 1) == 1.0


def test_target_precision_is_none_when_no_gene_is_known():
    assert target_precision_at_k([{"rank": 1, "bypass_gene": ""}], 1) is None


def test_summary_omits_target_metrics_when_nothing_was_target_scored():
    assert "target_precision_at_k" not in summarise(_scored(HIT, MISS))


# ── co-testing filter ─────────────────────────────────────────────────────────

def test_observational_basket_study_is_not_a_combination_trial():
    """Regression: NCT06532149 is an observational sexual-health study listing
    fourteen lung-cancer drugs. It matched "sotorasib AND dabrafenib" and was
    scored as a hit for a combination nobody is testing."""
    basket = _trial("NCT06532149", "2024-08-05", study_type="OBSERVATIONAL",
                    arms=[["Osimertinib", "Sotorasib", "Dabrafenib", "Trametinib"]],
                    interventions=["Sotorasib", "Dabrafenib"])
    row = score_pair(_payload("Sotorasib + Dabrafenib", [basket]), CUTOFF,
                     "Sotorasib", "Dabrafenib")
    assert row["outcome"] == MISS
    assert row["excluded_trials"][0]["nct_id"] == "NCT06532149"


def test_umbrella_trial_with_one_drug_per_arm_is_excluded():
    umbrella = _trial("NCT_UMB", "2023-01-01", arms=[["Sotorasib"], ["Dabrafenib"]],
                      interventions=["Sotorasib", "Dabrafenib"])
    row = score_pair(_payload("Sotorasib + Dabrafenib", [umbrella]), CUTOFF,
                     "Sotorasib", "Dabrafenib")
    assert row["outcome"] == MISS


def test_shared_arm_counts_and_records_its_basis():
    real = _trial("NCT_REAL", "2023-01-01",
                  arms=[["Osimertinib", "Savolitinib"]],
                  interventions=["Osimertinib", "Savolitinib"])
    row = score_pair(_payload("Osimertinib + Savolitinib", [real]), CUTOFF,
                     "Osimertinib", "Savolitinib")
    assert row["outcome"] == HIT
    assert row["trials_after_cutoff"][0]["basis"] == "shared arm"


def test_unannotated_arms_fall_back_but_are_labelled_as_weaker_evidence():
    """Small combination studies sometimes omit arm groups; excluding them
    outright would undercount, so they are kept and flagged."""
    bare = _trial("NCT_BARE", "2023-01-01", arms=[],
                  interventions=["Sotorasib", "Tepotinib"])
    row = score_pair(_payload("Sotorasib + Tepotinib", [bare]), CUTOFF,
                     "Sotorasib", "Tepotinib")
    assert row["outcome"] == HIT
    assert row["trials_after_cutoff"][0]["basis"] == "interventional, arms unannotated"


# ── drug synonyms ─────────────────────────────────────────────────────────────

def test_development_codes_count_as_the_same_drug():
    """Regression: KRYSTAL-1's combination arm reads ["MRTX849", "Cetuximab"].
    MRTX849 is adagrasib, so matching the literal name discarded a real arm."""
    assert "mrtx849" in drug_name_variants("Adagrasib")
    assert "amg 510" in drug_name_variants("Sotorasib")
    krystal = {"study_type": "INTERVENTIONAL",
               "arms": [["MRTX849"], ["MRTX849", "Cetuximab"]],
               "interventions": ["MRTX849", "Cetuximab"]}
    assert pair_co_tested(krystal, "Adagrasib", "Cetuximab") == "shared arm"


def test_an_unlisted_drug_still_matches_on_its_own_name():
    assert drug_name_variants("Tepotinib") == ["tepotinib"]
    trial = {"study_type": "INTERVENTIONAL", "arms": [["Adagrasib", "Tepotinib"]],
             "interventions": ["Adagrasib", "Tepotinib"]}
    assert pair_co_tested(trial, "Adagrasib", "Tepotinib") == "shared arm"


def test_synonyms_do_not_rescue_a_separate_arm_design():
    """NCT04892017 puts sotorasib and trametinib in different cohorts."""
    umbrella = {"study_type": "INTERVENTIONAL",
                "arms": [["Inlexisertib", "Trametinib"], ["Inlexisertib", "AMG 510"]],
                "interventions": ["Sotorasib", "Trametinib"]}
    assert pair_co_tested(umbrella, "Sotorasib", "Trametinib") is None
