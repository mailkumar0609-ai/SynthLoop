"""Retrospective validation: did SynthLoop's hypotheses later enter trials?

Method
    Freeze the literature at a cutoff date, run the pipeline on that corpus
    alone, then ask ClinicalTrials.gov whether each proposed combination was
    subsequently registered as a trial that started after the cutoff. A dumb
    baseline is scored over the same corpus and the same registry so the
    pipeline's ranking has something to beat.

Outcome per pair
    prior_art  a trial already started on or before the cutoff. The combination
               was public knowledge at the time, so proposing it is not a
               prediction. Scored separately and excluded from precision.
    hit        no prior trial, and at least one trial started after the cutoff.
    miss       no registered trial at all.

What this does and does not show
    It does NOT establish that the pipeline predicts biology. Two confounds are
    structural and neither is fixed here:

    1. The language model's training data postdates most usable cutoffs. Asked
       about 2021 KRAS resistance, a 2026 model already knows which combinations
       went to trial. This harness therefore measures "can the pipeline surface
       the combination given a frozen corpus", not "could it have been derived in
       2021". The baseline is what makes the number interpretable: if the
       pipeline cannot beat a frequency heuristic even with that advantage, the
       ranking carries no signal worth reporting.

    2. OpenTargets is queried live, so its drug lists and clinical stages reflect
       today, not the cutoff. A partner drug that did not exist at the cutoff can
       still be offered to the synthesizer. Fixing this needs historical
       OpenTargets snapshots; until then the leakage is disclosed, not corrected.

    A trial's presence also reflects commercial and regulatory choices, not only
    scientific merit, so a miss is not evidence that a hypothesis is wrong.
"""

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from synthloop.tools.clinicaltrials_client import ClinicalTrialsClient, parse_registry_date

PRIOR_ART, HIT, MISS = "prior_art", "hit", "miss"

# OpenTargets reports maximumClinicalStage as a string enum, not a number:
# APPROVAL, PHASE_3, PHASE_2_3, PHASE_2, PHASE_1_2, PHASE_1, UNKNOWN. Older
# caches and earlier API versions used a 0-4 numeric phase, so both are handled.
_STAGE_RANK = {
    "APPROVAL": 10, "PHASE_4": 9, "PHASE_3": 8, "PHASE_2_3": 7,
    "PHASE_2": 6, "PHASE_1_2": 5, "PHASE_1": 4, "PHASE_0": 3,
    "PRECLINICAL": 1, "UNKNOWN": 0, "": 0,
}


def clinical_stage_rank(value: Any) -> float:
    """Order a drug's development stage, most advanced highest.

    Returns 0 for anything unrecognised so an unexpected enum member sorts last
    rather than raising, which would take down a whole validation run.
    """
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value) * 2          # legacy 0-4 phase, scaled onto the enum
    return float(_STAGE_RANK.get(str(value or "").strip().upper(), 0))


# Registries record whichever name the sponsor filed under, so a protocol often
# names a drug by its development code. KRYSTAL-1's combination arm reads
# ["MRTX849", "Cetuximab"], and MRTX849 is adagrasib: matching the literal string
# "adagrasib" discarded a genuine combination arm, undercounting hits exactly as
# the basket studies overcounted them.
#
# INCOMPLETE BY CONSTRUCTION. This covers the KRAS G12C drugs in play and nothing
# else, so any new index drug needs an entry or its hits will be undercounted
# silently. The durable fix is to resolve synonyms and trade names from ChEMBL or
# OpenTargets (both expose them for a chembl_id) and cache them alongside the
# target profiles; until then, treat a miss for an unlisted drug with suspicion.
DRUG_ALIASES: Dict[str, List[str]] = {
    "ADAGRASIB": ["MRTX849", "MRTX-849"],
    "SOTORASIB": ["AMG 510", "AMG-510", "AMG510", "LUMAKRAS"],
    "DIVARASIB": ["GDC-6036"],
    "OLOMORASIB": ["LY3537982"],
}


def drug_name_variants(name: str) -> List[str]:
    """A drug's own name plus any development codes or trade names it files under."""
    base = str(name or "").strip()
    variants = [base] if base else []
    variants.extend(DRUG_ALIASES.get(base.upper(), []))
    return [v.lower() for v in variants if v]


def _mentions(haystack: str, drug: str) -> bool:
    return any(v in haystack for v in drug_name_variants(drug))


def pair_co_tested(trial: Dict[str, Any], primary: str, partner: str) -> Optional[str]:
    """Whether a trial actually tests the two drugs together, or just names both.

    The registry query is a text match over intervention fields, so it returns
    any study mentioning both drugs. NCT06532149 is an observational sexual-health
    study listing fourteen lung-cancer drugs; it matched "sotorasib AND
    dabrafenib" and scored as a hit for a combination nobody is testing. Umbrella
    trials do the same with one drug per arm.

    Two conditions are required. The study must be INTERVENTIONAL, which excludes
    observational cohorts that group patients by whatever therapy they arrived
    on. And both drugs must appear in a single arm, which excludes umbrella
    designs. Returns the basis, or None if the pair is not genuinely co-tested.

    Trials with no annotated arms fall back to "interventional, arms unannotated"
    and are reported separately: small combination studies sometimes omit arm
    groups, so excluding them outright would undercount, but they are weaker
    evidence than an explicit shared arm.
    """
    if str(trial.get("study_type", "")).upper() != "INTERVENTIONAL":
        return None
    arms = trial.get("arms") or []
    for arm in arms:
        joined = " | ".join(arm).lower()
        if _mentions(joined, primary) and _mentions(joined, partner):
            return "shared arm"
    if not arms:
        listed = " | ".join(trial.get("interventions") or []).lower()
        if _mentions(listed, primary) and _mentions(listed, partner):
            return "interventional, arms unannotated"
    return None


def _as_date(value: str) -> date:
    """Accept the same YYYY, YYYY/MM, YYYY/MM/DD forms the PubMed client takes."""
    text = str(value).strip().replace("/", "-")
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unparseable cutoff date: {value!r}")


def score_pair(
    trial_payload: Dict[str, Any],
    cutoff: date,
    primary: str = "",
    partner: str = "",
) -> Dict[str, Any]:
    """Classify one pair's registry record against the cutoff.

    A trial with no parseable start date is counted as undated rather than
    silently treated as post-cutoff; undated trials never create a hit, but their
    presence is reported so a pair is not called a miss on missing metadata.
    """
    before: List[str] = []
    after: List[Dict[str, str]] = []
    undated: List[str] = []
    excluded: List[Dict[str, str]] = []

    for trial in trial_payload.get("trials", []):
        basis = pair_co_tested(trial, primary, partner) if primary and partner else "unchecked"
        if basis is None:
            excluded.append({
                "nct_id": trial.get("nct_id", ""),
                "study_type": trial.get("study_type", ""),
                "reason": "names both drugs but does not co-test them",
            })
            continue
        started = parse_registry_date(trial.get("start_date")) or parse_registry_date(
            trial.get("first_posted")
        )
        if started is None:
            undated.append(trial.get("nct_id", ""))
        elif started <= cutoff:
            before.append(trial.get("nct_id", ""))
        else:
            after.append({
                "nct_id": trial.get("nct_id", ""),
                "start_date": trial.get("start_date", ""),
                "phase": trial.get("phase", ""),
                "url": trial.get("url", ""),
                "basis": basis,
            })

    if before:
        outcome = PRIOR_ART
    elif after:
        outcome = HIT
    else:
        outcome = MISS

    after.sort(key=lambda t: t["start_date"])
    return {
        "pair": trial_payload.get("pair", ""),
        "outcome": outcome,
        "registered_total": trial_payload.get("trial_count", 0),
        "trials_before_cutoff": before,
        "trials_after_cutoff": after,
        "undated_trials": undated,
        "excluded_trials": excluded,
        "first_trial_after_cutoff": after[0]["start_date"] if after else None,
    }


def evaluate(
    pairs: Sequence[Tuple[str, str]],
    cutoff: date,
    client: Optional[ClinicalTrialsClient] = None,
) -> List[Dict[str, Any]]:
    """Score ranked pairs in order. Rank 1 is the pipeline's top hypothesis."""
    client = client or ClinicalTrialsClient()
    scored = []
    for position, (primary, partner) in enumerate(pairs, start=1):
        payload = client.combination_trials(primary, partner)
        row = score_pair(payload, cutoff, primary, partner)
        row["rank"] = position
        row["primary_drug"], row["partner_drug"] = primary, partner
        scored.append(row)
    return scored


def precision_at_k(scored: Sequence[Dict[str, Any]], k: int) -> Optional[float]:
    """Hits over scorable pairs in the top k.

    prior_art pairs are removed rather than counted either way: they were already
    registered at the cutoff, so counting them as hits would reward recall of
    public record, and counting them as misses would punish a correct statement.
    Returns None when nothing in the top k is scorable, which is itself a finding
    and must not be reported as 0.0.
    """
    top = [r for r in scored if r["rank"] <= k]
    scorable = [r for r in top if r["outcome"] != PRIOR_ART]
    if not scorable:
        return None
    return round(sum(1 for r in scorable if r["outcome"] == HIT) / len(scorable), 3)


def baseline_pairs(
    papers: Sequence[Dict[str, Any]],
    targets_db: Dict[str, Any],
    primary_drug: str,
    top_n: int = 3,
) -> List[Tuple[str, str]]:
    """Frequency heuristic, no LLM: the index drug paired with the most advanced
    known drug against the most-discussed bypass gene.

    Genes are ranked by how often their symbol appears in the corpus; within a
    gene, the partner is the drug with the highest maximumClinicalStage, ties
    broken alphabetically so the baseline is deterministic. This is the number
    the pipeline has to beat to have earned its ranking.

    Two exclusions keep it an honest baseline rather than a degenerate one. A
    gene the index drug itself targets is skipped: a bypass target is by
    definition not the drug's own target, and including KRAS paired Adagrasib
    with Adagrasib, whose registry query then matched all 40 Adagrasib trials and
    scored as prior art. The index drug is also never returned as its own
    partner.
    """
    corpus = " ".join(
        f"{p.get('title', '')} {p.get('abstract', '')}" for p in papers
    ).upper()

    index = str(primary_drug or "").strip().upper()

    ranked_genes = []
    for gene, info in (targets_db or {}).items():
        if not isinstance(info, dict) or "error" in info or not info.get("known_drugs"):
            continue
        targets_the_index_drug = any(
            str(d.get("name", "")).strip().upper() == index for d in info["known_drugs"]
        )
        if targets_the_index_drug:
            continue
        mentions = corpus.count(gene.upper())
        if mentions:
            ranked_genes.append((mentions, gene))
    # Most mentioned first; gene name breaks ties for determinism.
    ranked_genes.sort(key=lambda x: (-x[0], x[1]))

    pairs: List[Tuple[str, str]] = []
    for _, gene in ranked_genes:
        drugs = targets_db[gene].get("known_drugs", [])
        best = sorted(
            drugs,
            key=lambda d: (-clinical_stage_rank(d.get("max_stage")), str(d.get("name", "")).upper()),
        )
        for drug in best:
            name = str(drug.get("name", "")).strip()
            if name.upper() == index:
                continue
            if name and (primary_drug, name) not in pairs:
                pairs.append((primary_drug, name))
                break
        if len(pairs) >= top_n:
            break
    return pairs


def drug_to_gene_index(targets_db: Dict[str, Any]) -> Dict[str, str]:
    """Reverse OpenTargets: upper-cased drug name -> the gene it is listed under.

    A drug can target several genes; the first listing wins, which is enough to
    answer "was this bypass gene addressed at all". Amivantamab appears under
    both EGFR and MET, so its attribution depends on iteration order - a known
    limitation of collapsing a bispecific onto one gene.
    """
    index: Dict[str, str] = {}
    for gene, info in (targets_db or {}).items():
        if not isinstance(info, dict) or "error" in info:
            continue
        for drug in info.get("known_drugs", []) or []:
            name = str(drug.get("name", "")).strip().upper()
            if name:
                index.setdefault(name, gene.upper())
    return index


def observed_partner_genes(
    primary_drug: str,
    cutoff: date,
    targets_db: Dict[str, Any],
    client: Optional[ClinicalTrialsClient] = None,
) -> Dict[str, List[Dict[str, str]]]:
    """The answer set: bypass genes actually co-targeted after the cutoff.

    Pulls every trial naming the primary drug, keeps those that started after the
    cutoff, and maps each co-intervention back to a gene. This is what pair-level
    precision cannot see - proposing an EGFR inhibitor when the registry tested an
    EGFR antibody is right about the target and wrong about the modality, and
    those are different kinds of error.
    """
    client = client or ClinicalTrialsClient()
    index = drug_to_gene_index(targets_db)
    primary_upper = primary_drug.strip().upper()
    observed: Dict[str, List[Dict[str, str]]] = {}

    for trial in client.drug_trials(primary_drug):
        started = parse_registry_date(trial.get("start_date")) or parse_registry_date(
            trial.get("first_posted")
        )
        if started is None or started <= cutoff:
            continue
        for name in trial.get("interventions", []):
            key = name.strip().upper()
            if key == primary_upper:
                continue
            gene = index.get(key)
            if gene:
                observed.setdefault(gene, []).append({
                    "drug": name,
                    "nct_id": trial.get("nct_id", ""),
                    "start_date": trial.get("start_date", ""),
                })
    return observed


def score_targets(
    scored: Sequence[Dict[str, Any]],
    hypotheses: Sequence[Dict[str, Any]],
    observed: Dict[str, List[Dict[str, str]]],
) -> List[Dict[str, Any]]:
    """Annotate each scored pair with whether its bypass gene was co-targeted."""
    genes = [str(h.get("target_bypass_gene", "")).strip().upper() for h in hypotheses]
    out = []
    for row, gene in zip(scored, genes):
        row = dict(row)
        hits = observed.get(gene, [])
        row["bypass_gene"] = gene
        row["target_outcome"] = HIT if hits else MISS
        row["target_evidence"] = hits[:3]
        out.append(row)
    return out


def target_precision_at_k(scored: Sequence[Dict[str, Any]], k: int) -> Optional[float]:
    """Distinct bypass genes co-targeted, over distinct genes proposed, in the
    top k. Counted per gene rather than per pair so two hypotheses naming the
    same gene cannot double-count a single correct target."""
    top = [r for r in scored if r["rank"] <= k and r.get("bypass_gene")]
    if not top:
        return None
    by_gene = {r["bypass_gene"]: r["target_outcome"] for r in top}
    return round(sum(1 for v in by_gene.values() if v == HIT) / len(by_gene), 3)


def summarise(scored: Sequence[Dict[str, Any]], ks: Sequence[int] = (1, 3)) -> Dict[str, Any]:
    counts = {outcome: sum(1 for r in scored if r["outcome"] == outcome)
              for outcome in (HIT, MISS, PRIOR_ART)}
    summary = {
        "pairs_scored": len(scored),
        "counts": counts,
        "precision_at_k": {f"P@{k}": precision_at_k(scored, k) for k in ks},
    }
    if any("target_outcome" in r for r in scored):
        summary["target_counts"] = {
            outcome: sum(1 for r in scored if r.get("target_outcome") == outcome)
            for outcome in (HIT, MISS)
        }
        summary["target_precision_at_k"] = {
            f"T@{k}": target_precision_at_k(scored, k) for k in ks
        }
    return summary


def to_markdown(report: Dict[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        "# SynthLoop retrospective validation",
        "",
        f"- **Query:** {cfg['query']}",
        f"- **Cutoff:** {cfg['cutoff']} by {cfg.get('date_type', 'edat')}"
        " (corpus frozen; trials scored by start date)",
        f"- **Corpus:** {cfg['paper_count']} abstracts, newest {cfg['newest_paper_year']}",
        f"- **Learned rules applied:** {cfg.get('learned_rules_applied', 0)}"
        + (" (contaminated: rules postdate the cutoff)" if cfg.get("learned_rules_applied") else ""),
        f"- **Generated:** {report['generated_at']}",
        "",
        "## Results",
        "",
        "Pair-level asks whether the exact combination reached a trial. Target-level "
        "asks whether the bypass gene was co-targeted at all, by any drug.",
        "",
        "| Arm | Pairs | Hits | Misses | Prior art | P@1 | P@3 | T@1 | T@3 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
    for arm in ("pipeline", "baseline"):
        s = report[arm]["summary"]
        p = s["precision_at_k"]
        t = s.get("target_precision_at_k", {})
        lines.append(
            f"| {arm} | {s['pairs_scored']} | {s['counts']['hit']} | {s['counts']['miss']} "
            f"| {s['counts']['prior_art']} | {fmt(p.get('P@1'))} | {fmt(p.get('P@3'))} "
            f"| {fmt(t.get('T@1'))} | {fmt(t.get('T@3'))} |"
        )

    observed = report.get("observed_partner_genes") or {}
    if observed:
        lines += ["", "## Bypass genes actually co-targeted after the cutoff", ""]
        for gene, drugs in sorted(observed.items()):
            lines.append(f"- **{gene}** — {', '.join(drugs[:6])}")

    for arm in ("pipeline", "baseline"):
        lines += ["", f"## {arm.capitalize()} pairs", ""]
        for r in report[arm]["scored"]:
            detail = ""
            if r["outcome"] == HIT:
                first = r["trials_after_cutoff"][0]
                detail = f" — first trial {first['start_date']} ([{first['nct_id']}]({first['url']}))"
            elif r["outcome"] == PRIOR_ART:
                detail = f" — already registered at cutoff ({len(r['trials_before_cutoff'])} trial(s))"
            target = ""
            if r.get("bypass_gene"):
                target = f" · target `{r['target_outcome']}` ({r['bypass_gene']}"
                if r.get("target_evidence"):
                    target += f", e.g. {r['target_evidence'][0]['drug']}"
                target += ")"
            lines.append(f"{r['rank']}. **{r['pair']}** — `{r['outcome']}`{detail}{target}")

    lines += [
        "",
        "## Limitations",
        "",
        "These apply to every number above and are not corrected by this harness:",
        "",
        "1. The language model's training data postdates the cutoff, so the pipeline "
        "may recall combinations rather than derive them. The baseline comparison is "
        "what makes the result interpretable.",
        "2. OpenTargets is queried live, so partner drugs and clinical stages reflect "
        "today rather than the cutoff.",
        "3. Trial registration reflects commercial and regulatory decisions, so a miss "
        "is not evidence that a hypothesis is wrong.",
        "",
    ]
    return "\n".join(lines)


def run(
    query: str,
    genes: Sequence[str],
    cutoff: str,
    max_papers: int = 20,
    primary_drug: Optional[str] = None,
    top_n: int = 3,
    use_memory: bool = False,
    cache: Optional[Path] = None,
    date_type: str = "edat",
) -> Dict[str, Any]:
    """Fetch a frozen corpus, run both arms, score both against the registry.

    use_memory is off by default because learned heuristic rules are recorded
    from lab feedback dated long after any retrospective cutoff, and they name
    the drug pairs directly: a BOOST rule reading "Adagrasib + Tepotinib
    (VALIDATED)" hands the pipeline the exact answer the registry is about to be
    asked for. Turn it on only to measure what the memory contributes, and read
    the result as contaminated by construction.

    cache stores the corpus and the pipeline's hypotheses after the LLM stage.
    Scoring can then be re-run from it without calling the model again, so the
    registry can be re-queried later without paying for inference twice - and
    without the pipeline arm silently changing between runs, which would make
    two reports incomparable.

    date_type defaults to edat, the date a record entered PubMed, rather than
    pdat, its publication date. pdat can be an ahead-of-print date earlier than
    the record's appearance in the index, so a pdat-bounded corpus contains
    papers nobody could have retrieved on the cutoff date. For this query at a
    2021-12-31 cutoff, 3 of 12 abstracts were in that category. edat answers the
    question the experiment actually asks: what was findable at the time.
    """
    # Imported here so the scoring functions above stay importable without the
    # LLM stack or network clients.
    from synthloop.agents.workflow import build_synthloop_graph
    from synthloop.memory.reflection_loop import ContinuousLearningMemory
    from synthloop.tools.opentargets_client import OpenTargetsClient
    from synthloop.tools.pubmed_client import PubMedClient

    cutoff_date = _as_date(cutoff)

    if cache and Path(cache).exists():
        cached = json.loads(Path(cache).read_text(encoding="utf-8"))
        papers, targets_db = cached["papers"], cached["targets_db"]
        hypotheses, learned_rules = cached["hypotheses"], cached.get("learned_rules", [])
        print(f"[cache] reusing {len(hypotheses)} hypotheses from {cache}")
    else:
        papers = PubMedClient().fetch_and_cache(
            query, max_results=max_papers, max_date=cutoff, date_type=date_type
        )
        if not papers:
            raise RuntimeError(f"No abstracts found for {query!r} up to {cutoff}.")
        targets_db = OpenTargetsClient().fetch_and_cache_targets(list(genes))
        learned_rules = ContinuousLearningMemory().load_rules() if use_memory else []

        result = build_synthloop_graph().invoke({
            "query": query,
            "papers": papers,
            "targets_db": targets_db,
            "learned_rules": learned_rules,
            "extracted_triples": [],
            "final_report": {},
        })
        hypotheses = result["final_report"].get("hypotheses", [])
        if cache:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            Path(cache).write_text(json.dumps({
                "query": query, "cutoff": cutoff, "papers": papers,
                "targets_db": targets_db, "learned_rules": learned_rules,
                "hypotheses": hypotheses,
            }, indent=2), encoding="utf-8")

    hypotheses = hypotheses[:top_n]
    pipeline_pairs = [(h["primary_drug"], h["partner_drug"]) for h in hypotheses]

    index_drug = primary_drug or (pipeline_pairs[0][0] if pipeline_pairs else "")
    base_pairs = baseline_pairs(papers, targets_db, index_drug, top_n=top_n)

    client = ClinicalTrialsClient()
    pipeline_scored = evaluate(pipeline_pairs, cutoff_date, client)
    baseline_scored = evaluate(base_pairs, cutoff_date, client)

    # Target-level scoring: which bypass genes were actually co-targeted after
    # the cutoff, regardless of which drug against them was used.
    observed = observed_partner_genes(index_drug, cutoff_date, targets_db, client)
    gene_index = drug_to_gene_index(targets_db)
    pipeline_scored = score_targets(pipeline_scored, hypotheses, observed)
    baseline_scored = score_targets(
        baseline_scored,
        [{"target_bypass_gene": gene_index.get(partner.upper(), "")} for _, partner in base_pairs],
        observed,
    )

    years = [str(p.get("year", "")) for p in papers if str(p.get("year", "")).isdigit()]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "query": query,
            "genes": list(genes),
            "cutoff": cutoff,
            "paper_count": len(papers),
            "newest_paper_year": max(years) if years else "unknown",
            "top_n": top_n,
            "index_drug": index_drug,
            "learned_rules_applied": len(learned_rules),
            "date_type": date_type,
        },
        "observed_partner_genes": {
            gene: sorted({e["drug"] for e in entries}) for gene, entries in observed.items()
        },
        "pipeline": {"scored": pipeline_scored, "summary": summarise(pipeline_scored)},
        "baseline": {
            "description": "most-mentioned bypass gene x most advanced known drug",
            "scored": baseline_scored,
            "summary": summarise(baseline_scored),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Retrospective validation for SynthLoop.")
    ap.add_argument("--query", required=True)
    ap.add_argument("--genes", nargs="+", required=True)
    ap.add_argument("--cutoff", required=True, help="YYYY, YYYY/MM or YYYY/MM/DD")
    ap.add_argument("--max-papers", type=int, default=20)
    ap.add_argument("--primary-drug", default=None)
    ap.add_argument("--top-n", type=int, default=3)
    ap.add_argument("--date-type", default="edat", choices=["edat", "pdat"],
                    help="edat (record entered PubMed) is correct for retrospective "
                         "runs; pdat can predate indexing and leaks papers.")
    ap.add_argument("--cache", default=None,
                    help="Reuse/store the corpus and post-LLM hypotheses here.")
    ap.add_argument(
        "--use-memory",
        action="store_true",
        help="Apply learned heuristic rules. Off by default: the rules postdate "
             "any cutoff and name the pairs, so they leak the answer.",
    )
    args = ap.parse_args()

    report = run(
        query=args.query,
        genes=args.genes,
        cutoff=args.cutoff,
        max_papers=args.max_papers,
        primary_drug=args.primary_drug,
        top_n=args.top_n,
        use_memory=args.use_memory,
        cache=Path(args.cache) if args.cache else None,
        date_type=args.date_type,
    )

    out_dir = Path(__file__).resolve().parents[3] / "data" / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"retrospective_{args.cutoff.replace('/', '')}"
    (out_dir / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / f"{stem}.md").write_text(to_markdown(report), encoding="utf-8")

    print(to_markdown(report))
    print(f"\n[OK] Written to data/validation/{stem}.json and .md")


if __name__ == "__main__":
    main()
