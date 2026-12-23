import os
import re
import json
import difflib
from pathlib import Path
from typing import TypedDict, List, Dict, Any
from dotenv import load_dotenv

from synthloop.agents.schemas import (
    ScoutExtractionResult,
    HypothesisReport,
)

load_dotenv()

class SynthLoopState(TypedDict):
    query: str
    papers: List[Dict[str, Any]]
    targets_db: Dict[str, Any]
    learned_rules: List[Dict[str, Any]]
    extracted_triples: List[Dict[str, Any]]
    final_report: Dict[str, Any]

def get_model_for_role(role: str) -> str:
    """Route bulk extraction to DeepSeek and complex biological reasoning to Claude via OpenRouter."""
    or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not or_key or "your_" in or_key:
        raise RuntimeError("No valid OPENROUTER_API_KEY found in .env")

    if role == "scout":
        return os.getenv("SCOUT_MODEL", "openrouter/deepseek/deepseek-chat").strip()
    # Synthesizer & Reflection Agent use Claude for deep scientific reasoning
    return os.getenv("REASONING_MODEL", "openrouter/anthropic/claude-opus-5.5").strip()

def call_llm_with_fallback(prompt: str, role: str = "reasoning", temperature: float = 0.1) -> str:
    """Call role-specific OpenRouter model, falling back to DeepSeek if credits/rate limits occur."""
    from litellm import completion  # lazy: keeps the deterministic core import-light

    primary_model = get_model_for_role(role)
    fallback_model = "openrouter/deepseek/deepseek-chat"
    try:
        res = completion(
            model=primary_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=1500,
        )
        return res.choices[0].message.content
    except Exception as e:
        if primary_model != fallback_model:
            print(f"[INFO] {primary_model} unavailable ({e}); falling back to {fallback_model}...")
            res = completion(
                model=fallback_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
            max_tokens=1500,
            )
            return res.choices[0].message.content
        raise

def clean_json_output(raw_text: str) -> str:
    """Strip reasoning tags and markdown fences so Pydantic parses cleanly."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    return match.group(0) if match else cleaned

def literature_scout_node(state: SynthLoopState) -> Dict[str, Any]:
    """Node 1 (DeepSeek): Extract structured resistance triples from cached PubMed abstracts."""
    papers_text = "\n\n".join(
        [f"PMID: {p['pmid']}\nTitle: {p['title']}\nAbstract: {p['abstract']}" for p in state["papers"]]
    )

    schema_hint = json.dumps(ScoutExtractionResult.model_json_schema(), indent=2)
    prompt = (
        "You are an oncology research scientist. Extract structured drug-resistance mechanisms "
        "from the PubMed abstracts below. Only extract mechanisms explicitly supported by the text "
        "and include the exact PMID.\n"
        f"Return ONLY valid JSON matching this schema (no markdown, no explanation):\n{schema_hint}\n\n"
        f"Abstracts:\n{papers_text}"
    )

    raw_response = call_llm_with_fallback(prompt, role="scout", temperature=0.1)
    raw = clean_json_output(raw_response)
    parsed = ScoutExtractionResult.model_validate_json(raw)
    return {"extracted_triples": [t.model_dump() for t in parsed.triples]}

def hypothesis_synthesizer_node(state: SynthLoopState) -> Dict[str, Any]:
    """Node 2 (Claude): Cross-reference bypass genes against OpenTargets drugs + Continuous Learning Rules."""
    schema_hint = json.dumps(HypothesisReport.model_json_schema(), indent=2)
    learned_rules = state.get("learned_rules", [])
    rules_block = (
        json.dumps(learned_rules, indent=2)
        if learned_rules
        else "No prior experimental feedback rules recorded yet."
    )

    prompt = (
        f"Target Query: {state['query']}\n\n"
        f"Extracted Literature Resistance Triples:\n{json.dumps(state['extracted_triples'], indent=2)}\n\n"
        f"Verified OpenTargets Drug & Pathway Database:\n{json.dumps(state['targets_db'], indent=2)}\n\n"
        f"CONTINUOUS LEARNING MEMORY:\n{rules_block}\n\n"
        "Synthesize and rank the top 3 combination therapy hypotheses to overcome resistance. "
        "CRITICAL RULE: Only recommend partner_drugs that appear in the Verified OpenTargets Drug Database above, "
        "and cite exact supporting_pmids from the extracted triples.\n"
        f"Return ONLY valid JSON matching this schema (no markdown, no explanation):\n{schema_hint}"
    )

    raw_response = call_llm_with_fallback(prompt, role="reasoning", temperature=0.2)
    raw = clean_json_output(raw_response)
    report = HypothesisReport.model_validate_json(raw)
    return {"final_report": report.model_dump()}

from synthloop.tools.clinicaltrials_client import ClinicalTrialsClient
from synthloop.agents.auditor import audit_hypotheses

def trial_verifier_node(state: SynthLoopState) -> Dict[str, Any]:
    """Node 6 (Deterministic): Enrich each hypothesis with live ClinicalTrials.gov novelty status."""
    ct = ClinicalTrialsClient()
    report = dict(state.get("final_report", {}))
    hypotheses = report.get("hypotheses", [])
    for h in hypotheses:
        trial_info = ct.check_combination_trials(h["primary_drug"], h["partner_drug"])
        h["novelty_status"] = trial_info["novelty_status"]
        h["clinical_trials"] = trial_info["trials"]
    report["hypotheses"] = hypotheses
    return {"final_report": report}

# The synthesizer is told to use only drugs from the verified OpenTargets list,
# but it restates them freely: the same run can yield Batoprtafib, Batoprotafib
# and BATOPROTAFIB. That breaks the exact-pair matching in the rescoring node
# below, which keys on drug names, so a learned rule silently stops applying.
# Pinning each partner back to the verified entry happens here, deterministically.
DRUG_MATCH_CUTOFF = 0.85

def canonical_drug_index(targets_db: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Map upper-cased verified drug names to their canonical entry."""
    index: Dict[str, Dict[str, Any]] = {}
    for gene, info in (targets_db or {}).items():
        if not isinstance(info, dict):
            continue
        for drug in info.get("known_drugs", []) or []:
            name = str(drug.get("name", "")).strip()
            if name:
                index.setdefault(name.upper(), {
                    "name": name,
                    "chembl_id": drug.get("chembl_id"),
                    "gene": gene,
                })
    return index

def display_drug_name(name: str) -> str:
    """OpenTargets stores names upper-cased. Title-case plain words for display
    but leave codes such as SGX-523 or BMS-817378 untouched."""
    return " ".join(w.capitalize() if w.isalpha() else w for w in str(name).split())

def drug_pinning_node(state: SynthLoopState) -> Dict[str, Any]:
    """Node 3 (Deterministic): pin partner drugs to the verified OpenTargets list."""
    index = canonical_drug_index(state.get("targets_db", {}))
    report = dict(state.get("final_report", {}))
    hypotheses = [dict(h) for h in report.get("hypotheses", [])]

    for h in hypotheses:
        proposed = str(h.get("partner_drug", "")).strip()
        entry = index.get(proposed.upper())
        status = "VERIFIED"

        if entry is None:
            close = difflib.get_close_matches(
                proposed.upper(), list(index), n=1, cutoff=DRUG_MATCH_CUTOFF
            )
            if close:
                entry, status = index[close[0]], "CORRECTED"
            else:
                status = "UNVERIFIED"

        h["partner_drug_proposed"] = proposed
        h["drug_verification"] = status
        if entry is not None:
            h["partner_drug"] = display_drug_name(entry["name"])
            h["partner_drug_chembl_id"] = entry["chembl_id"]
            h["partner_drug_target_gene"] = entry["gene"]

    report["hypotheses"] = hypotheses
    return {"final_report": report}

# A learned rule's weight_adjustment is applied here, deterministically, instead
# of being left to the LLM to honour from the prompt. An exact-pair rule (the
# same two drugs were logged in the lab) applies at full weight; a gene-level
# rule generalises from one experiment to every hypothesis hitting that target,
# so it applies at GENE_MATCH_DAMPING. Set that to 1.0 for undamped weights.
GENE_MATCH_DAMPING = 0.5

def rule_bearing_on(rule: Dict[str, Any], hypothesis: Dict[str, Any]):
    """Return (basis, factor) if this rule bears on this hypothesis, else None."""
    source = str(rule.get("source_feedback", "")).lower()
    primary = str(hypothesis.get("primary_drug", "")).lower()
    partner = str(hypothesis.get("partner_drug", "")).lower()
    if primary and partner and primary in source and partner in source:
        return ("exact pair", 1.0)

    gene = str(rule.get("target_gene", "")).upper()
    if gene and gene == str(hypothesis.get("target_bypass_gene", "")).upper():
        return (f"{gene} target", GENE_MATCH_DAMPING)
    return None

def audit_node(state: SynthLoopState) -> Dict[str, Any]:
    """Node 4 (Deterministic): run the anti-hallucination audit gate exactly once."""
    report = dict(state.get("final_report", {}))
    report["hypotheses"] = audit_hypotheses(
        [dict(h) for h in report.get("hypotheses", [])],
        state.get("papers", []),
        state.get("targets_db", {}),
        state.get("learned_rules", []),
    )
    return {"final_report": report}


def memory_rescoring_node(state: SynthLoopState) -> Dict[str, Any]:
    """Node 5 (Deterministic): apply learned weight adjustments, then re-rank."""
    report = dict(state.get("final_report", {}))
    hypotheses = [dict(h) for h in report.get("hypotheses", [])]
    rules = state.get("learned_rules", []) or []

    for h in hypotheses:
        base = float(h.get("confidence_score", 0.0) or 0.0)
        applied, delta = [], 0.0
        for rule in rules:
            bearing = rule_bearing_on(rule, h)
            if not bearing:
                continue
            basis, factor = bearing
            weight = float(rule.get("weight_adjustment", 0.0) or 0.0) * factor
            delta += weight
            applied.append({
                "rule_id": rule.get("rule_id"),
                "rule_type": rule.get("rule_type"),
                "basis": basis,
                "applied_weight": round(weight, 3),
            })
        h["base_confidence_score"] = round(base, 3)
        h["confidence_score"] = round(min(1.0, max(0.0, base + delta)), 3)
        h["memory_adjustments"] = applied

    # Re-rank so a boost or penalty actually moves a hypothesis. Python's sort
    # is stable, so ties keep the synthesizer's original ordering.
    hypotheses.sort(key=lambda x: x["confidence_score"], reverse=True)
    for position, h in enumerate(hypotheses, start=1):
        h["rank"] = position

    report["hypotheses"] = hypotheses
    return {"final_report": report}

def build_synthloop_graph():
    from langgraph.graph import StateGraph, END  # lazy, as above

    graph = StateGraph(SynthLoopState)
    graph.add_node("scout", literature_scout_node)
    graph.add_node("synthesizer", hypothesis_synthesizer_node)

    graph.add_node("pinner", drug_pinning_node)
    graph.add_node("auditor", audit_node)
    graph.add_node("rescorer", memory_rescoring_node)
    graph.add_node("verifier", trial_verifier_node)

    graph.set_entry_point("scout")
    graph.add_edge("scout", "synthesizer")
    graph.add_edge("synthesizer", "pinner")
    graph.add_edge("pinner", "auditor")
    graph.add_edge("auditor", "rescorer")
    graph.add_edge("rescorer", "verifier")
    graph.add_edge("verifier", END)

    return graph.compile()

if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[3] / "data"
    with open(data_dir / "kras_g12c_papers.json", "r", encoding="utf-8") as f:
        papers = json.load(f)
    with open(data_dir / "bypass_targets.json", "r", encoding="utf-8") as f:
        targets_db = json.load(f)

    rules_file = data_dir / "heuristic_memory.json"
    learned_rules = json.loads(rules_file.read_text(encoding="utf-8")) if rules_file.exists() else []

    print(f"Scout Model: {get_model_for_role('scout')} | Reasoning Model: {get_model_for_role('reasoning')}")
    app = build_synthloop_graph()
    result = app.invoke({
        "query": "KRAS G12C inhibitor acquired resistance combinations",
        "papers": papers,
        "targets_db": targets_db,
        "learned_rules": learned_rules,
        "extracted_triples": [],
        "final_report": {}
    })

    out_file = data_dir / "combination_hypotheses.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result["final_report"], f, indent=2, ensure_ascii=False)

    print(f"[OK] Extracted {len(result['extracted_triples'])} resistance triples.")
    for h in result["final_report"].get("hypotheses", []):
        print(f"  #{h['rank']}: {h['primary_drug']} + {h['partner_drug']} (Target: {h['target_bypass_gene']}, Conf: {h['confidence_score']})")