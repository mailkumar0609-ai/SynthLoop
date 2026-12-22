import os
import re
import json
from pathlib import Path
from typing import TypedDict, List, Dict, Any
from dotenv import load_dotenv
from litellm import completion
from langgraph.graph import StateGraph, END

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

def trial_verifier_node(state: SynthLoopState) -> Dict[str, Any]:
    """Node 3 (Deterministic): Enrich each hypothesis with live ClinicalTrials.gov novelty status."""
    ct = ClinicalTrialsClient()
    report = dict(state.get("final_report", {}))
    hypotheses = report.get("hypotheses", [])
    for h in hypotheses:
        trial_info = ct.check_combination_trials(h["primary_drug"], h["partner_drug"])
        h["novelty_status"] = trial_info["novelty_status"]
        h["clinical_trials"] = trial_info["trials"]
    report["hypotheses"] = hypotheses
    return {"final_report": report}
def build_synthloop_graph():
    graph = StateGraph(SynthLoopState)
    graph.add_node("scout", literature_scout_node)
    graph.add_node("synthesizer", hypothesis_synthesizer_node)

    graph.set_entry_point("scout")
    graph.add_edge("scout", "synthesizer")
    graph.add_node("verifier", trial_verifier_node)
    graph.add_edge("synthesizer", "verifier")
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