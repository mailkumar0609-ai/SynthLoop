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
    extracted_triples: List[Dict[str, Any]]
    final_report: Dict[str, Any]

def get_active_model() -> str:
    """Automatically select DeepSeek API or any active key in .env."""
    if os.getenv("DEEPSEEK_API_KEY") and "your_" not in os.getenv("DEEPSEEK_API_KEY", ""):
        return "deepseek/deepseek-chat"
    if os.getenv("ANTHROPIC_API_KEY") and "your_" not in os.getenv("ANTHROPIC_API_KEY", ""):
        return "claude-3-5-sonnet-20241022"
    if os.getenv("GEMINI_API_KEY") and "your_" not in os.getenv("GEMINI_API_KEY", ""):
        return "gemini/gemini-2.5-flash"
    if os.getenv("USE_OLLAMA", "").lower() == "true":
        return os.getenv("OLLAMA_MODEL", "ollama/deepseek-r1:8b")
    raise RuntimeError("No valid DEEPSEEK_API_KEY found in .env")

def clean_json_output(raw_text: str) -> str:
    """Strip any reasoning tags or markdown fences so Pydantic parses cleanly."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()
    return cleaned

def literature_scout_node(state: SynthLoopState) -> Dict[str, Any]:
    """Node 1: Extract structured resistance triples from cached PubMed abstracts."""
    papers_text = "\n\n".join(
        [f"PMID: {p['pmid']}\nTitle: {p['title']}\nAbstract: {p['abstract']}" for p in state["papers"]]
    )

    schema_hint = json.dumps(ScoutExtractionResult.model_json_schema(), indent=2)
    prompt = (
        "You are an oncology research scientist. Extract structured drug-resistance mechanisms "
        "from the PubMed abstracts below. Only extract mechanisms explicitly supported by the text "
        "and include the exact PMID.\n"
        f"Return ONLY valid JSON matching this schema:\n{schema_hint}\n\n"
        f"Abstracts:\n{papers_text}"
    )

    response = completion(
        model=get_active_model(),
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.1,
    )

    raw = clean_json_output(response.choices[0].message.content)
    parsed = ScoutExtractionResult.model_validate_json(raw)
    return {"extracted_triples": [t.model_dump() for t in parsed.triples]}

def hypothesis_synthesizer_node(state: SynthLoopState) -> Dict[str, Any]:
    """Node 2: Cross-reference extracted bypass genes against verified OpenTargets drugs."""
    schema_hint = json.dumps(HypothesisReport.model_json_schema(), indent=2)
    prompt = (
        f"Target Query: {state['query']}\n\n"
        f"Extracted Literature Resistance Triples:\n{json.dumps(state['extracted_triples'], indent=2)}\n\n"
        f"Verified OpenTargets Drug & Pathway Database:\n{json.dumps(state['targets_db'], indent=2)}\n\n"
        "Synthesize and rank the top 3 combination therapy hypotheses to overcome resistance. "
        "CRITICAL RULE: Only recommend partner_drugs that appear in the Verified OpenTargets Drug Database above, "
        "and cite exact supporting_pmids from the extracted triples.\n"
        f"Return ONLY valid JSON matching this schema:\n{schema_hint}"
    )

    response = completion(
        model=get_active_model(),
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.2,
    )

    raw = clean_json_output(response.choices[0].message.content)
    report = HypothesisReport.model_validate_json(raw)
    return {"final_report": report.model_dump()}

def build_synthloop_graph():
    graph = StateGraph(SynthLoopState)
    graph.add_node("scout", literature_scout_node)
    graph.add_node("synthesizer", hypothesis_synthesizer_node)

    graph.set_entry_point("scout")
    graph.add_edge("scout", "synthesizer")
    graph.add_edge("synthesizer", END)

    return graph.compile()

if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[3] / "data"
    with open(data_dir / "kras_g12c_papers.json", "r", encoding="utf-8") as f:
        papers = json.load(f)
    with open(data_dir / "bypass_targets.json", "r", encoding="utf-8") as f:
        targets_db = json.load(f)

    print(f"Running SynthLoop Phase 3 using model: {get_active_model()}...")
    app = build_synthloop_graph()
    result = app.invoke({
        "query": "KRAS G12C inhibitor acquired resistance combinations",
        "papers": papers,
        "targets_db": targets_db,
        "extracted_triples": [],
        "final_report": {}
    })

    out_file = data_dir / "combination_hypotheses.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result["final_report"], f, indent=2, ensure_ascii=False)

    print(f"[OK] Extracted {len(result['extracted_triples'])} resistance triples.")
    print(f"[OK] Saved ranked hypotheses to data/combination_hypotheses.json")
    for h in result["final_report"].get("hypotheses", []):
        print(f"  #{h['rank']}: {h['primary_drug']} + {h['partner_drug']} (Target: {h['target_bypass_gene']}, Conf: {h['confidence_score']})")