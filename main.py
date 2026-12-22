"""SynthLoop API â€” Adaptive Cancer Drug Resistance & Combination Copilot.

Serves the single-page frontend at "/" and exposes:
  GET  /api/state     -> cached hypothesis report + learned heuristic rules + presets
  POST /api/discover  -> run the LangGraph Scout -> Synthesizer pipeline
  POST /api/feedback  -> log experimental feedback, distilling a new heuristic rule

The agent graph in src/synthloop/agents/workflow.py and the OpenRouter routing
it uses are imported as-is and never modified here.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DATA_DIR = ROOT / "data"
STATIC_DIR = ROOT / "static"
INDEX_FILE = STATIC_DIR / "index.html"
REPORT_FILE = DATA_DIR / "combination_hypotheses.json"
PAPERS_FILE = DATA_DIR / "kras_g12c_papers.json"
TARGETS_FILE = DATA_DIR / "bypass_targets.json"
MEMORY_FILE = DATA_DIR / "heuristic_memory.json"

load_dotenv()

from synthloop.agents.workflow import build_synthloop_graph, get_model_for_role  # noqa: E402
from synthloop.memory.reflection_loop import ContinuousLearningMemory  # noqa: E402
from synthloop.tools.dossier_exporter import DossierExporter  # noqa: E402
from synthloop.tools.opentargets_client import OpenTargetsClient  # noqa: E402
from synthloop.tools.pubmed_client import PubMedClient  # noqa: E402

app = FastAPI(title="SynthLoop", version="0.1.0")

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

PRESETS: List[Dict[str, Any]] = [
    {
        "id": "kras-g12c-nsclc",
        "label": "KRAS G12C (NSCLC)",
        "query": "KRAS G12C inhibitor acquired resistance combinations",
        "pubmed_query": "KRAS G12C resistance bypass pathway",
        "genes": ["KRAS", "MET", "EGFR", "PTPN11"],
    },
    {
        "id": "egfr-osimertinib",
        "label": "EGFR Osimertinib Resistance",
        "query": "EGFR osimertinib acquired resistance combination therapy",
        "pubmed_query": "osimertinib acquired resistance MET amplification bypass",
        "genes": ["EGFR", "MET", "ERBB2", "PIK3CA"],
    },
    {
        "id": "braf-v600e-melanoma",
        "label": "BRAF V600E Melanoma",
        "query": "BRAF V600E melanoma resistance combination therapy",
        "pubmed_query": "BRAF V600E melanoma acquired resistance MAPK reactivation",
        "genes": ["BRAF", "MAP2K1", "NRAS", "MET"],
    },
]

QUICK_REASONS: Dict[str, List[str]] = {
    "VALIDATED": [
        "Confirmed Xenograft Synergy",
        "Durable Tumor Regression",
        "Biomarker-Matched Response",
        "Well Tolerated In Vivo",
    ],
    "REJECTED": [
        "Overlapping GI/Skin Toxicity",
        "Pathway Rebound",
        "No Synergy In Vitro",
        "Dose-Limiting Myelosuppression",
    ],
}


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


class DiscoverRequest(BaseModel):
    query: str = Field(..., min_length=3, description="Resistance question for the agent graph")
    genes: List[str] = Field(default_factory=list, description="HGNC symbols to profile via OpenTargets")
    pubmed_query: Optional[str] = Field(None, description="Override for the PubMed search string")
    fetch_fresh: bool = Field(False, description="Re-fetch PubMed abstracts and OpenTargets profiles")
    max_papers: int = Field(8, ge=1, le=25)


class FeedbackRequest(BaseModel):
    primary_drug: str
    partner_drug: str
    target_gene: str
    outcome: str = Field(..., description="VALIDATED or REJECTED")
    notes: str = Field("", description="Clinical reasons and free-text scientist notes")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    if not INDEX_FILE.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(str(INDEX_FILE))


@app.get("/api/state")
def get_state() -> Dict[str, Any]:
    """Everything the SPA needs to paint on first load."""
    report = _read_json(REPORT_FILE, {})
    papers = _read_json(PAPERS_FILE, [])
    targets = _read_json(TARGETS_FILE, {})
    rules = _read_json(MEMORY_FILE, [])

    try:
        models = {
            "scout": get_model_for_role("scout"),
            "reasoning": get_model_for_role("reasoning"),
        }
    except RuntimeError as exc:
        models = {"scout": None, "reasoning": None, "error": str(exc)}

    return {
        "report": report,
        "learned_rules": rules,
        "presets": PRESETS,
        "quick_reasons": QUICK_REASONS,
        "models": models,
        "corpus": {
            "paper_count": len(papers) if isinstance(papers, list) else 0,
            "target_genes": sorted(targets) if isinstance(targets, dict) else [],
        },
    }


@app.post("/api/discover")
def discover(req: DiscoverRequest) -> Dict[str, Any]:
    """Run Scout (extraction) -> Synthesizer (ranked combinations) over the corpus."""
    sources: Dict[str, str] = {"papers": "cache", "targets": "cache"}

    if req.fetch_fresh:
        try:
            papers = PubMedClient().fetch_and_cache(
                req.pubmed_query or req.query, max_results=req.max_papers
            )
            sources["papers"] = "pubmed-live"
        except Exception as exc:  # noqa: BLE001 - fall back to the cached corpus
            papers = _read_json(PAPERS_FILE, [])
            sources["papers"] = f"cache (PubMed fetch failed: {exc})"

        if req.genes:
            try:
                targets_db = OpenTargetsClient().fetch_and_cache_targets(req.genes)
                sources["targets"] = "opentargets-live"
            except Exception as exc:  # noqa: BLE001
                targets_db = _read_json(TARGETS_FILE, {})
                sources["targets"] = f"cache (OpenTargets fetch failed: {exc})"
        else:
            targets_db = _read_json(TARGETS_FILE, {})
    else:
        papers = _read_json(PAPERS_FILE, [])
        targets_db = _read_json(TARGETS_FILE, {})

    if not papers:
        raise HTTPException(status_code=400, detail="No PubMed abstracts available to analyze.")
    if not targets_db:
        raise HTTPException(status_code=400, detail="No OpenTargets profiles available to analyze.")

    if req.genes:
        subset = {g: targets_db[g] for g in req.genes if g in targets_db}
        if subset:
            targets_db = subset

    learned_rules = _read_json(MEMORY_FILE, [])

    try:
        graph = build_synthloop_graph()
        result = graph.invoke(
            {
                "query": req.query,
                "papers": papers,
                "targets_db": targets_db,
                "learned_rules": learned_rules,
                "extracted_triples": [],
                "final_report": {},
            }
        )
    except Exception as exc:  # noqa: BLE001 - surface agent failures to the UI
        raise HTTPException(status_code=502, detail=f"Agent pipeline failed: {exc}") from exc

    report = result.get("final_report", {})
    REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "report": report,
        "extracted_triples": result.get("extracted_triples", []),
        "learned_rules": learned_rules,
        "sources": sources,
        "corpus": {
            "paper_count": len(papers),
            "target_genes": sorted(targets_db),
        },
    }


@app.post("/api/feedback")
def feedback(req: FeedbackRequest) -> Dict[str, Any]:
    """Reflection Agent: turn lab feedback into a persistent heuristic rule."""
    outcome = req.outcome.strip().upper()
    if outcome not in {"VALIDATED", "REJECTED"}:
        raise HTTPException(status_code=400, detail="outcome must be VALIDATED or REJECTED")

    memory = ContinuousLearningMemory()
    try:
        rule = memory.record_experiment_feedback(
            primary_drug=req.primary_drug,
            partner_drug=req.partner_drug,
            target_gene=req.target_gene,
            outcome=outcome,
            scientist_notes=req.notes or "No additional notes provided.",
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Reflection agent failed: {exc}") from exc

    return {"rule": rule, "learned_rules": memory.load_rules()}



@app.get("/api/export/markdown")
def export_dossier_markdown():
    exporter = DossierExporter(DATA_DIR)
    md_text = exporter.generate_markdown()
    return Response(
        content=md_text,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="SynthLoop_Scientist_Dossier.md"'}
    )

@app.get("/api/export/pdf")
def export_dossier_pdf():
    exporter = DossierExporter(DATA_DIR)
    pdf_bytes = exporter.generate_pdf_bytes()
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="SynthLoop_Scientist_Dossier.pdf"'}
    )
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
