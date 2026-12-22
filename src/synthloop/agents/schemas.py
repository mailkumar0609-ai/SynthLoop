from typing import List, Optional
from pydantic import BaseModel, Field

class ResistanceTriple(BaseModel):
    primary_drug: str = Field(..., description="Targeted therapy failing due to resistance (e.g., Sotorasib, Adagrasib)")
    bypass_gene: str = Field(..., description="Official HGNC gene symbol driving resistance (e.g., MET, EGFR, PTPN11)")
    mechanism: str = Field(..., description="Brief biological mechanism (e.g., MET amplification, RTK feedback reactivation)")
    pmid: str = Field(..., description="Exact PubMed ID from the source abstract")

class ScoutExtractionResult(BaseModel):
    triples: List[ResistanceTriple] = Field(default_factory=list)

class CombinationHypothesis(BaseModel):
    rank: int
    primary_drug: str
    partner_drug: str = Field(..., description="Verified clinical drug from OpenTargets data targeting the bypass gene")
    target_bypass_gene: str
    biological_rationale: str = Field(..., description="Step-by-step mechanistic rationale citing PMIDs")
    supporting_pmids: List[str]
    confidence_score: float = Field(..., ge=0.0, le=1.0)

class HypothesisReport(BaseModel):
    target_query: str
    hypotheses: List[CombinationHypothesis]