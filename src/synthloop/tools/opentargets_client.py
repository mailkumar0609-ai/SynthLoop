import json
from pathlib import Path
from typing import Dict, Any, Optional
import requests

class OpenTargetsClient:
    BASE_HOST = "api.platform.opentargets.org"
    BASE_URL = f"https://{BASE_HOST}/api/v4/graphql"

    def __init__(self):
        self.headers = {
            "Content-Type": "application/json",
            "User-Agent": "SynthLoop/0.1.0 (contact@synthloop.ai)"
        }

    def search_target_id(self, gene_symbol: str) -> Optional[str]:
        """Resolve a human gene symbol (e.g., 'MET' or 'EGFR') to its Ensembl ID."""
        query = """
        query SearchTarget($queryString: String!) {
          search(queryString: $queryString, entityNames: ["target"], page: {index: 0, size: 1}) {
            hits {
              id
              name
              entity
            }
          }
        }
        """
        res = requests.post(
            self.BASE_URL,
            json={"query": query, "variables": {"queryString": gene_symbol}},
            headers=self.headers,
            timeout=15
        )
        res.raise_for_status()
        hits = res.json().get("data", {}).get("search", {}).get("hits", [])
        return hits[0]["id"] if hits else None

    def get_target_drugs_and_pathways(self, gene_symbol: str) -> Dict[str, Any]:
        """Fetch Reactome pathways, tractability, DepMap CRISPR essentiality, and clinical drugs."""
        ensembl_id = self.search_target_id(gene_symbol)
        if not ensembl_id:
            return {"gene_symbol": gene_symbol, "error": "Target not found"}

        query = """
        query TargetDetails($ensemblId: String!) {
          target(ensemblId: $ensemblId) {
            id
            approvedSymbol
            approvedName
            pathways {
              pathwayId
              pathway
              topLevelTerm
            }
            tractability {
              label
              modality
              value
            }
            depMapEssentiality {
              tissueId
              tissueName
              screens {
                depmapId
                cellLineName
                geneEffect
              }
            }
            drugAndClinicalCandidates {
              rows {
                drug {
                  id
                  name
                  drugType
                  maximumClinicalStage
                }
              }
            }
          }
        }
        """
        res = requests.post(
            self.BASE_URL,
            json={"query": query, "variables": {"ensemblId": ensembl_id}},
            headers=self.headers,
            timeout=20
        )
        if res.status_code != 200:
            raise RuntimeError(f"GraphQL Error {res.status_code}: {res.text}")

        target_data = res.json().get("data", {}).get("target", {})

        seen_drugs = {}
        for row in target_data.get("drugAndClinicalCandidates", {}).get("rows", []):
            drug = row.get("drug", {})
            d_name = drug.get("name")
            if d_name and d_name not in seen_drugs:
                seen_drugs[d_name] = {
                    "chembl_id": drug.get("id"),
                    "name": d_name,
                    "drug_type": drug.get("drugType"),
                    "max_stage": drug.get("maximumClinicalStage")
                }

        # Summarize DepMap CRISPR gene effect scores (Chronos < -0.5 indicates strong essentiality)
        all_effects = []
        top_tissues = []
        for tissue in target_data.get("depMapEssentiality", []) or []:
            screens = tissue.get("screens", []) or []
            scores = [s["geneEffect"] for s in screens if s.get("geneEffect") is not None]
            if scores:
                min_score = min(scores)
                all_effects.extend(scores)
                top_tissues.append({"tissue": tissue.get("tissueName"), "min_gene_effect": round(min_score, 3)})

        top_tissues.sort(key=lambda x: x["min_gene_effect"])
        strongest_effect = round(min(all_effects), 3) if all_effects else None
        depmap_summary = {
            "strongest_gene_effect": strongest_effect,
            "is_strongly_essential": bool(strongest_effect is not None and strongest_effect <= -0.5),
            "most_sensitive_tissues": top_tissues[:3]
        }

        pathways = [
            {"id": p["pathwayId"], "name": p["pathway"], "category": p["topLevelTerm"]}
            for p in target_data.get("pathways", [])[:10]
        ]

        tractability = [
            {"label": t["label"], "modality": t["modality"]}
            for t in target_data.get("tractability", []) if t.get("value") is True
        ]

        return {
            "ensembl_id": target_data.get("id"),
            "gene_symbol": target_data.get("approvedSymbol"),
            "approved_name": target_data.get("approvedName"),
            "depmap_crispr": depmap_summary,
            "tractability": tractability,
            "pathways": pathways,
            "known_drugs": list(seen_drugs.values())
        }

    def fetch_and_cache_targets(self, gene_symbols: list[str], filename: str = "bypass_targets.json") -> Dict[str, Any]:
        results = {}
        for symbol in gene_symbols:
            results[symbol] = self.get_target_drugs_and_pathways(symbol)

        data_dir = Path(__file__).resolve().parents[3] / "data"
        data_dir.mkdir(exist_ok=True)
        out_path = data_dir / filename

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        return results

if __name__ == "__main__":
    ot = OpenTargetsClient()
    profiles = ot.fetch_and_cache_targets(["KRAS", "MET", "EGFR", "PTPN11"])
    for sym, info in profiles.items():
        dm = info.get("depmap_crispr", {})
        print(f"[OK] {sym}: DepMap Chronos={dm.get('strongest_gene_effect')} (Essential={dm.get('is_strongly_essential')})")