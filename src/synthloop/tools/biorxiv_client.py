import json
from pathlib import Path
from typing import List, Dict
import requests

class BioRxivClient:
    BASE_HOST = "www.ebi.ac.uk"
    BASE_URL = f"https://{BASE_HOST}/europepmc/webservices/rest/search"

    def __init__(self):
        self.headers = {"User-Agent": "SynthLoop/0.1.0 (contact@synthloop.ai)"}

    def fetch_recent_preprints(self, query: str, max_results: int = 5) -> List[Dict[str, str]]:
        """Query Europe PMC for recent bioRxiv/medRxiv preprints matching a resistance query."""
        params = {
            "query": f"({query}) AND (SRC:PPR)",
            "resultType": "core",
            "format": "json",
            "pageSize": max_results,
            "sort": "P_PDATE_D desc"
        }
        try:
            res = requests.get(self.BASE_URL, params=params, headers=self.headers, timeout=15)
            res.raise_for_status()
            results = res.json().get("resultList", {}).get("result", [])

            preprints = []
            for item in results:
                abstract = (item.get("abstractText") or "").strip()
                if not abstract:
                    continue
                ppr_id = str(item.get("id") or item.get("doi") or "")
                doi = item.get("doi", "")
                preprints.append({
                    "pmid": f"PPR:{ppr_id}",
                    "title": f"[PREPRINT] {(item.get('title') or '').strip()}",
                    "abstract": abstract,
                    "journal": item.get("bookOrReportDetails", {}).get("publisher", "bioRxiv / Preprint"),
                    "year": str(item.get("pubYear", "2026")),
                    # Both templates need their separator: doi.org<doi> and
                    # europepmc.org<id> do not resolve.
                    "url": f"https://doi.org/{doi}" if doi else f"https://europepmc.org/article/PPR/{ppr_id}"
                })
            return preprints
        except Exception as e:
            print(f"[WARN] bioRxiv preprint lookup skipped ({e})")
            return []

if __name__ == "__main__":
    bx = BioRxivClient()
    papers = bx.fetch_recent_preprints("KRAS G12C resistance", max_results=4)
    print(f"[OK] Fetched {len(papers)} recent bioRxiv/preprint abstracts.")
    for p in papers:
        print(f"     [{p['pmid']}] ({p['year']}) {p['title'][:85]}...")