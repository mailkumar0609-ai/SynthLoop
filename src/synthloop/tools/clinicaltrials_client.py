from typing import Dict, Any, List
import requests

class ClinicalTrialsClient:
    BASE_HOST = "clinicaltrials.gov"
    BASE_URL = f"https://{BASE_HOST}/api/v2/studies"

    def __init__(self):
        self.headers = {"User-Agent": "SynthLoop/0.1.0 (contact@synthloop.ai)"}

    def check_combination_trials(self, primary_drug: str, partner_drug: str, max_results: int = 5) -> Dict[str, Any]:
        """Query ClinicalTrials.gov v2 API for active or completed trials combining both drugs."""
        query = f"{primary_drug} AND {partner_drug}"
        params = {
            "query.intr": query,
            "pageSize": max_results,
            "format": "json"
        }
        try:
            res = requests.get(self.BASE_URL, params=params, headers=self.headers, timeout=12)
            res.raise_for_status()
            data = res.json()
            studies = data.get("studies", [])

            parsed_trials: List[Dict[str, str]] = []
            for s in studies:
                proto = s.get("protocolSection", {})
                id_mod = proto.get("identificationModule", {})
                status_mod = proto.get("statusModule", {})
                design_mod = proto.get("designModule", {})
                phases = design_mod.get("phases", [])

                parsed_trials.append({
                    "nct_id": id_mod.get("nctId", ""),
                    "title": id_mod.get("briefTitle", ""),
                    "status": status_mod.get("overallStatus", "UNKNOWN"),
                    "phase": ", ".join(phases) if phases else "N/A",
                    "url": f"https://{self.BASE_HOST}/study/{id_mod.get('nctId', '')}"
                })

            total_found = len(parsed_trials)
            if total_found == 0:
                novelty_label = "NOVEL WHITE-SPACE (0 Registered Trials)"
            elif any("PHASE3" in t["phase"].replace(" ", "").upper() for t in parsed_trials):
                novelty_label = f"CROWDED / LATE-STAGE ({total_found}+ Trials)"
            else:
                novelty_label = f"EARLY CLINICAL VALIDATION ({total_found} Trials)"

            return {
                "pair": f"{primary_drug} + {partner_drug}",
                "trial_count": total_found,
                "novelty_status": novelty_label,
                "trials": parsed_trials
            }
        except Exception as e:
            return {
                "pair": f"{primary_drug} + {partner_drug}",
                "trial_count": -1,
                "novelty_status": "Trial lookup unavailable",
                "error": str(e),
                "trials": []
            }

if __name__ == "__main__":
    ct = ClinicalTrialsClient()
    print(ct.check_combination_trials("Adagrasib", "Tepotinib"))
    print(ct.check_combination_trials("Sotorasib", "Batoprotafib"))