from typing import Dict, Any, List
import requests


class ClinicalTrialsClient:
    BASE_HOST = "clinicaltrials.gov"
    BASE_URL = f"https://{BASE_HOST}/api/v2/studies"

    def __init__(self):
        self.headers = {"User-Agent": "SynthLoop/0.1.0 (contact@synthloop.ai)"}

    @staticmethod
    def classify(total: int, sampled_trials: List[Dict[str, str]]) -> str:
        """Novelty label from the true total, not the page size.

        trial_count used to be len(parsed_trials), which is bounded by pageSize:
        a pair with 12 registered trials reported 5, so 'CROWDED (5+ Trials)' was
        the ceiling the label could ever express and a crowded combination looked
        the same as a lightly explored one. The count now comes from the API's
        totalCount; phase is still judged from the sampled page, which is why the
        late-stage label says 'phase 3 in sample'.
        """
        if total == 0:
            return "NOVEL WHITE-SPACE (0 registered trials)"
        plural = "trial" if total == 1 else "trials"
        if any("PHASE3" in t["phase"].replace(" ", "").upper() for t in sampled_trials):
            return f"CROWDED / LATE-STAGE ({total} {plural}, phase 3 in sample)"
        return f"EARLY CLINICAL VALIDATION ({total} {plural})"

    def check_combination_trials(
        self, primary_drug: str, partner_drug: str, max_results: int = 5
    ) -> Dict[str, Any]:
        """Query ClinicalTrials.gov v2 for trials combining both drugs.

        max_results bounds the sample returned for display; countTotal gives the
        real number behind it.
        """
        params = {
            "query.intr": f"{primary_drug} AND {partner_drug}",
            "pageSize": max_results,
            "countTotal": "true",
            "format": "json",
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
                phases = proto.get("designModule", {}).get("phases", [])
                nct_id = id_mod.get("nctId", "")

                parsed_trials.append({
                    "nct_id": nct_id,
                    "title": id_mod.get("briefTitle", ""),
                    "status": proto.get("statusModule", {}).get("overallStatus", "UNKNOWN"),
                    "phase": ", ".join(phases) if phases else "N/A",
                    "url": f"https://{self.BASE_HOST}/study/{nct_id}",
                })

            # Fall back to the page length only if countTotal is absent.
            total = data.get("totalCount")
            if not isinstance(total, int):
                total = len(parsed_trials)

            return {
                "pair": f"{primary_drug} + {partner_drug}",
                "trial_count": total,
                "trials_sampled": len(parsed_trials),
                "novelty_status": self.classify(total, parsed_trials),
                "trials": parsed_trials,
            }
        except Exception as e:
            # trial_count -1 marks "not known", distinct from a genuine zero.
            return {
                "pair": f"{primary_drug} + {partner_drug}",
                "trial_count": -1,
                "trials_sampled": 0,
                "novelty_status": "Trial lookup unavailable",
                "error": str(e),
                "trials": [],
            }


if __name__ == "__main__":
    ct = ClinicalTrialsClient()
    for pair in [("Adagrasib", "Tepotinib"), ("Osimertinib", "Savolitinib")]:
        r = ct.check_combination_trials(*pair)
        print(f"{r['pair']}: total={r['trial_count']} sampled={r['trials_sampled']} -> {r['novelty_status']}")
