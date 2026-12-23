from datetime import date
from typing import Dict, Any, List, Optional
import requests


def parse_registry_date(value: Any) -> Optional[date]:
    """ClinicalTrials.gov dates come as YYYY, YYYY-MM or YYYY-MM-DD.

    Missing components are filled with the first of the period, so '2021-03' is
    treated as starting 2021-03-01. That places a trial at the earliest point in
    its window, which for retrospective scoring is the conservative direction: it
    makes a trial less likely to count as "after the cutoff", so hits are
    undercounted rather than inflated.
    """
    parts = str(value or "").strip().split("-")
    if not parts or not parts[0].isdigit():
        return None
    try:
        year = int(parts[0])
        month = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
        day = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 1
        return date(year, month, day)
    except ValueError:
        return None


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

    def _request(self, primary_drug: str, partner_drug: str, page_size: int) -> Dict[str, Any]:
        res = requests.get(
            self.BASE_URL,
            params={
                "query.intr": f"{primary_drug} AND {partner_drug}",
                "pageSize": max(1, min(page_size, 1000)),
                "countTotal": "true",
                "format": "json",
            },
            headers=self.headers,
            timeout=30,
        )
        res.raise_for_status()
        return res.json()

    @classmethod
    def parse_payload(
        cls, data: Dict[str, Any], primary_drug: str, partner_drug: str
    ) -> Dict[str, Any]:
        """Shape one API response. Pure, so it can be tested without the network."""
        parsed_trials: List[Dict[str, str]] = []
        for s in data.get("studies", []):
            proto = s.get("protocolSection", {})
            id_mod = proto.get("identificationModule", {})
            status_mod = proto.get("statusModule", {})
            phases = proto.get("designModule", {}).get("phases", [])
            nct_id = id_mod.get("nctId", "")

            parsed_trials.append({
                "nct_id": nct_id,
                "title": id_mod.get("briefTitle", ""),
                "status": status_mod.get("overallStatus", "UNKNOWN"),
                "phase": ", ".join(phases) if phases else "N/A",
                "start_date": status_mod.get("startDateStruct", {}).get("date", ""),
                "first_posted": status_mod.get("studyFirstPostInfo", {}).get("date", ""),
                "url": f"https://{cls.BASE_HOST}/study/{nct_id}",
            })

        # Fall back to the page length only if countTotal is absent.
        total = data.get("totalCount")
        if not isinstance(total, int):
            total = len(parsed_trials)

        return {
            "pair": f"{primary_drug} + {partner_drug}",
            "trial_count": total,
            "trials_sampled": len(parsed_trials),
            "novelty_status": cls.classify(total, parsed_trials),
            "trials": parsed_trials,
        }

    def check_combination_trials(
        self, primary_drug: str, partner_drug: str, max_results: int = 5
    ) -> Dict[str, Any]:
        """Trials combining both drugs, for display in the dossier and UI.

        max_results bounds the sample shown; countTotal gives the real number
        behind it. Errors are reported as data so one bad lookup cannot fail a
        whole discovery run.
        """
        try:
            payload = self._request(primary_drug, partner_drug, max_results)
            return self.parse_payload(payload, primary_drug, partner_drug)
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

    def combination_trials(
        self, primary_drug: str, partner_drug: str, page_size: int = 50
    ) -> Dict[str, Any]:
        """Every registered trial for a pair, for retrospective scoring.

        Deliberately raises instead of swallowing errors: a validation run must
        never score a failed lookup as "no trials found", which would be recorded
        as a correct novelty prediction.
        """
        payload = self._request(primary_drug, partner_drug, page_size)
        return self.parse_payload(payload, primary_drug, partner_drug)


if __name__ == "__main__":
    ct = ClinicalTrialsClient()
    for pair in [("Adagrasib", "Tepotinib"), ("Osimertinib", "Savolitinib")]:
        r = ct.check_combination_trials(*pair)
        print(f"{r['pair']}: total={r['trial_count']} sampled={r['trials_sampled']} -> {r['novelty_status']}")
