import os
import sys
from pathlib import Path
import requests
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import synthloop

load_dotenv()

def verify_synthloop_environment():
    print(f"Initializing {os.getenv('APP_NAME', 'SynthLoop')} environment check...")
    headers = {"User-Agent": "SynthLoop/0.1.0 (contact@synthloop.ai)"}

    # 1. Test PubMed E-utilities API
    pubmed_host = "eutils.ncbi.nlm.nih.gov"
    pubmed_url = f"https://{pubmed_host}/entrez/eutils/esearch.fcgi"
    params = {
        "db": "pubmed",
        "term": "KRAS G12C resistance",
        "retmode": "json",
        "retmax": 3
    }
    res_pm = requests.get(pubmed_url, params=params, headers=headers, timeout=10)
    res_pm.raise_for_status()
    pmids = res_pm.json().get("esearchresult", {}).get("idlist", [])
    print(f"[OK] PubMed connected. Sample KRAS G12C PMIDs: {pmids}")

    # 2. Test OpenTargets Platform GraphQL API
    ot_host = "api.platform.opentargets.org"
    ot_url = f"https://{ot_host}/api/v4/graphql"
    query = """
    query {
      target(ensemblId: "ENSG00000133703") {
        id
        approvedSymbol
      }
    }
    """
    res_ot = requests.post(ot_url, json={"query": query}, headers=headers, timeout=10)
    res_ot.raise_for_status()
    target_symbol = res_ot.json()["data"]["target"]["approvedSymbol"]
    print(f"[OK] OpenTargets connected. Verified Gene Symbol: {target_symbol}")

if __name__ == "__main__":
    verify_synthloop_environment()