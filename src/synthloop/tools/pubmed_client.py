import os
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Optional
import requests
from dotenv import load_dotenv

load_dotenv()

class PubMedClient:
    BASE_HOST = "eutils.ncbi.nlm.nih.gov"
    BASE_URL = f"https://{BASE_HOST}/entrez/eutils"
    ARTICLE_HOST = "pubmed.ncbi.nlm.nih.gov"  # article pages, not the E-utilities API

    def __init__(self, email: Optional[str] = None):
        self.email = email or os.getenv("NCBI_EMAIL", "contact@synthloop.ai")
        self.headers = {"User-Agent": f"SynthLoop/0.1.0 ({self.email})"}

    def search_pmids(self, query: str, max_results: int = 10) -> List[str]:
        """Search PubMed for PMIDs matching a biological resistance query."""
        url = f"{self.BASE_URL}/esearch.fcgi"
        params = {
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "retmax": max_results,
            "sort": "relevance",
            "email": self.email,
        }
        res = requests.get(url, params=params, headers=self.headers, timeout=15)
        res.raise_for_status()
        return res.json().get("esearchresult", {}).get("idlist", [])

    def fetch_abstracts(self, pmids: List[str]) -> List[Dict[str, str]]:
        """Fetch full titles, abstracts, and metadata for a list of PMIDs."""
        if not pmids:
            return []

        url = f"{self.BASE_URL}/efetch.fcgi"
        params = {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "xml",
            "email": self.email,
        }
        res = requests.get(url, params=params, headers=self.headers, timeout=20)
        res.raise_for_status()

        root = ET.fromstring(res.text)
        articles = []

        for article in root.findall(".//PubmedArticle"):
            pmid = article.findtext(".//MedlineCitation/PMID", default="")
            title_el = article.find(".//ArticleTitle")
            title = "".join(title_el.itertext()) if title_el is not None else ""

            abstract_parts = []
            for ab in article.findall(".//Abstract/AbstractText"):
                label = ab.attrib.get("Label")
                text = "".join(ab.itertext()).strip()
                if text:
                    abstract_parts.append(f"{label}: {text}" if label else text)

            journal = article.findtext(".//Journal/Title", default="")
            pub_year = article.findtext(".//JournalIssue/PubDate/Year", default="Unknown")

            if abstract_parts:
                articles.append({
                    "pmid": pmid,
                    "title": title.strip(),
                    "abstract": "\n".join(abstract_parts),
                    "journal": journal,
                    "year": pub_year,
                    "url": f"https://{self.ARTICLE_HOST}/{pmid}/"
                })

        return articles

    def fetch_and_cache(self, query: str, max_results: int = 10, filename: str = "kras_g12c_papers.json") -> List[Dict[str, str]]:
        """Search, fetch abstracts, and save locally to data/ for agent ingestion."""
        pmids = self.search_pmids(query, max_results=max_results)
        time.sleep(0.4)
        articles = self.fetch_abstracts(pmids)

        data_dir = Path(__file__).resolve().parents[3] / "data"
        data_dir.mkdir(exist_ok=True)
        out_path = data_dir / filename

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(articles, f, indent=2, ensure_ascii=False)

        return articles

if __name__ == "__main__":
    client = PubMedClient()
    papers = client.fetch_and_cache("KRAS G12C resistance bypass pathway", max_results=8)
    print(f"[OK] Cached {len(papers)} PubMed abstracts to data/kras_g12c_papers.json")
    if papers:
        print(f"     Sample: [{papers[0]['pmid']}] {papers[0]['title'][:85]}...")