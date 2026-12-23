import os
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Optional
import requests
from dotenv import load_dotenv

load_dotenv()

# The curated seed corpus. Only pubmed_client's own __main__ regenerates it.
SEED_CORPUS = "kras_g12c_papers.json"


def corpus_filename(
    query: str, min_date: Optional[str] = None, max_date: Optional[str] = None
) -> str:
    """Per-query, per-window cache path under data/corpora/.

    fetch_and_cache() used to default to SEED_CORPUS, and /api/discover called it
    without a filename: any fetch_fresh run on a different query silently
    overwrote the KRAS seed corpus. data/*.json is gitignored, so that loss was
    unrecoverable. Each query now caches under its own slug instead.

    The date window is part of the name too: a retrospective run and an unbounded
    run of the same query are different corpora and must not overwrite each other.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", str(query or "").lower()).strip("-")[:60] or "corpus"
    if min_date or max_date:
        window = f"{min_date or 'open'}--{max_date or 'open'}"
        slug = f"{slug}__{re.sub(r'[^0-9a-z-]+', '', window.lower())}"
    return f"corpora/{slug}.json"


class PubMedClient:
    BASE_HOST = "eutils.ncbi.nlm.nih.gov"
    BASE_URL = f"https://{BASE_HOST}/entrez/eutils"
    ARTICLE_HOST = "pubmed.ncbi.nlm.nih.gov"  # article pages, not the E-utilities API

    def __init__(self, email: Optional[str] = None):
        self.email = email or os.getenv("NCBI_EMAIL", "contact@synthloop.ai")
        self.headers = {"User-Agent": f"SynthLoop/0.1.0 ({self.email})"}
        self.last_cache_path: Optional[str] = None

    def search_pmids(
        self,
        query: str,
        max_results: int = 10,
        min_date: Optional[str] = None,
        max_date: Optional[str] = None,
        date_type: str = "pdat",
    ) -> List[str]:
        """Search PubMed for PMIDs matching a biological resistance query.

        min_date/max_date accept YYYY, YYYY/MM or YYYY/MM/DD and bound the search
        by date_type ('pdat' = publication date). Supplying either one enables the
        range; E-utilities requires both ends, so the other is filled with an open
        bound. This is what makes a retrospective time-split possible: freeze the
        literature at a cutoff and let the pipeline run blind to anything later.
        """
        params = {
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "retmax": max_results,
            "sort": "relevance",
            "email": self.email,
        }
        if min_date or max_date:
            params["datetype"] = date_type
            params["mindate"] = min_date or "1800/01/01"
            params["maxdate"] = max_date or "3000/12/31"

        res = requests.get(
            f"{self.BASE_URL}/esearch.fcgi", params=params, headers=self.headers, timeout=15
        )
        res.raise_for_status()
        return res.json().get("esearchresult", {}).get("idlist", [])

    @staticmethod
    def _publication_date(article) -> Dict[str, str]:
        """Year plus a sortable YYYY-MM where available.

        Not every record carries a structured Year: some give only MedlineDate
        ('2021 Jan-Feb', '2020 Winter'), so fall back to the first 4-digit year
        in it rather than reporting the date as Unknown.
        """
        months = {m: f"{i:02d}" for i, m in enumerate(
            ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
             "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}
        year = article.findtext(".//JournalIssue/PubDate/Year", default="").strip()
        month = article.findtext(".//JournalIssue/PubDate/Month", default="").strip()
        if not year:
            medline = article.findtext(".//JournalIssue/PubDate/MedlineDate", default="")
            found = re.search(r"\b(1[89]\d{2}|20\d{2})\b", medline)
            year = found.group(1) if found else ""
            if not month:
                mon = re.search(r"\b(" + "|".join(months) + r")\b", medline)
                month = mon.group(1) if mon else ""
        mm = months.get(month[:3].title(), "") if month else ""
        if not mm and month.isdigit():
            mm = f"{int(month):02d}"
        return {
            "year": year or "Unknown",
            "pub_date": f"{year}-{mm}" if (year and mm) else (year or ""),
        }

    def fetch_abstracts(self, pmids: List[str]) -> List[Dict[str, str]]:
        """Fetch full titles, abstracts, and metadata for a list of PMIDs."""
        if not pmids:
            return []

        params = {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml", "email": self.email}
        res = requests.get(
            f"{self.BASE_URL}/efetch.fcgi", params=params, headers=self.headers, timeout=20
        )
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

            if abstract_parts:
                dates = self._publication_date(article)
                articles.append({
                    "pmid": pmid,
                    "title": title.strip(),
                    "abstract": "\n".join(abstract_parts),
                    "journal": article.findtext(".//Journal/Title", default=""),
                    "year": dates["year"],
                    "pub_date": dates["pub_date"],
                    "url": f"https://{self.ARTICLE_HOST}/{pmid}/",
                })

        return articles

    def fetch_and_cache(
        self,
        query: str,
        max_results: int = 10,
        filename: Optional[str] = None,
        min_date: Optional[str] = None,
        max_date: Optional[str] = None,
        date_type: str = "pdat",
    ) -> List[Dict[str, str]]:
        """Search, fetch abstracts, and cache under data/corpora/<query-slug>.json.

        Pass filename explicitly only to write a named corpus (the seed corpus).
        """
        pmids = self.search_pmids(
            query, max_results=max_results,
            min_date=min_date, max_date=max_date, date_type=date_type,
        )
        time.sleep(0.4)
        articles = self.fetch_abstracts(pmids)

        data_dir = Path(__file__).resolve().parents[3] / "data"
        out_path = data_dir / (filename or corpus_filename(query, min_date, max_date))
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(articles, f, indent=2, ensure_ascii=False)

        self.last_cache_path = str(out_path.relative_to(data_dir)).replace("\\", "/")
        return articles


if __name__ == "__main__":
    client = PubMedClient()
    # Explicit filename: this entry point exists to regenerate the seed corpus.
    papers = client.fetch_and_cache(
        "KRAS G12C resistance bypass pathway", max_results=8, filename=SEED_CORPUS
    )
    print(f"[OK] Cached {len(papers)} PubMed abstracts to data/{SEED_CORPUS}")
    if papers:
        print(f"     Sample: [{papers[0]['pmid']}] {papers[0]['title'][:85]}...")
