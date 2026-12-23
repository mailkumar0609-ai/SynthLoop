"""Graph memory for SynthLoop, backed by Neo4j (AuraDB or a local instance).

The JSON files under data/ remain authoritative: the synthesis loop reads and
writes them exactly as before, so an unreachable graph never breaks a run. This
module projects that state into a graph so the relationships between drugs,
targets, pathways and learned heuristics can be traversed across sessions —
questions a flat rule list cannot answer, such as "what have we already learned
about anything in this drug's pathway neighbourhood?".

Schema
    (:Drug {name, chembl_id, drug_type, max_stage})
    (:Target {gene_symbol, ensembl_id, approved_name})
    (:Pathway {pathway_id, name, category})
    (:HeuristicRule {rule_id, rule_type, weight_adjustment, lesson, ...})
    (:Hypothesis {hypothesis_id, query, rank, confidence_score, ...})
    (:Paper {pmid})

    (:Drug)-[:TARGETS]->(:Target)
    (:Target)-[:PARTICIPATES_IN]->(:Pathway)
    (:HeuristicRule)-[:APPLIES_TO]->(:Target)
    (:HeuristicRule)-[:LEARNED_FROM]->(:Drug)
    (:Hypothesis)-[:PRIMARY_DRUG|PARTNER_DRUG]->(:Drug)
    (:Hypothesis)-[:BYPASSES]->(:Target)
    (:Hypothesis)-[:CITES]->(:Paper)
    (:Hypothesis)-[:ADJUSTED_BY {applied_weight, basis}]->(:HeuristicRule)
"""

import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

CONSTRAINTS = [
    "CREATE CONSTRAINT drug_name IF NOT EXISTS FOR (d:Drug) REQUIRE d.name IS UNIQUE",
    "CREATE CONSTRAINT target_symbol IF NOT EXISTS FOR (t:Target) REQUIRE t.gene_symbol IS UNIQUE",
    "CREATE CONSTRAINT pathway_id IF NOT EXISTS FOR (p:Pathway) REQUIRE p.pathway_id IS UNIQUE",
    "CREATE CONSTRAINT rule_id IF NOT EXISTS FOR (r:HeuristicRule) REQUIRE r.rule_id IS UNIQUE",
    "CREATE CONSTRAINT paper_pmid IF NOT EXISTS FOR (p:Paper) REQUIRE p.pmid IS UNIQUE",
    "CREATE CONSTRAINT hypothesis_id IF NOT EXISTS FOR (h:Hypothesis) REQUIRE h.hypothesis_id IS UNIQUE",
]


def _norm(name: Any) -> str:
    """Drug and gene names arrive in mixed case from different sources; the
    graph keys on a single upper-cased form so nodes do not fork."""
    return str(name or "").strip().upper()


class GraphMemoryUnavailable(RuntimeError):
    """Raised when a caller explicitly requires the graph and it is not there."""


class GraphMemory:
    """Thin projection layer over Neo4j. Every write is best-effort: callers in
    the request path should use sync_* and ignore failures."""

    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        database: Optional[str] = None,
    ):
        self.uri = (uri if uri is not None else os.getenv("NEO4J_URI", "")).strip()
        self.user = (
            user
            if user is not None
            else (os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER") or "")
        ).strip()
        self.password = password if password is not None else os.getenv("NEO4J_PASSWORD", "")
        self.database = (
            database if database is not None else os.getenv("NEO4J_DATABASE", "neo4j")
        ).strip() or "neo4j"
        self._driver = None

    # ── connection ────────────────────────────────────────────────────────────

    @property
    def configured(self) -> bool:
        """Whether credentials are present. Says nothing about reachability."""
        return bool(self.uri and self.user and self.password)

    def _get_driver(self):
        if self._driver is not None:
            return self._driver
        if not self.configured:
            raise GraphMemoryUnavailable(
                "NEO4J_URI, NEO4J_USERNAME and NEO4J_PASSWORD must all be set"
            )
        from neo4j import GraphDatabase  # imported lazily so the app starts without it

        self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
        return self._driver

    def verify(self) -> Dict[str, Any]:
        """Connectivity probe for /api/graph/status. Never raises."""
        if not self.configured:
            return {"configured": False, "connected": False, "detail": "credentials not set"}
        try:
            driver = self._get_driver()
            driver.verify_connectivity()
            return {
                "configured": True,
                "connected": True,
                "uri_scheme": self.uri.split("://")[0] if "://" in self.uri else None,
                "database": self.database,
            }
        except Exception as exc:  # noqa: BLE001 - surfaced as status, never fatal
            return {
                "configured": True,
                "connected": False,
                "detail": f"{type(exc).__name__}: {exc}",
            }

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def __enter__(self) -> "GraphMemory":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _run(self, cypher: str, **params) -> List[Dict[str, Any]]:
        driver = self._get_driver()
        with driver.session(database=self.database) as session:
            return [record.data() for record in session.run(cypher, **params)]

    # ── schema ────────────────────────────────────────────────────────────────

    def ensure_schema(self) -> int:
        for statement in CONSTRAINTS:
            self._run(statement)
        return len(CONSTRAINTS)

    # ── payload shaping (pure, unit-testable without a database) ──────────────

    @staticmethod
    def targets_payload(targets_db: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Flatten the OpenTargets cache into rows for a single UNWIND."""
        rows: List[Dict[str, Any]] = []
        for gene, info in (targets_db or {}).items():
            if not isinstance(info, dict) or "error" in info:
                continue
            rows.append({
                "gene_symbol": _norm(info.get("gene_symbol") or gene),
                "ensembl_id": info.get("ensembl_id"),
                "approved_name": info.get("approved_name"),
                "pathways": [
                    {
                        "pathway_id": p.get("id"),
                        "name": p.get("name"),
                        "category": p.get("category"),
                    }
                    for p in info.get("pathways", []) or []
                    if p.get("id")
                ],
                "drugs": [
                    {
                        "name": _norm(d.get("name")),
                        "chembl_id": d.get("chembl_id"),
                        "drug_type": d.get("drug_type"),
                        "max_stage": d.get("max_stage"),
                    }
                    for d in info.get("known_drugs", []) or []
                    if d.get("name")
                ],
            })
        return rows

    @staticmethod
    def rules_payload(rules: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Rows for heuristic rules, including the drugs named in the lab log
        that produced them, so a rule links back to the drugs it came from."""
        rows: List[Dict[str, Any]] = []
        for rule in rules or []:
            rule_id = rule.get("rule_id")
            if not rule_id:
                continue
            source = str(rule.get("source_feedback") or "")
            # source_feedback reads "Adagrasib + Tepotinib (VALIDATED)"
            pair = re.split(r"\s*\+\s*", source.split("(")[0].strip()) if source else []
            rows.append({
                "rule_id": rule_id,
                "rule_type": rule.get("rule_type"),
                "weight_adjustment": float(rule.get("weight_adjustment") or 0.0),
                "lesson": rule.get("condition_and_lesson"),
                "created_at": rule.get("created_at"),
                "source_feedback": rule.get("source_feedback"),
                "gene_symbol": _norm(rule.get("target_gene")),
                "drugs": [_norm(p) for p in pair if p.strip()],
            })
        return rows

    @staticmethod
    def hypotheses_payload(report: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Rows for the ranked hypotheses of one report."""
        query = str((report or {}).get("target_query") or "")
        rows: List[Dict[str, Any]] = []
        for h in (report or {}).get("hypotheses", []) or []:
            primary, partner = _norm(h.get("primary_drug")), _norm(h.get("partner_drug"))
            if not (primary and partner):
                continue
            rows.append({
                # stable across re-runs of the same query, so a re-run updates
                # the hypothesis rather than piling up duplicates
                "hypothesis_id": f"{query}|{primary}+{partner}",
                "query": query,
                "rank": h.get("rank"),
                "confidence_score": h.get("confidence_score"),
                "base_confidence_score": h.get("base_confidence_score"),
                "rationale": h.get("biological_rationale"),
                "novelty_status": h.get("novelty_status"),
                "drug_verification": h.get("drug_verification"),
                "primary_drug": primary,
                "partner_drug": partner,
                "partner_chembl_id": h.get("partner_drug_chembl_id"),
                "gene_symbol": _norm(h.get("target_bypass_gene")),
                "pmids": [str(p) for p in h.get("supporting_pmids", []) or []],
                "adjustments": [
                    {
                        "rule_id": a.get("rule_id"),
                        "applied_weight": float(a.get("applied_weight") or 0.0),
                        "basis": a.get("basis"),
                    }
                    for a in h.get("memory_adjustments", []) or []
                    if a.get("rule_id")
                ],
            })
        return rows

    # ── writes ────────────────────────────────────────────────────────────────

    def sync_targets(self, targets_db: Dict[str, Any]) -> int:
        rows = self.targets_payload(targets_db)
        if not rows:
            return 0
        self._run(
            """
            UNWIND $rows AS row
            MERGE (t:Target {gene_symbol: row.gene_symbol})
              SET t.ensembl_id = row.ensembl_id,
                  t.approved_name = row.approved_name
            WITH t, row
            CALL (t, row) {
              UNWIND row.pathways AS pw
              MERGE (p:Pathway {pathway_id: pw.pathway_id})
                SET p.name = pw.name, p.category = pw.category
              MERGE (t)-[:PARTICIPATES_IN]->(p)
            }
            CALL (t, row) {
              UNWIND row.drugs AS dr
              MERGE (d:Drug {name: dr.name})
                SET d.chembl_id = dr.chembl_id,
                    d.drug_type = dr.drug_type,
                    d.max_stage = dr.max_stage
              MERGE (d)-[:TARGETS]->(t)
            }
            RETURN count(*) AS synced
            """,
            rows=rows,
        )
        return len(rows)

    def sync_rules(self, rules: List[Dict[str, Any]]) -> int:
        rows = self.rules_payload(rules)
        if not rows:
            return 0
        self._run(
            """
            UNWIND $rows AS row
            MERGE (r:HeuristicRule {rule_id: row.rule_id})
              SET r.rule_type = row.rule_type,
                  r.weight_adjustment = row.weight_adjustment,
                  r.lesson = row.lesson,
                  r.created_at = row.created_at,
                  r.source_feedback = row.source_feedback
            WITH r, row
            CALL (r, row) {
              WITH r, row WHERE row.gene_symbol <> ''
              MERGE (t:Target {gene_symbol: row.gene_symbol})
              MERGE (r)-[:APPLIES_TO]->(t)
            }
            CALL (r, row) {
              UNWIND row.drugs AS drug_name
              MERGE (d:Drug {name: drug_name})
              MERGE (r)-[:LEARNED_FROM]->(d)
            }
            RETURN count(*) AS synced
            """,
            rows=rows,
        )
        return len(rows)

    def sync_report(self, report: Dict[str, Any]) -> int:
        rows = self.hypotheses_payload(report)
        if not rows:
            return 0
        self._run(
            """
            UNWIND $rows AS row
            MERGE (h:Hypothesis {hypothesis_id: row.hypothesis_id})
              SET h.query = row.query,
                  h.rank = row.rank,
                  h.confidence_score = row.confidence_score,
                  h.base_confidence_score = row.base_confidence_score,
                  h.rationale = row.rationale,
                  h.novelty_status = row.novelty_status,
                  h.drug_verification = row.drug_verification,
                  h.updated_at = $synced_at
            MERGE (pd:Drug {name: row.primary_drug})
            MERGE (sd:Drug {name: row.partner_drug})
              SET sd.chembl_id = coalesce(row.partner_chembl_id, sd.chembl_id)
            MERGE (h)-[:PRIMARY_DRUG]->(pd)
            MERGE (h)-[:PARTNER_DRUG]->(sd)
            WITH h, row
            CALL (h, row) {
              WITH h, row WHERE row.gene_symbol <> ''
              MERGE (t:Target {gene_symbol: row.gene_symbol})
              MERGE (h)-[:BYPASSES]->(t)
            }
            CALL (h, row) {
              UNWIND row.pmids AS pmid
              MERGE (p:Paper {pmid: pmid})
              MERGE (h)-[:CITES]->(p)
            }
            CALL (h, row) {
              UNWIND row.adjustments AS adj
              MERGE (r:HeuristicRule {rule_id: adj.rule_id})
              MERGE (h)-[rel:ADJUSTED_BY]->(r)
                SET rel.applied_weight = adj.applied_weight,
                    rel.basis = adj.basis
            }
            RETURN count(*) AS synced
            """,
            rows=rows,
            synced_at=datetime.now(timezone.utc).isoformat(),
        )
        return len(rows)

    def sync_all(
        self,
        targets_db: Optional[Dict[str, Any]] = None,
        rules: Optional[List[Dict[str, Any]]] = None,
        report: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, int]:
        """Project the current JSON state into the graph. Order matters: targets
        first so rules and hypotheses attach to existing Target nodes."""
        self.ensure_schema()
        return {
            "targets": self.sync_targets(targets_db or {}),
            "rules": self.sync_rules(rules or []),
            "hypotheses": self.sync_report(report or {}),
        }

    # ── multi-hop reads ───────────────────────────────────────────────────────

    def drug_context(self, drug: str) -> Dict[str, Any]:
        """One drug's immediate neighbourhood: targets, their pathways, and the
        heuristics recorded against those targets."""
        rows = self._run(
            """
            MATCH (d:Drug {name: $drug})-[:TARGETS]->(t:Target)
            OPTIONAL MATCH (t)-[:PARTICIPATES_IN]->(p:Pathway)
            OPTIONAL MATCH (r:HeuristicRule)-[:APPLIES_TO]->(t)
            RETURN t.gene_symbol AS gene,
                   t.approved_name AS approved_name,
                   collect(DISTINCT p.name) AS pathways,
                   collect(DISTINCT {rule_id: r.rule_id,
                                     rule_type: r.rule_type,
                                     weight: r.weight_adjustment,
                                     lesson: r.lesson}) AS rules
            ORDER BY gene
            """,
            drug=_norm(drug),
        )
        for row in rows:
            row["rules"] = [r for r in row.get("rules", []) if r.get("rule_id")]
            row["pathways"] = [p for p in row.get("pathways", []) if p]
        return {"drug": _norm(drug), "targets": rows}

    def rules_via_pathways(self, drug: str, limit: int = 25) -> List[Dict[str, Any]]:
        """The query a flat rule list cannot answer: heuristics learned about
        *other* targets that share a pathway with this drug's own targets.

        Drug -> Target -> Pathway -> Target -> HeuristicRule
        """
        return self._run(
            """
            MATCH (d:Drug {name: $drug})-[:TARGETS]->(t1:Target)
                  -[:PARTICIPATES_IN]->(p:Pathway)
                  <-[:PARTICIPATES_IN]-(t2:Target)
                  <-[:APPLIES_TO]-(r:HeuristicRule)
            WHERE t1 <> t2
            RETURN r.rule_id AS rule_id,
                   r.rule_type AS rule_type,
                   r.weight_adjustment AS weight,
                   r.lesson AS lesson,
                   t1.gene_symbol AS via_target,
                   t2.gene_symbol AS learned_on,
                   collect(DISTINCT p.name)[0..5] AS shared_pathways,
                   count(DISTINCT p) AS pathway_overlap
            ORDER BY pathway_overlap DESC, rule_id
            LIMIT $limit
            """,
            drug=_norm(drug),
            limit=int(limit),
        )

    def stats(self) -> Dict[str, Any]:
        """Node counts by label, plus relationship count."""
        nodes = self._run(
            """
            MATCH (n)
            UNWIND labels(n) AS label
            RETURN label, count(*) AS count
            ORDER BY label
            """
        )
        rels = self._run("MATCH ()-[r]->() RETURN count(r) AS count")
        return {
            "nodes": {row["label"]: row["count"] for row in nodes},
            "relationships": rels[0]["count"] if rels else 0,
        }
