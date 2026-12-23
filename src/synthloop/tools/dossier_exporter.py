import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable

PUBMED_ARTICLE = "https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
EUROPEPMC_PREPRINT = "https://europepmc.org/article/PPR/{ppr_id}"


def citation_link(identifier: Any) -> str:
    """Markdown link for one citation.

    Preprints arrive from the bioRxiv client as 'PPR:PPR123456' and everything
    else is a PubMed ID. Both link templates carry their path separators: the
    previous inline version built europepmc.org<id> and nih.gov/<pmid>, neither
    of which resolves.
    """
    ident = str(identifier).strip()
    if ident.upper().startswith("PPR:"):
        ppr_id = ident[4:].strip()
        return f"[{ppr_id}]({EUROPEPMC_PREPRINT.format(ppr_id=ppr_id)})"
    return f"[PMID:{ident}]({PUBMED_ARTICLE.format(pmid=ident)})"


class DossierExporter:
    def __init__(self, data_dir: Path | None = None):
        self.data_dir = data_dir or (Path(__file__).resolve().parents[3] / "data")

    def _load_payload(self) -> Dict[str, Any]:
        hyp_file = self.data_dir / "combination_hypotheses.json"
        rules_file = self.data_dir / "heuristic_memory.json"
        targets_file = self.data_dir / "bypass_targets.json"

        report = json.loads(hyp_file.read_text(encoding="utf-8")) if hyp_file.exists() else {}
        rules = json.loads(rules_file.read_text(encoding="utf-8")) if rules_file.exists() else []
        targets = json.loads(targets_file.read_text(encoding="utf-8")) if targets_file.exists() else {}

        return {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "query": report.get("target_query", "Oncology Acquired Drug Resistance"),
            "hypotheses": report.get("hypotheses", []),
            "rules": rules,
            "targets": targets,
        }

    @staticmethod
    def _drug_identity(hypothesis: Dict[str, Any]) -> str:
        """Where the partner drug sits in the verified OpenTargets list. Reports
        predating the pinning node carry no verification, so this is optional."""
        status = hypothesis.get("drug_verification")
        if not status:
            return ""
        if status == "UNVERIFIED":
            return "not found in the verified OpenTargets drug list"

        text = "verified in OpenTargets"
        proposed = hypothesis.get("partner_drug_proposed")
        if status == "CORRECTED" and proposed:
            text = f'corrected from "{proposed}", {text}'
        chembl = hypothesis.get("partner_drug_chembl_id")
        return f"{text} ({chembl})" if chembl else text

    @staticmethod
    def _provenance(hypothesis: Dict[str, Any]) -> Dict[str, Any]:
        """How a confidence score was reached: the synthesizer's own value and
        the learned rules the rescoring node then applied to it. Older reports
        predate the rescoring node and carry neither, so both are optional."""
        score = hypothesis.get("confidence_score")
        base = hypothesis.get("base_confidence_score")
        applied = hypothesis.get("memory_adjustments") or []
        detail = "; ".join(
            f"{a.get('rule_id', 'unknown rule')} "
            f"{float(a.get('applied_weight') or 0):+g} ({a.get('basis', 'n/a')})"
            for a in applied
        )
        return {
            "score": score,
            "base": base,
            "moved": base is not None and bool(applied) and base != score,
            "detail": detail,
        }

    def generate_markdown(self) -> str:
        """Render a structured, citation-backed Markdown Scientist Dossier."""
        data = self._load_payload()
        lines: List[str] = [
            f"# SynthLoop Target & Combination Dossier",
            f"**Query:** {data['query']}  ",
            f"**Generated:** {data['generated_at']}  ",
            f"**Active Continuous-Learning Rules Applied:** {len(data['rules'])}",
            "",
            "---",
            "",
            "## 1. Ranked Combination Therapy Hypotheses",
            ""
        ]

        if not data["hypotheses"]:
            lines.append("_No hypotheses generated yet. Run the synthesis loop first._\n")
        else:
            for h in data["hypotheses"]:
                pmids = ", ".join(
                    citation_link(p) for p in h.get("supporting_pmids", [])
                ) or "N/A"
                novelty = h.get("novelty_status", "Not checked")
                prov = self._provenance(h)
                confidence = f"- **Confidence Score:** `{prov['score']}`"
                if prov["moved"]:
                    confidence += (
                        f" — raised from `{prov['base']}`"
                        if prov["score"] > prov["base"]
                        else f" — lowered from `{prov['base']}`"
                    ) + " by continuous-learning memory"
                lines.extend([
                    f"### #{h['rank']}: {h['primary_drug']} + {h['partner_drug']}",
                    f"- **Bypass Target Gene:** `{h['target_bypass_gene']}`",
                    confidence,
                ])
                identity = self._drug_identity(h)
                if identity:
                    lines.append(f"- **Partner Drug:** {h['partner_drug']} — {identity}")
                if prov["detail"]:
                    lines.append(f"- **Memory Adjustment:** {prov['detail']}")
                lines.extend([
                    f"- **ClinicalTrials.gov Status:** {novelty}",
                    f"- **Literature Evidence:** {pmids}",
                    f"- **Mechanistic Rationale:** {h['biological_rationale']}",
                    ""
                ])
                trials = h.get("clinical_trials", [])
                if trials:
                    lines.append("**Registered Combination Trials:**")
                    for t in trials:
                        lines.append(f"  - [{t['nct_id']}]({t['url']}) — {t['title']} ({t['phase']}, {t['status']})")
                    lines.append("")

        lines.extend([
            "---",
            "",
            "## 2. Continuous Learning Heuristic Memory Applied",
            ""
        ])
        if not data["rules"]:
            lines.append("_No experimental feedback rules recorded yet._\n")
        else:
            for r in data["rules"]:
                lines.append(
                    f"- **{r['rule_id']} [{r['rule_type']} | Weight {r['weight_adjustment']:+g}] ({r['target_gene']}):** "
                    f"{r['condition_and_lesson']} _(Source: {r.get('source_feedback', 'Lab Log')})_"
                )
            lines.append("")

        lines.extend([
            "---",
            "",
            "## 3. Verified OpenTargets Target & Drug Reference",
            ""
        ])
        for sym, info in data["targets"].items():
            if "error" in info:
                continue
            drug_names = ", ".join([d["name"] for d in info.get("known_drugs", [])[:8]]) or "None listed"
            lines.append(f"- **{sym}** (`{info.get('ensembl_id', '')}` — {info.get('approved_name', '')}): Top clinical agents include _{drug_names}_.")

        return "\n".join(lines)

    def generate_pdf_bytes(self) -> bytes:
        """Render a clean, formatted PDF Scientist Dossier in memory."""
        data = self._load_payload()
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=LETTER,
            rightMargin=45,
            leftMargin=45,
            topMargin=45,
            bottomMargin=45
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "SynthTitle",
            parent=styles["Heading1"],
            fontSize=18,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=6
        )
        h2_style = ParagraphStyle(
            "SynthH2",
            parent=styles["Heading2"],
            fontSize=13,
            textColor=colors.HexColor("#0369a1"),
            spaceBefore=12,
            spaceAfter=6
        )
        body_style = ParagraphStyle(
            "SynthBody",
            parent=styles["BodyText"],
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#1e293b")
        )
        meta_style = ParagraphStyle(
            "SynthMeta",
            parent=styles["BodyText"],
            fontSize=8.5,
            textColor=colors.HexColor("#475569")
        )

        story = [
            Paragraph("SynthLoop — Oncology Combination &amp; Resistance Dossier", title_style),
            Paragraph(
                f"<b>Query:</b> {data['query']} &nbsp;|&nbsp; "
                f"<b>Generated:</b> {data['generated_at']} &nbsp;|&nbsp; "
                f"<b>Active Rules:</b> {len(data['rules'])}",
                meta_style
            ),
            Spacer(1, 10),
            HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1")),
            Paragraph("1. Ranked Combination Therapy Hypotheses", h2_style),
        ]

        if not data["hypotheses"]:
            story.append(Paragraph("No hypotheses generated yet. Run the synthesis loop first.", body_style))
        else:
            for h in data["hypotheses"]:
                pmids = ", ".join(h.get("supporting_pmids", [])) or "N/A"
                novelty = h.get("novelty_status", "Not checked")
                prov = self._provenance(h)
                # The arrow stays ASCII: the built-in Type 1 fonts are WinAnsi
                # encoded and have no glyph for U+2192.
                confidence = (
                    f"{prov['base']} -&gt; {prov['score']}" if prov["moved"] else f"{prov['score']}"
                )
                header_text = (
                    f"<b>#{h['rank']}: {h['primary_drug']} + {h['partner_drug']}</b> "
                    f"(Target: {h['target_bypass_gene']} | Confidence: {confidence})"
                )
                story.append(Paragraph(header_text, body_style))
                story.append(Paragraph(f"<b>Trial Novelty:</b> {novelty} &nbsp;|&nbsp; <b>PMIDs:</b> {pmids}", meta_style))
                identity = self._drug_identity(h)
                if identity:
                    story.append(Paragraph(
                        f"<b>Partner Drug:</b> {escape(h['partner_drug'])} — {escape(identity)}",
                        meta_style
                    ))
                if prov["detail"]:
                    story.append(Paragraph(f"<b>Memory Adjustment:</b> {prov['detail']}", meta_style))
                story.append(Spacer(1, 3))
                story.append(Paragraph(h["biological_rationale"], body_style))
                story.append(Spacer(1, 10))

        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1")))
        story.append(Paragraph("2. Continuous Learning Heuristic Memory Applied", h2_style))

        if not data["rules"]:
            story.append(Paragraph("No experimental feedback rules recorded yet.", body_style))
        else:
            table_data = [["Rule ID", "Target", "Action", "Learned Biological Lesson"]]
            for r in data["rules"]:
                table_data.append([
                    r["rule_id"],
                    r["target_gene"],
                    f"{r['rule_type']} ({r['weight_adjustment']:+g})",
                    Paragraph(r["condition_and_lesson"], meta_style)
                ])
            tbl = Table(table_data, colWidths=[65, 55, 95, 305])
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]))
            story.append(tbl)

        doc.build(story)
        return buffer.getvalue()

if __name__ == "__main__":
    exporter = DossierExporter()
    md_out = exporter.data_dir / "SynthLoop_Scientist_Dossier.md"
    pdf_out = exporter.data_dir / "SynthLoop_Scientist_Dossier.pdf"
    md_out.write_text(exporter.generate_markdown(), encoding="utf-8")
    pdf_out.write_bytes(exporter.generate_pdf_bytes())
    print(f"[OK] Generated {md_out}")
    print(f"[OK] Generated {pdf_out}")