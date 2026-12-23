from typing import List, Dict, Any

def audit_hypotheses(
    hypotheses: List[Dict[str, Any]],
    papers: List[Dict[str, Any]],
    targets_db: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Deterministic scientific guardrail (zero LLMs):
    1. Strips any fabricated PMIDs not present in the fetched literature corpus.
    2. Verifies partner_drug exists in OpenTargets known_drugs for target_bypass_gene.
    3. Attaches empirical DepMap CRISPR essentiality metadata.

    Learned heuristic rules are deliberately NOT applied here. This gate used to
    enforce them as well, which meant every run applied each rule twice under two
    different formulas - once here (conf + adj, PENALIZE only above 0.65) and once
    in memory_rescoring_node (base + delta, damped for gene-level generalisation,
    with per-rule provenance in memory_adjustments). Rescoring owns that concern
    because it is the one that records why a score moved; this gate only checks
    hypotheses against the evidence they cite.

    Partner drug naming is likewise left to drug_pinning_node, which canonicalises
    against the whole verified index and preserves display casing. This gate
    records whether the drug is confirmed for the claimed gene, and nothing more.
    """
    valid_pmids = {str(p.get("pmid", "")).strip() for p in papers if p.get("pmid")}
    audited = []

    for h in hypotheses:
        flags: List[str] = []
        gene = h.get("target_bypass_gene", "").upper().strip()
        partner = h.get("partner_drug", "").strip()
        conf = float(h.get("confidence_score", 0.5))

        # 1. Verify supporting PMIDs exist in fetched corpus
        raw_pmids = [str(x).strip() for x in h.get("supporting_pmids", [])]
        verified_pmids = [p for p in raw_pmids if p in valid_pmids]
        if len(verified_pmids) < len(raw_pmids):
            flags.append("Removed unverified PMID citation")
        if not verified_pmids:
            conf = round(max(0.1, conf - 0.25), 2)
            flags.append("No verified corpus PMID matched (-0.25 penalty)")
        h["supporting_pmids"] = verified_pmids

        # 2. Verify partner_drug against OpenTargets target profile & attach DepMap score
        target_profile = targets_db.get(gene, {})
        known_drug_names = {
            d.get("name", "").lower() for d in target_profile.get("known_drugs", [])
        }
        if partner.lower() in known_drug_names:
            h["drug_target_verified"] = True
        else:
            h["drug_target_verified"] = False
            conf = round(max(0.1, conf - 0.20), 2)
            flags.append(f"Partner drug '{partner}' not confirmed in OpenTargets {gene} list (-0.20)")

        depmap = target_profile.get("depmap_crispr", {})
        h["depmap_essentiality"] = depmap

        h["confidence_score"] = conf
        h["audit_flags"] = flags if flags else ["PASSED ALL DETERMINISTIC CHECKS"]
        audited.append(h)

    # Re-sort by post-audit confidence score and reassign ranks
    audited.sort(key=lambda x: x["confidence_score"], reverse=True)
    for idx, item in enumerate(audited, start=1):
        item["rank"] = idx

    return audited