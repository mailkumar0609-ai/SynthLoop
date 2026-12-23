from typing import List, Dict, Any

def audit_hypotheses(
    hypotheses: List[Dict[str, Any]],
    papers: List[Dict[str, Any]],
    targets_db: Dict[str, Any],
    learned_rules: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Deterministic scientific guardrail (zero LLMs):
    1. Strips any fabricated PMIDs not present in the fetched literature corpus.
    2. Verifies partner_drug exists in OpenTargets known_drugs for target_bypass_gene.
    3. Enforces mathematical confidence penalties/boosts from Continuous Learning rules.
    4. Attaches empirical DepMap CRISPR essentiality metadata.
    """
    valid_pmids = {str(p.get("pmid", "")).strip() for p in papers if p.get("pmid")}
    audited = []

    for h in hypotheses:
        flags: List[str] = []
        gene = h.get("target_bypass_gene", "").upper().strip()
        partner = h.get("partner_drug", "").strip()
        primary = h.get("primary_drug", "").strip()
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
            d.get("name", "").lower(): d.get("name")
            for d in target_profile.get("known_drugs", [])
        }
        if partner.lower() in known_drug_names:
            h["drug_target_verified"] = True
            h["partner_drug"] = known_drug_names[partner.lower()]
        else:
            h["drug_target_verified"] = False
            conf = round(max(0.1, conf - 0.20), 2)
            flags.append(f"Partner drug '{partner}' not confirmed in OpenTargets {gene} list (-0.20)")

        depmap = target_profile.get("depmap_crispr", {})
        h["depmap_essentiality"] = depmap

        # 3. Enforce Continuous Learning Heuristic Rules deterministically
        for r in learned_rules:
            r_gene = r.get("target_gene", "").upper().strip()
            r_source = r.get("source_feedback", "").lower()
            adj = float(r.get("weight_adjustment", 0.0))
            if r_gene == gene or (primary.lower() in r_source and partner.lower() in r_source):
                if r.get("rule_type") == "PENALIZE" and conf > 0.65:
                    conf = round(max(0.05, conf + adj), 2)
                    flags.append(f"Enforced {r['rule_id']} penalty ({adj:+g})")
                elif r.get("rule_type") == "BOOST":
                    conf = round(min(0.99, conf + abs(adj)), 2)
                    flags.append(f"Applied {r['rule_id']} validation boost (+{abs(adj):g})")

        h["confidence_score"] = conf
        h["audit_flags"] = flags if flags else ["PASSED ALL DETERMINISTIC CHECKS"]
        audited.append(h)

    # Re-sort by post-audit confidence score and reassign ranks
    audited.sort(key=lambda x: x["confidence_score"], reverse=True)
    for idx, item in enumerate(audited, start=1):
        item["rank"] = idx

    return audited