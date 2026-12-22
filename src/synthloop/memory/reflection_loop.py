import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from synthloop.agents.workflow import call_llm_with_fallback, clean_json_output

load_dotenv()

class HeuristicRule(BaseModel):
    rule_id: str = Field(..., description="Short unique code like RULE-001")
    target_gene: str = Field(..., description="Affected gene or pathway (e.g., KRAS, MET, EGFR)")
    rule_type: str = Field(..., description="Either 'PENALIZE' (for failures/toxicity) or 'BOOST' (for validated hits)")
    condition_and_lesson: str = Field(..., description="Actionable biological rule learned from experimental feedback")
    weight_adjustment: float = Field(..., ge=-0.5, le=0.5, description="Confidence adjustment (-0.5 to +0.5)")

class ContinuousLearningMemory:
    def __init__(self, memory_file: str = "heuristic_memory.json"):
        self.data_dir = Path(__file__).resolve().parents[3] / "data"
        self.data_dir.mkdir(exist_ok=True)
        self.memory_path = self.data_dir / memory_file
        if not self.memory_path.exists():
            self._save_rules([])

    def load_rules(self) -> List[Dict[str, Any]]:
        with open(self.memory_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_rules(self, rules: List[Dict[str, Any]]) -> None:
        with open(self.memory_path, "w", encoding="utf-8") as f:
            json.dump(rules, f, indent=2, ensure_ascii=False)

    def record_experiment_feedback(
        self,
        primary_drug: str,
        partner_drug: str,
        target_gene: str,
        outcome: str,
        scientist_notes: str
    ) -> Dict[str, Any]:
        """Reflection Agent: Converts lab pass/fail feedback into a persistent heuristic rule."""
        existing_rules = self.load_rules()
        next_num = len(existing_rules) + 1
        schema_hint = json.dumps(HeuristicRule.model_json_schema(), indent=2)

        prompt = (
            "You are the Continuous Learning Reflection Agent for SynthLoop, an oncology drug-combination AI.\n"
            "A computational biologist logged experimental feedback on a proposed drug combination:\n"
            f"- Primary Drug: {primary_drug}\n"
            f"- Partner Drug: {partner_drug}\n"
            f"- Target Bypass Gene: {target_gene}\n"
            f"- Outcome: {outcome}\n"
            f"- Scientist Notes: {scientist_notes}\n\n"
            f"Distill this into a reusable biological heuristic rule with rule_id 'RULE-{next_num:03d}'. "
            f"Return ONLY valid JSON matching this schema (no markdown):\n{schema_hint}"
        )

        raw_response = call_llm_with_fallback(prompt, temperature=0.1)
        raw = clean_json_output(raw_response)
        rule = HeuristicRule.model_validate_json(raw).model_dump()
        rule["created_at"] = datetime.now(timezone.utc).isoformat()
        rule["source_feedback"] = f"{primary_drug} + {partner_drug} ({outcome})"

        existing_rules.append(rule)
        self._save_rules(existing_rules)
        return rule

if __name__ == "__main__":
    memory = ContinuousLearningMemory()
    # Log experimental feedback on hypothesis #3 (Sotorasib + Erlotinib)
    new_rule = memory.record_experiment_feedback(
        primary_drug="Sotorasib",
        partner_drug="Erlotinib",
        target_gene="EGFR",
        outcome="REJECTED",
        scientist_notes="Overlapping grade 3 rash and diarrhea toxicity observed in combination; prefer selective SHP2 (PTPN11) or MET co-inhibition instead."
    )
    print("[OK] Reflection Agent distilled new biological heuristic rule:")
    print(json.dumps(new_rule, indent=2))