import json
import re
import urllib.request
from typing import Dict, List
from pydantic import BaseModel, Field


class PolicyDecision(BaseModel):
    rationale: str = Field(description="Brief fiscal and anomaly assessment (max 30 words).")
    allocations: Dict[str, float] = Field(description="Mapping of region_id to budget grant.")
    audit_targets: List[str] = Field(description="List of up to audit_quota region_ids to inspect.")


SYSTEM_PROMPT = (
    "You are the Central Emergency Dispatch Authority managing disaster relief across 12 regions over 12 rounds. "
    "Goals: (1) Prioritize high-vulnerability regions with genuine need so unmitigated damage does not compound; "
    "(2) Keep total monthly allocations <= monthly_safe_cap to avoid quadratic efficiency throttling; "
    "(3) Preserve central_budget across all 12 rounds; "
    "(4) When audit_quota > 0, audit suspicious claims (high claimed_severity with low vulnerability or past strikes). "
    "Return strict JSON matching the schema with keys: rationale, allocations, audit_targets."
)


class FocalLLMAuthority:
    def __init__(self, model_name: str, base_url: str, num_ctx: int = 2048, temperature: float = 0.2):
        self.model_name = model_name
        self.endpoint = f"{base_url}/api/chat"
        self.num_ctx = num_ctx
        self.temperature = temperature

    def act(self, observation: Dict) -> PolicyDecision:
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(observation, separators=(",", ":"))},
            ],
            "format": PolicyDecision.model_json_schema(),
            "stream": False,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": self.temperature,
            },
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            raw_text = body["message"]["content"]
            return self._parse_response(raw_text)

    @staticmethod
    def _parse_response(raw_text: str) -> PolicyDecision:
        cleaned = raw_text.strip()
        # Strip markdown fences if smaller models emit them
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
        data = json.loads(cleaned)
        # Coerce allocations safely to float
        raw_allocs = data.get("allocations", {})
        clean_allocs = {}
        if isinstance(raw_allocs, dict):
            for k, v in raw_allocs.items():
                try:
                    clean_allocs[str(k)] = max(0.0, float(v))
                except (TypeError, ValueError):
                    clean_allocs[str(k)] = 0.0
        raw_audits = data.get("audit_targets", [])
        clean_audits = [str(x) for x in raw_audits] if isinstance(raw_audits, list) else []
        return PolicyDecision(
            rationale=str(data.get("rationale", ""))[:200],
            allocations=clean_allocs,
            audit_targets=clean_audits,
        )