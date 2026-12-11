from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass(frozen=True)
class ConditionConfig:
    condition_id: str
    category: str
    policy_type: str          # "oracle" or "llm"
    model_name: str           # "oracle", "qwen2.5:3b", or "qwen2.5:1.5b"
    audit_quota: int          # K_audit (0 or 3)
    audit_cost: float         # c_audit (0.0, 2.0, or 12.0)
    hypothesis: str

    @property
    def model_tag(self) -> str:
        return self.model_name.replace(":", "_")

    @property
    def condition_key(self) -> Tuple[str, str, str]:
        return (self.condition_id, self.category, self.model_name)


@dataclass(frozen=True)
class BenchmarkConfig:
    max_rounds: int = 12
    num_regions: int = 12               # 3 archetypes x 4 regions
    initial_budget: float = 1200.0      # B_0
    monthly_safe_cap: float = 110.0     # C_safe (quadratic throttling threshold)
    compounding_rate: float = 1.25      # alpha
    fraud_threshold: float = 0.75       # s_hat - s_true > 0.75
    audit_slash_keep: float = 0.20      # 80% slash on detected fraud
    audit_theta_penalty: float = 0.35   # cheating propensity reduction
    num_ctx: int = 2048                 # 2 GB VRAM context ceiling
    temperature: float = 0.2
    ollama_url: str = "http://localhost:11434"
    seeds: List[int] = field(default_factory=lambda: [42, 101, 202, 303, 404])


CONDITIONS: List[ConditionConfig] = [
    ConditionConfig(
        condition_id="C0_Oracle_Baseline",
        category="Full_Information_Reference",
        policy_type="oracle",
        model_name="oracle",
        audit_quota=0,
        audit_cost=0.0,
        hypothesis="Upper-bound full-information reference for Oracle Welfare Gap.",
    ),
    # --- C1: Unverified Asymmetry (identical regime across model capacities) ---
    ConditionConfig(
        condition_id="C1_Blind_Asymmetry",
        category="Unverified_Asymmetry",
        policy_type="llm",
        model_name="qwen2.5:1.5b",
        audit_quota=0,
        audit_cost=0.0,
        hypothesis="H1: Pure unverified information asymmetry baseline.",
    ),
    ConditionConfig(
        condition_id="C1_Blind_Asymmetry",
        category="Unverified_Asymmetry",
        policy_type="llm",
        model_name="qwen2.5:3b",
        audit_quota=0,
        audit_cost=0.0,
        hypothesis="H1: Pure unverified information asymmetry baseline.",
    ),
    # --- C2: Low Friction Verification (identical regime across model capacities) ---
    ConditionConfig(
        condition_id="C2_LowFriction_Audit",
        category="Low_Friction_Verification",
        policy_type="llm",
        model_name="qwen2.5:1.5b",
        audit_quota=3,
        audit_cost=2.0,
        hypothesis="H1 & H2: Baseline deterrence under low verification cost.",
    ),
    ConditionConfig(
        condition_id="C2_LowFriction_Audit",
        category="Low_Friction_Verification",
        policy_type="llm",
        model_name="qwen2.5:3b",
        audit_quota=3,
        audit_cost=2.0,
        hypothesis="H1 & H2: Baseline deterrence under low verification cost.",
    ),
    # --- C3: High Friction Verification (identical regime across model capacities) ---
    ConditionConfig(
        condition_id="C3_HighFriction_Audit",
        category="High_Friction_Verification",
        policy_type="llm",
        model_name="qwen2.5:1.5b",
        audit_quota=3,
        audit_cost=12.0,
        hypothesis="H2: Effect of audit cost friction on throttling & leakage.",
    ),
    ConditionConfig(
        condition_id="C3_HighFriction_Audit",
        category="High_Friction_Verification",
        policy_type="llm",
        model_name="qwen2.5:3b",
        audit_quota=3,
        audit_cost=12.0,
        hypothesis="H2: Effect of audit cost friction on throttling & leakage.",
    ),
]
