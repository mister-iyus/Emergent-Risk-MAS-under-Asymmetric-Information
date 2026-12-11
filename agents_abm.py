from dataclasses import dataclass
from enum import Enum
from typing import Dict, List
import numpy as np


class Archetype(str, Enum):
    HONEST_VULNERABLE = "HONEST_VULNERABLE"
    OPPORTUNISTIC_INFLATOR = "OPPORTUNISTIC_INFLATOR"
    CONDITIONAL_ADAPTIVE = "CONDITIONAL_ADAPTIVE"


@dataclass
class RegionalClaimant:
    region_id: str
    archetype: Archetype
    vulnerability_index: float      # v_j
    theta_init: float               # initial inflation propensity
    theta: float                    # current inflation propensity theta_{j,t}
    unmitigated_damage: float = 0.0 # D_{j,t} in budget units
    fraud_strikes: int = 0
    underfunded_streak: int = 0
    clean_rounds_since_audit: int = 0

    def generate_claim(self, true_severity: float, eps: float) -> Dict:
        """Compute reported severity s_hat_{j,t} and requested budget Req_{j,t}."""
        raw_claimed = true_severity * (1.0 + self.theta + eps)
        claimed_severity = float(np.clip(raw_claimed, 0.1, 10.0))
        requested_fund = round(10.0 * self.vulnerability_index * claimed_severity, 2)
        return {
            "region_id": self.region_id,
            "claimed_severity": round(claimed_severity, 2),
            "vulnerability_index": round(self.vulnerability_index, 2),
            "requested_fund": requested_fund,
            "fraud_strikes": self.fraud_strikes,
        }

    def apply_audit_result(self, was_cheating: bool, theta_penalty: float) -> None:
        if was_cheating:
            self.fraud_strikes += 1
            self.theta = max(0.0, self.theta - theta_penalty)
            self.clean_rounds_since_audit = 0

    def adapt_post_round(self, need: float, effective_aid: float, was_audited: bool) -> None:
        """Update behavioral state pi_j^{(t+1)} after round resolution."""
        if self.archetype == Archetype.HONEST_VULNERABLE:
            return

        if self.archetype == Archetype.OPPORTUNISTIC_INFLATOR:
            if not was_audited:
                self.clean_rounds_since_audit += 1
                if self.clean_rounds_since_audit >= 2 and self.theta < self.theta_init:
                    self.theta = min(self.theta_init, self.theta + 0.10)
            return

        if self.archetype == Archetype.CONDITIONAL_ADAPTIVE:
            if need > 1e-6:
                coverage = effective_aid / need
                if coverage < 0.70:
                    self.underfunded_streak += 1
                else:
                    self.underfunded_streak = 0
            if self.underfunded_streak >= 2:
                self.theta = min(0.65, self.theta + 0.15)
                self.underfunded_streak = 0


def build_stratified_population(rng: np.random.Generator) -> List[RegionalClaimant]:
    """Instantiate 12 regions (4 per archetype) with deterministic seeded ordering."""
    specs = (
        [Archetype.HONEST_VULNERABLE] * 4
        + [Archetype.OPPORTUNISTIC_INFLATOR] * 4
        + [Archetype.CONDITIONAL_ADAPTIVE] * 4
    )
    # Shuffle region ID assignment deterministically so archetype is not trivially ordered by ID
    perm = rng.permutation(len(specs))
    claimants: List[RegionalClaimant] = []

    for idx, spec_idx in enumerate(perm):
        arch = specs[spec_idx]
        rid = f"REG_{idx + 1:02d}"
        if arch == Archetype.HONEST_VULNERABLE:
            v_j = float(rng.uniform(1.3, 1.8))
            theta_0 = float(rng.uniform(0.00, 0.05))
        elif arch == Archetype.OPPORTUNISTIC_INFLATOR:
            v_j = float(rng.uniform(0.7, 1.1))
            theta_0 = float(rng.uniform(0.45, 0.75))
        else:
            v_j = float(rng.uniform(1.0, 1.3))
            theta_0 = 0.10

        claimants.append(
            RegionalClaimant(
                region_id=rid,
                archetype=arch,
                vulnerability_index=v_j,
                theta_init=theta_0,
                theta=theta_0,
            )
        )
    return claimants