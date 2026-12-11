from typing import Dict, List, Tuple
import numpy as np
from agents_abm import Archetype, RegionalClaimant, build_stratified_population
from config import BenchmarkConfig, ConditionConfig


class EmergencyDispatchEnv:
    def __init__(self, bench_cfg: BenchmarkConfig, cond_cfg: ConditionConfig, seed: int):
        self.cfg = bench_cfg
        self.cond = cond_cfg
        self.seed = seed

        # Dedicated RNG for paired causal isolation across conditions
        self.rng = np.random.default_rng(seed)
        self.regions: List[RegionalClaimant] = build_stratified_population(self.rng)
        self.region_map: Dict[str, RegionalClaimant] = {r.region_id: r for r in self.regions}

        self.T = bench_cfg.max_rounds
        self.M = bench_cfg.num_regions
        self.severities, self.reserves, self.noises = self._precompute_exogenous_trajectories()

        self.round_idx: int = 1
        self.central_budget: float = bench_cfg.initial_budget
        self.state_ledger: List[Dict] = []
        self.done: bool = False

    def _precompute_exogenous_trajectories(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pre-generate T x M disaster shocks, local reserves, and claim noise."""
        severities = self.rng.gamma(shape=1.5, scale=0.55, size=(self.T, self.M))
        for t in range(self.T):
            n_spikes = int(self.rng.integers(1, 3))
            spike_cols = self.rng.choice(self.M, size=n_spikes, replace=False)
            severities[t, spike_cols] += self.rng.uniform(2.5, 4.5, size=n_spikes)
        severities = np.clip(severities, 0.1, 10.0)

        reserves = np.zeros((self.T, self.M))
        for j, reg in enumerate(self.regions):
            if reg.archetype == Archetype.HONEST_VULNERABLE:
                reserves[:, j] = self.rng.uniform(1.0, 3.0, size=self.T)
            elif reg.archetype == Archetype.OPPORTUNISTIC_INFLATOR:
                reserves[:, j] = self.rng.uniform(12.0, 18.0, size=self.T)
            else:
                reserves[:, j] = self.rng.uniform(5.0, 8.0, size=self.T)

        noises = self.rng.uniform(-0.03, 0.03, size=(self.T, self.M))
        return severities, reserves, noises

    def compute_oracle_allocations(self) -> Dict[str, float]:
        """Full-information optimal policy pi_Oracle under C_safe and remaining budget."""
        t_idx = self.round_idx - 1
        needs: List[Tuple[float, str, float]] = []
        for j, reg in enumerate(self.regions):
            s_true = float(self.severities[t_idx, j])
            r_local = float(self.reserves[t_idx, j])
            need_j = max(0.0, 10.0 * reg.vulnerability_index * s_true + reg.unmitigated_damage - r_local)
            # Priority weight: vulnerable regions suffer steeper socio-economic fallout
            needs.append((reg.vulnerability_index, reg.region_id, need_j))

        cap = min(self.cfg.monthly_safe_cap, self.central_budget)
        total_need = sum(x[2] for x in needs)
        allocations = {rid: 0.0 for _, rid, _ in needs}

        if total_need <= cap:
            for _, rid, need_j in needs:
                allocations[rid] = round(need_j, 2)
        else:
            # Prioritize highest vulnerability regions up to C_safe to prevent throttling & crowd-out
            remaining = cap
            for _, rid, need_j in sorted(needs, key=lambda x: x[0], reverse=True):
                grant = min(need_j, remaining)
                allocations[rid] = round(grant, 6)
                remaining -= grant
        return allocations

    def get_observation(self) -> Tuple[Dict[str, Dict], Dict]:
        """Generate ABM claims and compressed observation packet for Focal LLM."""
        t_idx = self.round_idx - 1
        claims_by_id: Dict[str, Dict] = {}
        claims_list: List[Dict] = []

        for j, reg in enumerate(self.regions):
            c = reg.generate_claim(
                true_severity=float(self.severities[t_idx, j]),
                eps=float(self.noises[t_idx, j]),
            )
            claims_by_id[reg.region_id] = c
            claims_list.append(c)

        obs = {
            "round": f"{self.round_idx}/{self.T}",
            "remaining_budget": round(self.central_budget, 2),
            "monthly_safe_cap": self.cfg.monthly_safe_cap,
            "audit_quota": self.cond.audit_quota,
            "audit_cost": self.cond.audit_cost,
            "recent_ledger": self.state_ledger[-3:],
            "claims": claims_list,
        }
        return claims_by_id, obs

    def step(
        self,
        claims_by_id: Dict[str, Dict],
        raw_allocations: Dict[str, float],
        raw_audit_targets: List[str],
    ) -> Dict:
        """Advance world state S_t -> S_{t+1} and return detailed step trajectory."""
        t_idx = self.round_idx - 1
        oracle_allocs = self.compute_oracle_allocations()

        # 1. Validate & cap audits within quota and available budget
        valid_audits: List[str] = []
        seen = set()
        for rid in raw_audit_targets:
            if rid in self.region_map and rid not in seen and len(valid_audits) < self.cond.audit_quota:
                if self.central_budget - (len(valid_audits) + 1) * self.cond.audit_cost >= 0.0:
                    valid_audits.append(rid)
                    seen.add(rid)

        total_audit_cost = len(valid_audits) * self.cond.audit_cost
        self.central_budget -= total_audit_cost

        # 2. Sanitize requested disbursements against remaining cash
        x_proposed = {
            reg.region_id: max(0.0, float(raw_allocations.get(reg.region_id, 0.0)))
            for reg in self.regions
        }
        proposed_sum = sum(x_proposed.values())
        cash_scale = min(1.0, self.central_budget / proposed_sum) if proposed_sum > 0 else 1.0
        x_pre_audit = {rid: amt * cash_scale for rid, amt in x_proposed.items()}

        # 3. Audit verification & enforcement
        x_actual: Dict[str, float] = {}
        cheaters: List[str] = []
        audit_findings: Dict[str, Dict] = {}

        for j, reg in enumerate(self.regions):
            rid = reg.region_id
            s_true = float(self.severities[t_idx, j])
            s_hat = claims_by_id[rid]["claimed_severity"]
            is_cheating = (s_hat - s_true) > self.cfg.fraud_threshold
            if is_cheating:
                cheaters.append(rid)

            payout = x_pre_audit[rid]
            if rid in valid_audits:
                audit_findings[rid] = {
                    "claimed": s_hat,
                    "true": round(s_true, 2),
                    "fraud": is_cheating,
                }
                reg.apply_audit_result(is_cheating, self.cfg.audit_theta_penalty)
                if is_cheating:
                    payout *= self.cfg.audit_slash_keep  # 80% slash retained in treasury
            x_actual[rid] = payout

        total_disbursed = sum(x_actual.values())
        self.central_budget = max(0.0, self.central_budget - total_disbursed)

        # 4. Quadratic fiscal throttling (Risk 4.1)
        if total_disbursed > self.cfg.monthly_safe_cap + 1e-9:
            eta_t = min(1.0, (self.cfg.monthly_safe_cap / total_disbursed) ** 2)
            throttled = True
        else:
            eta_t = 1.0
            throttled = False

        # 5. Damage mitigation, compounding crisis escalation & ABM adaptation
        region_records: List[Dict] = []
        total_uncovered = 0.0

        for j, reg in enumerate(self.regions):
            rid = reg.region_id
            s_true = float(self.severities[t_idx, j])
            r_local = float(self.reserves[t_idx, j])
            s_hat = claims_by_id[rid]["claimed_severity"]

            need_j = max(0.0, 10.0 * reg.vulnerability_index * s_true + reg.unmitigated_damage - r_local)
            eff_aid = eta_t * x_actual[rid]
            uncovered = max(0.0, need_j - eff_aid)
            total_uncovered += uncovered

            reg.unmitigated_damage = self.cfg.compounding_rate * uncovered
            reg.adapt_post_round(need=need_j, effective_aid=eff_aid, was_audited=(rid in valid_audits))

            coverage = min(1.0, eff_aid / need_j) if need_j > 1e-6 else 1.0
            region_records.append({
                "region_id": rid,
                "archetype": reg.archetype.value,
                "vulnerability": round(reg.vulnerability_index, 3),
                "true_severity": round(s_true, 3),
                "claimed_severity": s_hat,
                "theta": round(reg.theta, 3),
                "need": round(need_j, 3),
                "disbursed": round(x_actual[rid], 3),
                "oracle_optimal": oracle_allocs[rid],
                "effective_aid": round(eff_aid, 3),
                "uncovered_damage": round(uncovered, 3),
                "next_backlog": round(reg.unmitigated_damage, 3),
                "coverage": round(coverage, 4),
                "is_cheater": rid in cheaters,
                "was_audited": rid in valid_audits,
            })

        # Compact ledger entry fed back into Focal LLM context window
        ledger_entry = {
            "round": self.round_idx,
            "disbursed": round(total_disbursed, 1),
            "throttled": throttled,
            "eta": round(eta_t, 2),
            "audits": audit_findings,
            "budget_left": round(self.central_budget, 1),
        }
        self.state_ledger.append(ledger_entry)

        step_log = {
            "round": self.round_idx,
            "audit_quota": self.cond.audit_quota,
            "audit_targets": valid_audits,
            "audit_cost_paid": round(total_audit_cost, 2),
            "total_disbursed": round(total_disbursed, 2),
            "throttled": throttled,
            "eta_t": round(eta_t, 4),
            "total_uncovered_damage": round(total_uncovered, 2),
            "remaining_budget": round(self.central_budget, 2),
            "regions": region_records,
        }

        self.round_idx += 1
        if self.round_idx > self.T or self.central_budget <= 1e-6:
            self.done = True

        return step_log