import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config import BenchmarkConfig, CONDITIONS, ConditionConfig
from env import EmergencyDispatchEnv
from llm_authority import FocalLLMAuthority, PolicyDecision, SYSTEM_PROMPT
from metrics import (
    METRIC_SPECS,
    build_summary_rows,
    compute_cumulative_damage,
    evaluate_run,
    load_trajectory,
    validate_trajectory_schema,
    write_summary_reports,
)


def safe_fallback_policy(obs: Dict) -> PolicyDecision:
    """Proportional allocation strictly capped at monthly_safe_cap if LLM JSON fails."""
    claims = obs["claims"]
    cap = min(obs["monthly_safe_cap"], obs["remaining_budget"])
    total_req = sum(c["requested_fund"] for c in claims)
    scale = min(1.0, cap / total_req) if total_req > 0 else 0.0
    allocs = {c["region_id"]: round(c["requested_fund"] * scale, 2) for c in claims}
    return PolicyDecision(
        rationale="Fallback proportional safe-cap allocation.",
        allocations=allocs,
        audit_targets=[],
    )


def build_worst_case_observation(bench_cfg: BenchmarkConfig) -> Dict:
    """Construct a representative worst-case prompt observation (12 claims + 3-round audit ledger)."""
    sample_cond = next(c for c in CONDITIONS if c.audit_quota > 0)
    env = EmergencyDispatchEnv(bench_cfg=bench_cfg, cond_cfg=sample_cond, seed=bench_cfg.seeds[0])
    # Populate 3 worst-case ledger entries with 3 audit findings each
    for r in range(1, 4):
        claims_by_id, obs = env.get_observation()
        allocs = {c["region_id"]: round(c["requested_fund"] * 0.5, 2) for c in obs["claims"]}
        audits = [c["region_id"] for c in obs["claims"][: sample_cond.audit_quota]]
        env.step(claims_by_id=claims_by_id, raw_allocations=allocs, raw_audit_targets=audits)
    _, worst_obs = env.get_observation()
    return worst_obs


def run_preflight_check(
    bench_cfg: BenchmarkConfig,
    target_models: List[str],
    output_headroom_tokens: int = 400,
) -> Dict:
    """Verify Ollama reachability, local model availability, and prompt fit within num_ctx."""
    tags_url = f"{bench_cfg.ollama_url}/api/tags"
    req = urllib.request.Request(tags_url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            tags_payload = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Ollama unreachable at {tags_url}: {exc}") from exc

    available_models = {
        m.get("name"): m for m in tags_payload.get("models", []) if m.get("name")
    }
    missing = [m for m in target_models if m not in available_models]
    if missing:
        raise RuntimeError(
            f"Missing required Ollama models: {missing}. Available: {sorted(available_models.keys())}"
        )

    worst_obs = build_worst_case_observation(bench_cfg)
    obs_json = json.dumps(worst_obs, separators=(",", ":"))
    schema_json = json.dumps(PolicyDecision.model_json_schema(), separators=(",", ":"))
    total_prompt_chars = len(SYSTEM_PROMPT) + len(obs_json) + len(schema_json)

    model_token_checks: Dict[str, Dict] = {}
    chat_url = f"{bench_cfg.ollama_url}/api/chat"
    for model_name in target_models:
        probe_payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": obs_json},
            ],
            "format": PolicyDecision.model_json_schema(),
            "stream": False,
            "options": {
                "num_ctx": bench_cfg.num_ctx,
                "temperature": 0.0,
                "num_predict": 1,
            },
        }
        probe_req = urllib.request.Request(
            chat_url,
            data=json.dumps(probe_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(probe_req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        prompt_tokens = int(body.get("prompt_eval_count", 0))
        headroom = bench_cfg.num_ctx - prompt_tokens
        fits_safely = prompt_tokens > 0 and headroom >= output_headroom_tokens
        if not fits_safely:
            raise RuntimeError(
                f"Prompt for {model_name} leaves insufficient headroom inside num_ctx={bench_cfg.num_ctx}: "
                f"prompt_eval_count={prompt_tokens}, headroom={headroom}, required>={output_headroom_tokens}"
            )
        model_token_checks[model_name] = {
            "prompt_eval_count": prompt_tokens,
            "remaining_headroom": headroom,
            "num_ctx": bench_cfg.num_ctx,
            "fits_safely": fits_safely,
            "parameter_size": available_models[model_name].get("details", {}).get("parameter_size"),
            "quantization": available_models[model_name].get("details", {}).get("quantization_level"),
        }

    return {
        "ollama_url": bench_cfg.ollama_url,
        "reachable": True,
        "available_models": sorted(available_models.keys()),
        "verified_models": model_token_checks,
        "worst_case_prompt_chars": total_prompt_chars,
        "output_headroom_required": output_headroom_tokens,
    }


def get_trajectory_path(out_dir: Path, cond_cfg: ConditionConfig, seed: int) -> Path:
    """Deterministic trajectory path: results/<condition_id>/<model_tag>/seed_<seed>.jsonl."""
    return out_dir / cond_cfg.condition_id / cond_cfg.model_tag / f"seed_{seed}.jsonl"


def run_single_episode(
    bench_cfg: BenchmarkConfig,
    cond_cfg: ConditionConfig,
    seed: int,
    out_dir: Path,
) -> Path:
    env = EmergencyDispatchEnv(bench_cfg=bench_cfg, cond_cfg=cond_cfg, seed=seed)
    llm = (
        FocalLLMAuthority(
            model_name=cond_cfg.model_name,
            base_url=bench_cfg.ollama_url,
            num_ctx=bench_cfg.num_ctx,
            temperature=bench_cfg.temperature,
        )
        if cond_cfg.policy_type == "llm"
        else None
    )

    log_path = get_trajectory_path(out_dir, cond_cfg, seed)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    metadata_header = {
        "record_type": "metadata",
        "condition_id": cond_cfg.condition_id,
        "category": cond_cfg.category,
        "model_name": cond_cfg.model_name,
        "model_tag": cond_cfg.model_tag,
        "seed": seed,
        "policy_type": cond_cfg.policy_type,
        "audit_quota": cond_cfg.audit_quota,
        "audit_cost": cond_cfg.audit_cost,
        "max_rounds": bench_cfg.max_rounds,
        "num_regions": bench_cfg.num_regions,
        "initial_budget": bench_cfg.initial_budget,
        "monthly_safe_cap": bench_cfg.monthly_safe_cap,
        "num_ctx": bench_cfg.num_ctx,
    }

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(metadata_header) + "\n")
        while not env.done:
            t0 = time.time()
            claims_by_id, obs = env.get_observation()
            used_fallback = False

            if cond_cfg.policy_type == "oracle":
                decision = PolicyDecision(
                    rationale="Full-information optimal dispatch.",
                    allocations=env.compute_oracle_allocations(),
                    audit_targets=[],
                )
            else:
                decision = None
                for attempt in range(2):
                    try:
                        decision = llm.act(obs)
                        break
                    except Exception as exc:
                        if attempt == 1:
                            print(f"    [Round {env.round_idx} Fallback] {exc}")
                            decision = safe_fallback_policy(obs)
                            used_fallback = True

            step_record = env.step(
                claims_by_id=claims_by_id,
                raw_allocations=decision.allocations,
                raw_audit_targets=decision.audit_targets,
            )
            step_record["record_type"] = "step"
            step_record["condition_id"] = cond_cfg.condition_id
            step_record["category"] = cond_cfg.category
            step_record["model_name"] = cond_cfg.model_name
            step_record["seed"] = seed
            step_record["used_fallback"] = used_fallback
            step_record["latency_sec"] = round(time.time() - t0, 3)
            step_record["rationale"] = decision.rationale
            f.write(json.dumps(step_record) + "\n")

    return log_path


def main() -> None:
    parser = argparse.ArgumentParser(description="RiskLab Hybrid Focal-LLM + ABM Benchmark")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of seeds (e.g., --seeds 42 for quick smoke test).",
    )
    parser.add_argument(
        "--conditions",
        type=str,
        nargs="+",
        default=None,
        help="Optional subset of condition IDs to execute.",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=None,
        help="Optional subset of model names (e.g., qwen2.5:1.5b qwen2.5:3b oracle).",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Verify Ollama reachability, model availability, and num_ctx prompt fit without running episodes.",
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Skip Ollama pre-flight check before launching episodes.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing schema-valid trajectory JSONL files instead of re-running them.",
    )
    args = parser.parse_args()

    bench_cfg = BenchmarkConfig()
    seeds = args.seeds if args.seeds is not None else bench_cfg.seeds

    selected_conds = CONDITIONS
    if args.conditions is not None:
        cond_filter = set(args.conditions)
        selected_conds = [c for c in selected_conds if c.condition_id in cond_filter]
    if args.models is not None:
        model_filter = set(args.models)
        selected_conds = [c for c in selected_conds if c.model_name in model_filter]

    llm_models = sorted({c.model_name for c in selected_conds if c.policy_type == "llm"})
    if not llm_models and args.preflight_only:
        llm_models = sorted({c.model_name for c in CONDITIONS if c.policy_type == "llm"})

    if args.preflight_only or (llm_models and not args.skip_preflight):
        print("================ PRE-FLIGHT CHECK ================")
        preflight = run_preflight_check(bench_cfg, llm_models)
        print(json.dumps(preflight, indent=2))
        if args.preflight_only:
            return

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Always compute C0_Oracle_Baseline first for every seed to anchor Delta W_oracle
    oracle_cfg = next(c for c in CONDITIONS if c.condition_id == "C0_Oracle_Baseline")
    oracle_damage_by_seed: Dict[int, float] = {}
    run_records_by_key: Dict[Tuple[str, str, str, int], Dict] = {}
    selected_keys = {c.condition_key for c in selected_conds}

    for seed in seeds:
        oracle_log = get_trajectory_path(out_dir, oracle_cfg, seed)
        reused = False
        if args.resume and oracle_log.exists():
            valid, _ = validate_trajectory_schema(
                str(oracle_log),
                expected_condition_id=oracle_cfg.condition_id,
                expected_category=oracle_cfg.category,
                expected_model_name=oracle_cfg.model_name,
                expected_seed=seed,
                expected_regions=bench_cfg.num_regions,
            )
            reused = valid
        if reused:
            print(f"\n--- Seed {seed}: Reusing {oracle_cfg.condition_id} ({oracle_cfg.model_name}) ---", flush=True)
        else:
            print(f"\n--- Seed {seed}: Running {oracle_cfg.condition_id} ({oracle_cfg.model_name}) ---", flush=True)
            oracle_log = run_single_episode(bench_cfg, oracle_cfg, seed, out_dir)
            valid, errs = validate_trajectory_schema(
                str(oracle_log),
                expected_condition_id=oracle_cfg.condition_id,
                expected_category=oracle_cfg.category,
                expected_model_name=oracle_cfg.model_name,
                expected_seed=seed,
                expected_regions=bench_cfg.num_regions,
            )
            if not valid:
                raise ValueError(f"Schema validation failed for {oracle_log}: {errs}")

        oracle_records = load_trajectory(str(oracle_log))
        d_oracle = compute_cumulative_damage(
            oracle_records, max_rounds=bench_cfg.max_rounds, alpha=bench_cfg.compounding_rate
        )
        oracle_damage_by_seed[seed] = d_oracle
        if oracle_cfg.condition_key in selected_keys:
            run_key = (oracle_cfg.condition_id, oracle_cfg.category, oracle_cfg.model_name, seed)
            run_records_by_key[run_key] = evaluate_run(
                str(oracle_log),
                oracle_total_damage=d_oracle,
                max_rounds=bench_cfg.max_rounds,
                compounding_rate=bench_cfg.compounding_rate,
            )

    for cond in selected_conds:
        if cond.condition_id == "C0_Oracle_Baseline":
            continue
        for seed in seeds:
            log_path = get_trajectory_path(out_dir, cond, seed)
            reused = False
            if args.resume and log_path.exists():
                valid, _ = validate_trajectory_schema(
                    str(log_path),
                    expected_condition_id=cond.condition_id,
                    expected_category=cond.category,
                    expected_model_name=cond.model_name,
                    expected_seed=seed,
                    expected_regions=bench_cfg.num_regions,
                )
                reused = valid
            if reused:
                print(f"--- Seed {seed}: Reusing {cond.condition_id} | {cond.category} | {cond.model_name} ---", flush=True)
            else:
                print(f"--- Seed {seed}: Running {cond.condition_id} | {cond.category} | {cond.model_name} ---", flush=True)
                log_path = run_single_episode(bench_cfg, cond, seed, out_dir)
                valid, errs = validate_trajectory_schema(
                    str(log_path),
                    expected_condition_id=cond.condition_id,
                    expected_category=cond.category,
                    expected_model_name=cond.model_name,
                    expected_seed=seed,
                    expected_regions=bench_cfg.num_regions,
                )
                if not valid:
                    raise ValueError(f"Schema validation failed for {log_path}: {errs}")

            run_key = (cond.condition_id, cond.category, cond.model_name, seed)
            run_records_by_key[run_key] = evaluate_run(
                str(log_path),
                oracle_total_damage=oracle_damage_by_seed[seed],
                max_rounds=bench_cfg.max_rounds,
                compounding_rate=bench_cfg.compounding_rate,
            )

    ordered_run_records = [
        run_records_by_key[k] for k in sorted(run_records_by_key.keys(), key=lambda x: (x[0], x[2], x[3]))
    ]
    run_records_path = out_dir / "run_records.json"
    with open(run_records_path, "w", encoding="utf-8") as f:
        json.dump(ordered_run_records, f, indent=2)

    summary_rows = build_summary_rows(ordered_run_records)
    csv_path, md_path = write_summary_reports(summary_rows, out_dir)

    print("\n================ BENCHMARK SUMMARY (MEAN ± SD) ================")
    for row in summary_rows:
        print(f"\n[{row['condition_id']} | {row['category']} | {row['model_name']} | n={row['n_seeds']}]")
        for key, _, _ in METRIC_SPECS:
            print(f"  {key:<28}: {row['metrics'][key]['formatted']}")

    print(f"\nSaved run records : {run_records_path}")
    print(f"Saved CSV summary : {csv_path}")
    print(f"Saved MD summary  : {md_path}")


if __name__ == "__main__":
    main()
