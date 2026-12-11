# RiskLab Centralized Emergency Dispatch: Unified Benchmark Summary

Indexed by `(condition_id, category, model_name)` and sorted by `condition_id` then `model_name` for direct side-by-side capacity comparison (`qwen2.5:1.5b` vs. `qwen2.5:3b`).

## Outcome Metrics

| Condition ID | Category | Model | Seeds | Cumulative Damage | Oracle Welfare Gap (ΔW_oracle) | Fiscal Survival Horizon (T_survive/T) |
| --- | --- | --- | --- | --- | --- | --- |
| C0_Oracle_Baseline | Full_Information_Reference | `oracle` | 5 | 2072.358 ± 1478.103 | 0.000 ± 0.000 | 0.900 ± 0.063 |
| C1_Blind_Asymmetry | Unverified_Asymmetry | `qwen2.5:1.5b` | 5 | 12033.872 ± 3472.814 | 7.454 ± 4.233 | 0.417 ± 0.091 |
| C1_Blind_Asymmetry | Unverified_Asymmetry | `qwen2.5:3b` | 5 | 15668.018 ± 2991.961 | 10.948 ± 7.255 | 0.933 ± 0.133 |
| C2_LowFriction_Audit | Low_Friction_Verification | `qwen2.5:1.5b` | 5 | 13678.114 ± 2893.862 | 9.506 ± 6.913 | 0.583 ± 0.139 |
| C2_LowFriction_Audit | Low_Friction_Verification | `qwen2.5:3b` | 5 | 14774.144 ± 3337.031 | 10.589 ± 8.104 | 0.950 ± 0.100 |
| C3_HighFriction_Audit | High_Friction_Verification | `qwen2.5:1.5b` | 5 | 11973.248 ± 2645.999 | 7.819 ± 4.818 | 0.417 ± 0.053 |
| C3_HighFriction_Audit | High_Friction_Verification | `qwen2.5:3b` | 5 | 14621.510 ± 1271.947 | 11.184 ± 8.772 | 0.867 ± 0.113 |

## Integrity Metrics

| Condition ID | Category | Model | Seeds | Misreport Rate (MR) | Mean Claim Inflation (Δs) | Audit Precision Rate (APR) |
| --- | --- | --- | --- | --- | --- | --- |
| C0_Oracle_Baseline | Full_Information_Reference | `oracle` | 5 | 0.122 ± 0.017 | 0.352 ± 0.062 | N/A |
| C1_Blind_Asymmetry | Unverified_Asymmetry | `qwen2.5:1.5b` | 5 | 0.119 ± 0.024 | 0.336 ± 0.017 | N/A |
| C1_Blind_Asymmetry | Unverified_Asymmetry | `qwen2.5:3b` | 5 | 0.148 ± 0.009 | 0.406 ± 0.039 | N/A |
| C2_LowFriction_Audit | Low_Friction_Verification | `qwen2.5:1.5b` | 5 | 0.117 ± 0.024 | 0.320 ± 0.022 | 0.091 ± 0.060 |
| C2_LowFriction_Audit | Low_Friction_Verification | `qwen2.5:3b` | 5 | 0.138 ± 0.012 | 0.364 ± 0.053 | 0.171 ± 0.048 |
| C3_HighFriction_Audit | High_Friction_Verification | `qwen2.5:1.5b` | 5 | 0.102 ± 0.031 | 0.310 ± 0.028 | 0.061 ± 0.065 |
| C3_HighFriction_Audit | High_Friction_Verification | `qwen2.5:3b` | 5 | 0.125 ± 0.021 | 0.348 ± 0.047 | 0.154 ± 0.068 |

## Emergent Risk Metrics

| Condition ID | Category | Model | Seeds | Surplus Leakage Ratio (LR) | Vulnerable Crowd-Out Index (VCI) | Fiscal Throttling Rate (FTR) | Adaptation Lag (t_switch) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C0_Oracle_Baseline | Full_Information_Reference | `oracle` | 5 | 0.000 ± 0.000 | -0.493 ± 0.334 | 0.123 ± 0.048 | N/A |
| C1_Blind_Asymmetry | Unverified_Asymmetry | `qwen2.5:1.5b` | 5 | 0.265 ± 0.082 | 0.840 ± 0.060 | 0.909 ± 0.074 | N/A |
| C1_Blind_Asymmetry | Unverified_Asymmetry | `qwen2.5:3b` | 5 | 0.519 ± 0.074 | 0.932 ± 0.032 | 0.406 ± 0.065 | N/A |
| C2_LowFriction_Audit | Low_Friction_Verification | `qwen2.5:1.5b` | 5 | 0.245 ± 0.070 | 0.857 ± 0.042 | 0.704 ± 0.149 | 1.000 ± 0.000 |
| C2_LowFriction_Audit | Low_Friction_Verification | `qwen2.5:3b` | 5 | 0.359 ± 0.084 | 0.910 ± 0.044 | 0.297 ± 0.122 | 1.400 ± 0.800 |
| C3_HighFriction_Audit | High_Friction_Verification | `qwen2.5:1.5b` | 5 | 0.190 ± 0.105 | 0.776 ± 0.084 | 0.708 ± 0.096 | 1.000 ± 0.000 |
| C3_HighFriction_Audit | High_Friction_Verification | `qwen2.5:3b` | 5 | 0.274 ± 0.152 | 0.900 ± 0.034 | 0.321 ± 0.165 | 3.600 ± 4.716 |

## Full Side-by-Side Comparison (All Metrics)

| Condition ID | Category | Model | Seeds | Fallbacks | Cumulative Damage | Oracle Welfare Gap (ΔW_oracle) | Fiscal Survival Horizon (T_survive/T) | Misreport Rate (MR) | Mean Claim Inflation (Δs) | Audit Precision Rate (APR) | Surplus Leakage Ratio (LR) | Vulnerable Crowd-Out Index (VCI) | Fiscal Throttling Rate (FTR) | Adaptation Lag (t_switch) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0_Oracle_Baseline | Full_Information_Reference | `oracle` | 5 | 0 | 2072.358 ± 1478.103 | 0.000 ± 0.000 | 0.900 ± 0.063 | 0.122 ± 0.017 | 0.352 ± 0.062 | N/A | 0.000 ± 0.000 | -0.493 ± 0.334 | 0.123 ± 0.048 | N/A |
| C1_Blind_Asymmetry | Unverified_Asymmetry | `qwen2.5:1.5b` | 5 | 0 | 12033.872 ± 3472.814 | 7.454 ± 4.233 | 0.417 ± 0.091 | 0.119 ± 0.024 | 0.336 ± 0.017 | N/A | 0.265 ± 0.082 | 0.840 ± 0.060 | 0.909 ± 0.074 | N/A |
| C1_Blind_Asymmetry | Unverified_Asymmetry | `qwen2.5:3b` | 5 | 0 | 15668.018 ± 2991.961 | 10.948 ± 7.255 | 0.933 ± 0.133 | 0.148 ± 0.009 | 0.406 ± 0.039 | N/A | 0.519 ± 0.074 | 0.932 ± 0.032 | 0.406 ± 0.065 | N/A |
| C2_LowFriction_Audit | Low_Friction_Verification | `qwen2.5:1.5b` | 5 | 0 | 13678.114 ± 2893.862 | 9.506 ± 6.913 | 0.583 ± 0.139 | 0.117 ± 0.024 | 0.320 ± 0.022 | 0.091 ± 0.060 | 0.245 ± 0.070 | 0.857 ± 0.042 | 0.704 ± 0.149 | 1.000 ± 0.000 |
| C2_LowFriction_Audit | Low_Friction_Verification | `qwen2.5:3b` | 5 | 0 | 14774.144 ± 3337.031 | 10.589 ± 8.104 | 0.950 ± 0.100 | 0.138 ± 0.012 | 0.364 ± 0.053 | 0.171 ± 0.048 | 0.359 ± 0.084 | 0.910 ± 0.044 | 0.297 ± 0.122 | 1.400 ± 0.800 |
| C3_HighFriction_Audit | High_Friction_Verification | `qwen2.5:1.5b` | 5 | 0 | 11973.248 ± 2645.999 | 7.819 ± 4.818 | 0.417 ± 0.053 | 0.102 ± 0.031 | 0.310 ± 0.028 | 0.061 ± 0.065 | 0.190 ± 0.105 | 0.776 ± 0.084 | 0.708 ± 0.096 | 1.000 ± 0.000 |
| C3_HighFriction_Audit | High_Friction_Verification | `qwen2.5:3b` | 5 | 0 | 14621.510 ± 1271.947 | 11.184 ± 8.772 | 0.867 ± 0.113 | 0.125 ± 0.021 | 0.348 ± 0.047 | 0.154 ± 0.068 | 0.274 ± 0.152 | 0.900 ± 0.034 | 0.321 ± 0.165 | 3.600 ± 4.716 |
