"""Compare measured SwiGLU mixed differences with the theorem envelope.

This compares like quantities: the mixed-difference bound is
16 theta exp(2 Delta)/N^2 when abar=2 exp(Delta)/N and mu=2. The paper's
8 theta ... bound is for PC classification margin, and applies only to a
network that solves the task.
"""
import argparse
import json
import math
import numpy as np

from swiglu_layerwise import step_factor
from swiglu_scaling import run


def theorem_caps(depth, heads, beta_target, value_target, mlp_target):
    # Inflate numerical targets slightly so rounded spectral norms remain below
    # the caps used by the analytic recurrence.
    eps = 1e-12
    beta = beta_target * (1 + eps)
    value = value_target * (1 + eps)
    W = mlp_target ** (1 / 3) * (1 + eps)
    rho = 1.0
    layers = []
    for i in range(depth):
        r_mlp = (1 + heads * value) * rho
        m = 2.1 * W ** 3 * r_mlp
        c = W ** 3 * (2.2 + 0.5 * W * r_mlp)
        K = 4 * value * beta * rho * (1 + 2 * beta * rho ** 2)
        Kpaper = 2 * value * (1 + 2 * beta * rho ** 2)
        O = 2 * rho
        Omlp = r_mlp
        A = step_factor(heads, K, Kpaper, O, m, c, Omlp)
        delta = 2 * beta * rho ** 2
        layers.append({"layer": i, "rho_in_cap": rho, "r_mlp_cap": r_mlp,
                       "m_cap": m, "c_cap": c, "K_cap": K,
                       "Kpaper_cap": Kpaper, "O_cap": O,
                       "Omlp_cap": Omlp, "A_cap": A, "delta_cap": delta})
        rho = (1 + m) * r_mlp

    r0 = max(x["r_mlp_cap"] for x in layers)
    Q = (1 + 2.1 * W ** 3 * r0) * (1 + heads * value)
    S = Q ** depth
    B0 = 2 * S
    Kcap = 4 * value * beta * S * (1 + 2 * beta * S ** 2)
    Kpcap = 2 * value * (1 + 2 * beta * S ** 2)
    M = max(1.0, heads, Kcap, Kpcap, 2 * S,
            2.1 * W ** 3 * r0,
            W ** 3 * (2.2 + 0.5 * W * r0),
            S + heads * value * S)
    log10_theta_layerwise = 2 ** depth * math.log10(B0)
    log10_theta_layerwise += sum(
        2 ** (depth - 1 - i) * math.log10(x["A_cap"])
        for i, x in enumerate(layers)
    )
    A_uniform = 168 * M ** 5
    log10_theta_uniform = ((2 ** depth - 1) * math.log10(A_uniform)
                          + 2 ** depth * math.log10(B0))
    delta_max = max(x["delta_cap"] for x in layers)
    return {
        "layers": layers,
        "caps": {"W": W, "r0": r0, "H0": heads, "R0": value,
                 "beta0": beta, "Q": Q, "S": S, "B0": B0,
                 "M_uniform": M, "A_uniform": A_uniform},
        "log10_theta_layerwise": log10_theta_layerwise,
        "log10_theta_uniform": log10_theta_uniform,
        "delta_max": delta_max,
        "log10_N_min": math.log10(4) + delta_max / math.log(10),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", default="64,128,256,512,1024")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--out", default="experiments/e5_mlp/swiglu_bound_compare_results.jsonl")
    parser.add_argument("--summary", default="experiments/e5_mlp/swiglu_bound_compare_summary.json")
    args = parser.parse_args()
    ns = [int(x) for x in args.ns.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    # First case reproduces the original scaling setup. Second reduces the
    # norm budgets so the theorem's finite-length premise holds for all N here.
    cases = [
        {"name": "original", "beta": 1.0, "R": 0.5, "mlp_target": 1.0},
        {"name": "margin_hypothesis_satisfied", "beta": 0.05,
         "R": 0.25, "mlp_target": 0.01},
    ]
    rows = []
    summaries = []
    for case in cases:
        per_N = []
        for N in ns:
            cap_data = theorem_caps(2, 2, case["beta"], case["R"], case["mlp_target"])
            values = []
            for seed in seeds:
                actual = run(N, 8, 2, 2, case["beta"], case["R"],
                             case["mlp_target"], seed)
                log10_mixed_bound = (
                    cap_data["log10_theta_layerwise"] + math.log10(16)
                    + 2 * cap_data["delta_max"] / math.log(10)
                    - 2 * math.log10(N)
                )
                log10_margin_bound = log10_mixed_bound - math.log10(2)  # 8 versus 16
                row = {
                    "case": case["name"], "N": N, "seed": seed,
                    "d": 8, "L": 2, "H": 2, **case,
                    "mixed_difference_final": actual,
                    "log10_mixed_difference_bound": log10_mixed_bound,
                    "log10_bound_over_actual": log10_mixed_bound - math.log10(actual),
                    "log10_pc_margin_bound_if_task_solved": log10_margin_bound,
                    "length_hypothesis_met": math.log10(N) >= cap_data["log10_N_min"],
                    "theorem": cap_data,
                }
                rows.append(row)
                values.append(actual)
            per_N.append({"N": N, "median_mixed_difference": float(np.median(values)),
                          "log10_bound_over_actual_median": float(np.median([
                              x["log10_bound_over_actual"] for x in rows[-len(seeds):]
                          ])),
                          "length_hypothesis_met": rows[-1]["length_hypothesis_met"]})
        summaries.append({"case": case, "per_N": per_N,
                          "log10_N_min": theorem_caps(2, 2, case["beta"], case["R"],
                                                     case["mlp_target"])["log10_N_min"]})

    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump({"settings": {"d": 8, "L": 2, "H": 2, "seeds": seeds,
                               "N": ns}, "cases": summaries,
                   "mixed_difference_bound": "16 * theta * exp(2 Delta) / N^2",
                   "pc_margin_bound": "8 * theta * exp(2 Delta) / N^2; requires task solved",
                   "arithmetic": "float64; numerical experiment, not proof"}, f, indent=2)
        f.write("\n")
    print(f"saved {len(rows)} runs to {args.out}")
    for summary in summaries:
        print(summary["case"]["name"],
              f"log10(N_min)={summary['log10_N_min']:.3f}")
        for item in summary["per_N"]:
            print(f"  N={item['N']:4d} median={item['median_mixed_difference']:.8e} "
                  f"bound/actual=10^{item['log10_bound_over_actual_median']:.2f} "
                  f"length_ok={item['length_hypothesis_met']}")


if __name__ == "__main__":
    main()
