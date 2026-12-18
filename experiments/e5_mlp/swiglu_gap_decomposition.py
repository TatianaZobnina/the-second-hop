"""Decompose the scalar-envelope slack for the SwiGLU bound comparison."""
import json
import math
import statistics


def coordinate_recurrence(layer_rows, H):
    p = pprime = theta = 0.0
    out = []
    for row in layer_rows:
        K, Kpaper, O = row["K_cap"], row["Kpaper_cap"], row["O_cap"]
        m, c, Omlp = row["m_cap"], row["c_cap"], row["Omlp_cap"]
        d, f = H * Kpaper, H * K
        p_att = (1 + d) * p + d * O
        pprime_att = (1 + 2 * d) * pprime + d * theta + 13 * H * K * O * (p + O)
        theta_parts = {
            "theta_carry": (1 + m) * (1 + d) * theta,
            "pprime_to_theta": (1 + m) * d * pprime,
            "attention_injection": (1 + m) * 10 * f * (p + O) ** 2,
            "swiglu_curvature": c * p_att ** 2,
        }
        p_new = (1 + m) * p_att
        pprime_new = (1 + m) * pprime_att + 2 * c * Omlp * p_att
        theta_new = sum(theta_parts.values())

        e, g = f * O, c * Omlp
        base_terms = [1, 1 + 2 * d, 1 + 3 * d + 26 * e,
                      0, 1 + 2 * d + 40 * f, 0]
        curvature_terms = [0, 0, 0, 2 * g * (1 + 2 * d), 0,
                           c * (1 + 2 * d) ** 2]
        lip_increments = [0, m * base_terms[1], m * base_terms[2], 0,
                          m * base_terms[4], 0]
        factor_terms = [base_terms[i] + lip_increments[i] + curvature_terms[i]
                        for i in range(6)]
        out.append({
            "layer": row["layer"], "A": row["A_cap"],
            "A_terms": factor_terms,
            "A_components": {
                "constant_and_attention_base": sum(base_terms),
                "SwiGLU_lipschitz_increment": sum(lip_increments),
                "SwiGLU_curvature_terms": sum(curvature_terms),
            },
            "p": p_new, "pprime": pprime_new, "theta": theta_new,
            "theta_update_components": theta_parts,
        })
        p, pprime, theta = p_new, pprime_new, theta_new
    return out


def main():
    in_path = "experiments/e5_mlp/swiglu_bound_compare_results.jsonl"
    out_path = "experiments/e5_mlp/swiglu_gap_decomposition.json"
    rows = [json.loads(line) for line in open(in_path, encoding="utf-8")]
    result = []
    for case in sorted({x["case"] for x in rows}):
        group = [x for x in rows if x["case"] == case and x["N"] == 1024]
        representative = group[0]
        theorem = representative["theorem"]
        H = representative["H"]
        coordinates = coordinate_recurrence(theorem["layers"], H)
        theta_paper = coordinates[-1]["theta"]
        theta_scalar_log = theorem["log10_theta_layerwise"]
        log_theta_paper = math.log10(theta_paper)
        log_b0 = math.log10(theorem["caps"]["B0"])
        L = representative["L"]
        b0_component = (2 ** L) * log_b0
        factor_components = [
            (2 ** (L - 1 - x["layer"])) * math.log10(x["A"])
            for x in coordinates
        ]
        actual_median = statistics.median(x["mixed_difference_final"] for x in group)
        delta = theorem["delta_max"]
        common_log_scale = (math.log10(16) + 2 * delta / math.log(10)
                            - 2 * math.log10(1024))
        scalarization_gap = theta_scalar_log - log_theta_paper
        paper_to_actual_gap = log_theta_paper + common_log_scale - math.log10(actual_median)
        result.append({
            "case": case,
            "N": 1024,
            "length_hypothesis_met": representative["length_hypothesis_met"],
            "log10_N_min": theorem["log10_N_min"],
            "actual_mixed_difference_median": actual_median,
            "theta_paper_coordinate_recurrence": theta_paper,
            "log10_theta_paper_coordinate_recurrence": log_theta_paper,
            "log10_theta_scalar_envelope": theta_scalar_log,
            "scalarization_gap_orders": scalarization_gap,
            "b0_contribution_to_scalar_log10_theta": b0_component,
            "weighted_log10_A_contributions": factor_components,
            "coordinate_bound_over_actual_orders": paper_to_actual_gap,
            "total_scalar_bound_over_actual_orders": scalarization_gap + paper_to_actual_gap,
            "common_log10_scale_16_exp2Delta_over_N2": common_log_scale,
            "layer_breakdown": coordinates,
        })

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "method": "evaluate Lean's coordinate recurrence on the same finite-depth coefficient caps; compare with scalar E recurrence and actual medians",
            "cases": result,
            "caveat": "ablation/decomposition diagnoses slack; only the formal inequalities themselves certify a universal theorem",
        }, f, indent=2)
        f.write("\n")
    print("saved decomposition to", out_path)
    for x in result:
        print(x["case"],
              f"length_ok={x['length_hypothesis_met']}",
              f"log10(theta_paper)={x['log10_theta_paper_coordinate_recurrence']:.3f}",
              f"log10(theta_scalar)={x['log10_theta_scalar_envelope']:.3f}",
              f"scalarization_gap={x['scalarization_gap_orders']:.3f}",
              f"paper_bound_vs_actual={x['coordinate_bound_over_actual_orders']:.3f}",
              f"total_gap={x['total_scalar_bound_over_actual_orders']:.3f}")
        print("  B0 log contribution:", f"{x['b0_contribution_to_scalar_log10_theta']:.3f}",
              "weighted log A:", [round(v, 3) for v in x["weighted_log10_A_contributions"]])
        for layer in x["layer_breakdown"]:
            print(f"  layer {layer['layer']}: A={layer['A']:.4g}, "
                  f"A components={layer['A_components']}, "
                  f"theta update={layer['theta_update_components']}")


if __name__ == "__main__":
    main()
