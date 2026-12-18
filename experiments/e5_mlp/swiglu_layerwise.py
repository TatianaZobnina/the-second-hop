"""Reproduce the SwiGLU scaling designs and compare layerwise/uniform theta bounds.

The network generation order matches check_l72_mlp.py: token embeddings consume
the first RNG draws, followed by per-layer attention matrices and SwiGLU weights.
Only layerwise norms/caps are serialized; all raw matrices are regenerated from
the recorded seed and configuration.
"""
import argparse
import json
import math
import numpy as np


def specnorm(a):
    return float(np.linalg.norm(a, 2))


def step_factor(H, K, Kpaper, O, m, c, Omlp):
    d = H * Kpaper
    f = H * K
    e = f * O
    g = c * Omlp
    return (
        1 + (1 + m) * (1 + 2 * d)
        + (1 + m) * (1 + 3 * d + 26 * e)
        + 2 * g * (1 + 2 * d)
        + (1 + m) * (1 + 2 * d + 40 * f)
        + c * (1 + 2 * d) ** 2
    )


def sample(seed, N, d=8, L=2, H=2, beta=1.0, R=0.5, M_target=1.0):
    rng = np.random.default_rng(seed)
    rng.normal(size=(200, d))  # same embedding draw as check_l72_mlp.py
    layers = []
    for _ in range(L):
        attn = []
        for _ in range(H):
            B = rng.normal(size=(d, d))
            V = rng.normal(size=(d, d))
            B *= beta / specnorm(B)
            V *= R / specnorm(V)
            attn.append((specnorm(B), specnorm(V)))
        W1 = rng.normal(size=(2 * d, d))
        W2 = rng.normal(size=(d, 2 * d))
        W3 = rng.normal(size=(2 * d, d))
        for W in (W1, W2, W3):
            W *= M_target ** (1 / 3) / specnorm(W)
        layers.append({
            "heads": attn,
            "W1": specnorm(W1), "W2": specnorm(W2), "W3": specnorm(W3),
        })

    # Actual scalar radii and per-layer paper coefficients for this generated net.
    rho = 1.0
    records = []
    for i, layer in enumerate(layers):
        H_i = len(layer["heads"])
        R_i = max(v for _, v in layer["heads"])
        beta_i = max(b for b, _ in layer["heads"])
        rt = (1 + H_i * R_i) * rho
        w1, w2, w3 = layer["W1"], layer["W2"], layer["W3"]
        m = 2.1 * w1 * w2 * w3 * rt
        c = w1 * w2 * w3 * (2.2 + 0.5 * w1 * rt)
        K = 4 * R_i * beta_i * rho * (1 + 2 * beta_i * rho ** 2)
        Kpaper = 2 * R_i * (1 + 2 * beta_i * rho ** 2)
        O = 2 * rho
        Omlp = rt
        A = step_factor(H_i, K, Kpaper, O, m, c, Omlp)
        delta = 2 * beta_i * rho ** 2
        records.append({
            "layer": i, "heads": H_i, "beta_max": beta_i, "R_max": R_i,
            "rho_in": rho, "r_mlp": rt,
            "W1_opnorm": w1, "W2_opnorm": w2, "W3_opnorm": w3,
            "m_lip": m, "c_curvature": c, "K": K, "Kpaper": Kpaper,
            "O": O, "Omlp": Omlp, "A": A, "delta": delta,
        })
        rho = (1 + m) * rt

    # Use caps from this generated network to instantiate the basic uniform theorem.
    W = max(max(x[k] for k in ("W1", "W2", "W3")) for x in layers)
    r0 = max(x["r_mlp"] for x in records)
    H0 = H
    R0 = max(x["R_max"] for x in records)
    beta0 = max(x["beta_max"] for x in records)
    Q = (1 + 2.1 * W ** 3 * r0) * (1 + H0 * R0)
    S = Q ** L
    B0 = 2 * S
    Kcap = 4 * R0 * beta0 * S * (1 + 2 * beta0 * S ** 2)
    Kpcap = 2 * R0 * (1 + 2 * beta0 * S ** 2)
    Mcap = max(
        1.0, H0, Kcap, Kpcap, 2 * S, 2.1 * W ** 3 * r0,
        W ** 3 * (2.2 + 0.5 * W * r0), S + H0 * R0 * S,
    )
    A_uniform = 168 * Mcap ** 5
    delta_max = max(row["delta"] for row in records)
    log10_N_min = math.log10(4) + delta_max / math.log(10)
    log10_layerwise = (2 ** L) * math.log10(B0) + sum(
        (2 ** (L - 1 - i)) * math.log10(row["A"]) for i, row in enumerate(records)
    )
    log10_uniform = (2 ** L - 1) * math.log10(A_uniform) + (2 ** L) * math.log10(B0)
    return {
        "seed": seed, "N": N, "d": d, "L": L, "H": H,
        "beta_target": beta, "R_target": R, "M_target": M_target,
        "rho0": 1.0, "layers": records,
        "caps": {"W": W, "r0": r0, "H0": H0, "R0": R0,
                 "beta0": beta0, "Q": Q, "S": S, "B0": B0,
                 "M_uniform": Mcap, "A_uniform": A_uniform},
        "log10_theta_layerwise": log10_layerwise,
        "log10_theta_uniform": log10_uniform,
        "uniform_over_layerwise_orders": log10_uniform - log10_layerwise,
        "delta_max": delta_max, "log10_N_min_for_margin_hypothesis": log10_N_min,
        "margin_length_hypothesis_met": N >= 4 * math.exp(delta_max),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="experiments/e5_mlp/swiglu_layerwise_results.jsonl")
    parser.add_argument("--ns", default="64,128,256,512,1024")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7")
    args = parser.parse_args()
    ns = [int(x) for x in args.ns.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    rows = [sample(seed, n) for n in ns for seed in seeds]
    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    gaps = [r["uniform_over_layerwise_orders"] for r in rows]
    print(f"wrote {len(rows)} SwiGLU layer records to {args.out}")
    print("log10(theta_uniform/theta_layerwise) orders:",
          f"min={min(gaps):.3f}", f"median={float(np.median(gaps)):.3f}",
          f"max={max(gaps):.3f}")
    print("layerwise log10(theta):", f"min={min(r['log10_theta_layerwise'] for r in rows):.3f}",
          f"median={float(np.median([r['log10_theta_layerwise'] for r in rows])):.3f}",
          f"max={max(r['log10_theta_layerwise'] for r in rows):.3f}")
    print("log10(N_min) for margin hypothesis:",
          f"min={min(r['log10_N_min_for_margin_hypothesis'] for r in rows):.3f}",
          f"max={max(r['log10_N_min_for_margin_hypothesis'] for r in rows):.3f}")


if __name__ == "__main__":
    main()
