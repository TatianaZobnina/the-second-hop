"""Recompute the SwiGLU scaling experiment from check_l72_mlp.py only.

For each N, run the same random decoder designs and report the median of
||D_S D_T h_{i*}|| at the final position. This is a numerical experiment,
not a proof or a check of the theorem's length hypothesis.
"""
import argparse
import json
import math
import numpy as np


def sn(matrix):
    return np.linalg.norm(matrix, 2)


def scaled_matrix(rng, d, target):
    matrix = rng.normal(size=(d, d))
    return matrix * (target / sn(matrix))


def make_swiglu(rng, d, hidden, lip_target):
    W1 = rng.normal(size=(hidden, d))
    W2 = rng.normal(size=(d, hidden))
    W3 = rng.normal(size=(hidden, d))
    for W in (W1, W2, W3):
        W *= lip_target ** (1 / 3) / sn(W)
    silu = lambda z: z / (1 + np.exp(-z))
    f = lambda X: (silu(X @ W1.T) * (X @ W3.T)) @ W2.T
    return f


def run(N, d, depth, heads, beta, value_norm, mlp_target, seed, observe=None,
        before_attention=None, observe_mlp=None):
    rng = np.random.default_rng(seed)
    vocab = 200
    embeddings = rng.normal(size=(vocab, d))
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    layers = []
    for _ in range(depth):
        attention = []
        for _ in range(heads):
            B = scaled_matrix(rng, d, beta)
            V = scaled_matrix(rng, d, value_norm)
            attention.append((B, V))
        layers.append((attention, make_swiglu(rng, d, 2 * d, mlp_target)))

    tokens = rng.integers(0, vocab, size=N)
    half = N // 2
    s, t1, t2 = rng.choice(np.arange(half, N - 1), 3, replace=False)

    def input_for(a, b):
        current = tokens.copy()
        if a:
            current[s] = (current[s] + 1) % vocab
        if b:
            current[t1] = (current[t1] + 7) % vocab
            current[t2] = (current[t2] + 13) % vocab
        return embeddings[current]

    states = {(a, b): input_for(a, b)
              for a in (0, 1) for b in (0, 1)}
    causal_mask = np.tril(np.ones((N, N), dtype=bool))
    if observe is not None:
        observe("input", states, [s], [t1, t2])
    for i, (attention, mlp) in enumerate(layers):
        if before_attention is not None:
            before_attention(i, states, attention, [s], [t1, t2])
        intermediate = {}
        outputs = [{} for _ in attention]
        for corner, x in states.items():
            y = x.copy()
            for h, (B, V) in enumerate(attention):
                logits = x @ B @ x.T
                logits = np.where(causal_mask, logits, -np.inf)
                logits -= logits.max(axis=1, keepdims=True)
                weights = np.exp(logits)
                weights /= weights.sum(axis=1, keepdims=True)
                head = weights @ (x @ V.T)
                y += head
                if observe is not None:
                    outputs[h][corner] = head
            if observe is not None:
                intermediate[corner] = y
            states[corner] = y + mlp(y)
        if observe is not None:
            for h, output in enumerate(outputs):
                observe(f"head{i}_{h}", output, [s], [t1, t2])
            observe(f"att{i}", intermediate, [s], [t1, t2])
            observe(f"mlp{i}", states, [s], [t1, t2])
        if observe_mlp is not None:
            observe_mlp(i, mlp)

    mixed = states[(1, 1)] - states[(1, 0)] - states[(0, 1)] + states[(0, 0)]
    return float(np.linalg.norm(mixed[N - 1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", default="64,128,256,512,1024")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--out", default="experiments/e5_mlp/swiglu_scaling_results.jsonl")
    parser.add_argument("--summary", default="experiments/e5_mlp/swiglu_scaling_summary.json")
    args = parser.parse_args()
    ns = [int(x) for x in args.ns.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]

    rows = []
    medians = []
    for N in ns:
        values = []
        for seed in seeds:
            value = run(N, 8, 2, 2, 1.0, 0.5, 1.0, seed)
            values.append(value)
            rows.append({
                "activation": "SwiGLU", "N": N, "seed": seed,
                "d": 8, "L": 2, "H": 2, "beta": 1.0, "R": 0.5,
                "mlp_target": 1.0, "mixed_difference_final": value,
            })
        medians.append(float(np.median(values)))

    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    slope = math.log(medians[-1] / medians[0]) / math.log(ns[-1] / ns[0])
    final_slope = math.log(medians[-1] / medians[-2]) / math.log(ns[-1] / ns[-2])
    summary = {
        "activation": "SwiGLU", "settings": {"d": 8, "L": 2, "H": 2,
            "beta": 1.0, "R": 0.5, "mlp_target": 1.0, "seeds": seeds},
        "N": ns, "median_mixed_difference_final": medians,
        "slope_first_to_last": slope, "slope_last_doubling": final_slope,
        "interpretation": "float64 numerical experiment; not a theorem proof",
    }
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    for N, value in zip(ns, medians):
        print(f"SwiGLU N={N:4d}: median ||D_S D_T h_i*|| = {value:.8e}")
    print(f"slope {ns[0]}–{ns[-1]}: {slope:.3f}")
    print(f"slope last doubling: {final_slope:.3f}")
    print(f"saved {len(rows)} runs to {args.out} and summary to {args.summary}")


if __name__ == "__main__":
    main()
