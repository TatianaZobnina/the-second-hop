# How large is the explicit SwiGLU bound?

[Русский](swiglu_bound_scale_review.ru.md)

> Historical record as of 18 December 2026. Some early experiments and working files remain in the private archive. See the [README](README.md) for current results and commands.

Reviewed on 11 December 2026.

## One complete layer

In `SwiGLU.lean`, `swigluPaperStepQuadraticFactor` specializes `smoothMLPPaperStepQuadraticFactor` with the following SwiGLU derivative bounds.

```math
\begin{aligned}
&m_i=2.1\,\Vert W_{1,i}\Vert \Vert W_{2,i}\Vert \Vert W_{3,i}\Vert r_i,\\
&c_i=\Vert W_{1,i}\Vert \Vert W_{2,i}\Vert \Vert W_{3,i}\Vert
    (2.2+0.5\Vert W_{1,i}\Vert r_i).
\end{aligned}
```

They agree with `formal_model.tex` for $`r_i=\tilde\rho_i`$. The ball must cover the MLP input. A larger radius requires control on a larger set and can increase the bound. The factor also uses $`H_i,K_i,K'_i,O_i,O_{\mathrm{mlp},i}`$ from attention. This calculation covers attention followed by SwiGLU. The earlier GELU runs do not establish these constants.

The six nonnegative terms define $`A_i`$. If $`B\ge1`$ bounds $`O_i`$ and the three incoming coordinates $`(p,p',\theta)`$, each outgoing coordinate is bounded by $`A_iB^2`$. The scalar iteration starts at $`E_0=B_0`$. Replacing every factor by $`168M^5`$ requires uniform bounds with $`M\ge1`$.

The result requires local radii, weight bounds and nonnegative attention bounds on the actual layers. The margin theorem also assumes `hSolve`, meaning that the model solves pointer chasing. Lean establishes the implication. The magnitude of the constants depends on the network.

## Uniform bound at finite depth

Define

```math
\begin{aligned}
&Q=(1+2.1W^3r_0)(1+H_0R_0),\\
&S=Q^L\rho_0,
\end{aligned}
```

Take $`B_0=2S`$ and the maximum of eight nonnegative quantities

```math
M=\max\{1,H_0,K_{\max},K'_{\max},2S,m_{\max},c_{\max},\widetilde\rho_{\max}\},
```

where

```math
\begin{aligned}
&K_{\max}=4R_0\beta_0S(1+2\beta_0S^2),\\
&K'_{\max}=2R_0(1+2\beta_0S^2),
\end{aligned}
```

```math
\begin{aligned}
&m_{\max}=2.1W^3r_0,\\
&c_{\max}=W^3(2.2+0.5Wr_0),\\
&\widetilde\rho_{\max}=S+H_0R_0S.
\end{aligned}
```

The uniform upper bound $`U_L`$ satisfies

```math
\begin{aligned}
\theta_L &\le U_L=(168M^5)^{2^L-1}(2S)^{2^L},\\
\log_{10}U_L &=(2^L-1)(\log_{10}168+5\log_{10}M)\\
&\quad+2^L\log_{10}(2S).
\end{aligned}
```

For fixed caps and positive initial radius, $`Q>1`$ gives $`S=Q^L\rho_0`$ and $`M\ge2S`$. Thus $`\log_{10}U_L=\Theta(L2^L)`$. For $`Q=1`$ the logarithm grows as $`\Theta(2^L)`$ under the stated initial conditions. This double exponential describes the bound. It gives no matching lower bound on $`\theta_L`$.

## Layerwise bound

Using the actual factors in $`E_{i+1}=A_iE_i^2`$ gives the exact product proved in Lean

```math
E_L=\left(\prod_{i=0}^{L-1}A_i^{2^{L-1-i}}\right)B_0^{2^L}.
```

Taking logarithms for positive factors gives

```math
\log_{10} E_L=\sum_{i=0}^{L-1}2^{L-1-i}\log_{10}A_i+2^L\log_{10}B_0.
```

The basic-layer result keeps $`S=Q^L\rho_0`$ and $`B_0=2S`$ while retaining the variation between layers.

## Synthetic SwiGLU networks

In `experiments/e5_mlp/` the historical script `swiglu_layerwise.py` repeated the design of `check_l72_mlp.py` for $`N\in\{64,128,256,512,1024\}`$, seeds 0–7, $`L=H=2`$, $`\beta=1`$, $`R=0.5`$ and target MLP norm 1. Random weights were normalized to prescribed operator norms. The record `swiglu_layerwise_results.jsonl` contained spectral norms and layer factors.

With $`A_0\approx6.68\times10^3`$ and $`A_1\approx2.45\times10^8`$, the result was $`\log_{10}E_L=32.852`$. The uniform cap $`M\approx2.04\times10^{12}`$ gave $`\log_{10}U_L=208.123`$. The gain was **175.27 orders of magnitude**, yet the smaller bound still exceeded $`10^{32}`$. The length condition $`N\ge4\exp(\Delta_{\max})`$ required $`\log_{10}N_{\min}\approx94.55`$. None of these lengths qualified for the margin theorem.

### Measured mixed differences

With dimension 8 and the same settings, `swiglu_scaling.py` recorded eight runs per length. In increasing order of length the medians of $`\Vert D_S D_T h_{i^*}\Vert`$ were $`9.82\times10^{-5}`$, $`3.45\times10^{-5}`$, $`9.00\times10^{-6}`$, $`1.66\times10^{-6}`$ and $`4.28\times10^{-7}`$. The endpoint log–log slope was **−1.960**, with **−1.956** over the last doubling. This is consistent with $`N^{-2}`$ for this family. The finite sample, float64 arithmetic and length restriction limit the inference. The records were `swiglu_scaling_results.jsonl` and `swiglu_scaling_summary.json`.

### Comparison with the theorem

For 40 networks in each regime `swiglu_bound_compare.py` compared the measured difference with $`16E_L\exp(2\Delta)/N^2`$. The factor 8 applies to the margin of a solver after cancellation.

| Regime | Norms $`(\beta ,R,M_{\mathrm{target}})`$ | $`\log_{10} N_{\min}`$ | Median at $`N=1024`$ | Bound at $`N=1024`$ | Bound / median |
|---|---:|---:|---:|---:|---:|
| original | (1, 0.5, 1) | 94.55 | $`4.28\cdot 10^{-7}`$ | $`10^{215.93}`$ | about $`10^{222.30}`$ |
| small norms | (0.05, 0.25, 0.01) | 0.71 | $`1.06\cdot 10^{-8}`$ | about $`2.97\cdot 10^{2}`$ | about $`10^{10.45}`$ |

The first row extrapolates outside the length hypothesis. In the small-norm regime all 40 cases satisfied the length condition and fell below the bound. The gap of roughly ten orders of magnitude limits its numerical usefulness.

### Where the gap comes from

At $`N=1024`$, `swiglu_gap_decomposition.py` evaluated the three coordinates directly from the layer bounds and compared them with the scalar iteration.

| Contribution | Orders of magnitude |
|---|---:|
| Scalar bound versus coordinate $`\theta`$ of the recurrence | 5.186 |
| Coordinate recurrence versus median including $`16e^{2\Delta }/N^{2}`$ | 5.261 |
| Total scalar bound versus median | 10.447 |

The initial radius contributes 2.778 decades to $`\log_{10}E_L`$ and the weighted factors contribute 2.721 and 1.582. Attention accounts for about 94–95% of the factors, the SwiGLU Lipschitz increment for 3–4.5% and explicit curvature for about 2%. In the last update of $`\theta`$, attention generates about 74%, propagation accounts for 14%, coupling to $`p'`$ for 10% and current SwiGLU curvature for 2.5%.

Scalar reduction and the looseness of the coordinate estimates account for comparable losses. The breakdown in `swiglu_gap_decomposition.json` does not justify deleting any term from the universal bound.

## Illustrative scenarios

Take $`H_0=2`$, $`R_0=W=r_0=\rho_0=1`$ and two choices of $`\beta_0`$. The radius bound gives a sufficient cap $`\Delta_{\rm cap}=2\beta_0(Q^{L-1}\rho_0)^2`$. The table uses the real threshold $`N_{\min}=4\exp(\Delta_{\rm cap})`$. The sum columns describe the older choice of cap and the maximum columns the Lean corollary.

| $`\beta _0`$ | $`L`$ | $`S`$ | $`M_{\mathrm{sum}}`$ | $`M_{\mathrm{max}}`$ | $`\log_{10} U_{\mathrm{sum}}`$ | $`\log_{10} U_{\mathrm{max}}`$ | $`\Delta _{\mathrm{cap}}`$ | $`\log_{10} N_{\min}`$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 9.3 | 6.87·10³ | 6.47·10³ | 23.95 | 23.82 | 2 | 1.47 |
| 1 | 2 | 86.49 | 5.21·10⁶ | 5.18·10⁶ | 116.38 | 116.34 | 172.98 | 75.73 |
| 1 | 3 | 804.36 | 4.17·10⁹ | 4.16·10⁹ | 377.92 | 377.91 | 14961.04 | 6498.10 |
| 0.01 | 1 | 9.3 | 60.8 | 27.9 | 13.68 | 11.99 | 0.02 | 0.61 |
| 0.01 | 2 | 86.49 | 1.26·10³ | 521 | 62.15 | 56.38 | 1.7298 | 1.35 |
| 0.01 | 3 | 804.36 | 4.46·10⁵ | 4.16·10⁵ | 238.96 | 237.91 | 149.61 | 65.58 |

For $`N\ge4\exp(\Delta)`$ the margin multiplier $`8\exp(2\Delta)/N^2`$ is at most $`1/2`$. Even half the envelope can be very large for $`\beta_0=0.01`$. For $`\beta_0=1`$ the sufficient length itself is impractical by depth two.

## Relation to the early manuscript

For lengths 64–1024, `summary_en.tex` reported worst-case gaps of roughly $`10^{10}`$ to $`10^{40}`$ and instance-specific gaps around $`2\times10^4`$ for the construction and $`3\times10^5`$ to $`4\times10^6`$ for random networks. The aggregates lack the original network parameters. This separate experiment cannot reproduce those particular ratios.

## Recommendation

Keep the layer coefficients and both envelopes. Recover the exact network parameters before attempting to reproduce the earlier ratios. That question concerns experimental reproducibility. The Lean proof already covers the change from a sum to a maximum and the layerwise product.
