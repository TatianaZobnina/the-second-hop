# Comparing the manuscript with the Lean formalization

[Русский](article_lean_conformance_audit.ru.md)

> Historical record as of 18 December 2026. Some early experiments and working files remain in the private archive. See the [README](README.md) for current results and commands.

> Numbers refer to the early manuscript. Here Proposition 3 concerns the logit range and Proposition 9 covers ReLU. In the current paper the polynomial ReLU construction is Proposition 3. See the [proof index](PROOFS.md).

## Aim

Compare hypotheses, definitions, conclusions and constants. Trace every claim of formal verification to a specific declaration.

## Update after the first pass, 11 December 2026

The early assessment of Theorem 10 below has been superseded. The smooth branch in `Math/AttentionHead/MLPResidual.lean` and the finite PC adapter in `Math/AttentionHead/MLPFiniteDepth.lean` now yield `pcSmoothMLPDecoder_margin_bound_finite`.

### The finite interface for Theorem 10

| Manuscript | Lean | Assessment |
|---|---|---|
| $`h_i=u_i+f_\ell (u_i)`$ at each position after attention | `CausalSmoothMLPLayer`, `causalSmoothMLPLayerMap` | Matches |
| $`f_\ell (0)=0`$ | Required field `SmoothResidualMLP.map_zero` | Explicit |
| $`C^{2}`$, $`\Vert Df\Vert \le M`$, $`\Vert D^{2}f\Vert \le M'`$ on the ball of radius $`\widetilde{\rho }`$ | Local fields `smoothAt`, `deriv_bound`, `second_deriv_action_bound`. The condition `hMLPradius` ensures coverage of $`\widetilde{\rho }`$. | The second derivative is bounded on pairs of directions. |
| Radius $`\rho _\ell =(1+M_\ell )\widetilde{\rho }_\ell`$ | `FiniteCausalSmoothMLPData.hRadiusStep` | Matches |
| `recmlp` and $`\theta _L`$ | `smoothMLPPaperRecurrence` uses empty layers beyond $`L`$. | Same order and coefficients. Head counts may vary instead of being fixed at $`H`$. |
| $`\bar a=2 \exp (\Delta )/N`$, $`\mu \bar a\le 1`$ and late groups | From `hLength`, `hDelta` and the canonical late square with $`N=n+1`$ | Matches with explicit casts |
| Margin | `pcSmoothMLPDecoder_margin_bound_finite` | Exactly $`\gamma \le 8 \theta _L \exp (2\Delta )/N^{2}`$ |
| Finite depth | `FiniteCausalSmoothMLPData`. Beyond $`L`$ use $`R=\beta =0`$, no heads, $`f=0`$, $`M=M'=0`$, $`\rho =\rho _L`$. | Only real layers require hypotheses. |

The adapter requires $`0<L`$. Euclidean spaces satisfy `CompleteSpace`. Lean checks the SiLU and SwiGLU derivative constants. The GELU constants remain separate. The extended mixed-difference estimate in `formal_model.tex` follows from `causalSmoothMLPNetworkFourPoint_envelopes_finite` and the pointwise lemma for the third coordinate. The layerwise SwiGLU version avoids a common $`M`$.

## Sources and scope

- Use the publication draft `summary_en.tex` as the primary statement.
- Consult `formal_model/formal_model.tex` for details and compare directly with `summary_en.tex`.
- Trace declarations and imported helpers in `Math/AttentionHead/*.lean` and `Math/FourPoint.lean`.
- A successful build checks proof terms. Coverage and fidelity to the intended architecture need a separate comparison.

## Method

1. Locate the statement, definitions and prerequisite equations.
2. Identify the declaration and proof chain.
3. Compare quantifiers, dimensions, norms, indices, length $`N`$, hypotheses, conclusion and constants.
4. Classify each claim.
   - **Match** for equivalent statements.
   - **Generalization** for wider Lean coverage.
   - **Stronger assumption** for a narrower domain.
   - **Weaker conclusion or discrepancy** for a changed result.
   - **Unformalized** for a missing declaration.
   - **Needs review** for unresolved mathematical equivalence.
5. Record the impact and resolution of every discrepancy.

## Order of review

1. Theorem 7 in `summary_en.tex`, label `thm:2hop`.
2. Lemma 7.2 and coordinates $`p`$, $`p'`$, $`\theta`$.
3. The four PC inputs and cancellation factor `1/2`.
4. One-head derivatives and gradient and Hessian bounds.
5. Theorem 10 and `recmlp`.
6. Other propositions, corollaries and experiments.
7. Final list of claims and evidence.

## Register at the time of review

### Theorem 7

- **Source** · `summary_en.tex`, `thm:2hop`
- **Evidence** · `pcDecoder_margin_bound_finite`, `pcDecoder_theorem7_chain`
- **Status** · Verified

Only the first $`L`$ layers matter.

### Lemma 7.2

- **Source** · `summary_en.tex`, `lem:propag`
- **Evidence** · `causalNetwork_fourPoint_propagation`, `layerRecurrenceSequence`, `causalMaskedLayer_fourPoint_envelope_step`
- **Status** · Verified

See indexing below.

### PC square

- **Source** · `summary_en.tex`
- **Evidence** · `pcBase`, `pcSwitchS/T/ST`, `pcDecoder_margin_le_half_min_of_size`
- **Status** · Verified

Answers $`c_1,c_3,c_3,c_1`$ give factor `1/2`.

### D1–D6

- **Source** · `summary_en.tex`
- **Evidence** · `Query.lean`, `Key.lean`, `GradientHessian.lean`, `HessianBounds.lean`
- **Status** · Verified

See the block comparison.

### Theorem 10

- **Source** · `summary_en.tex`, `thm:smooth`
- **Evidence** · `pcSmoothMLPDecoder_margin_bound_finite`, `pcSwiGLUDecoder_margin_from_basic_layer_caps_layerwise`
- **Status** · Verified

Margin factor $`8 \theta _L \exp (2\Delta )/N^{2}`$.

### Proposition 3

- **Source** · `summary_en.tex`, `prop:Ffree` and `formal_model.tex`, `prop:F-free`
- **Evidence** · Analytic
- **Status** · Outside Lean at review

Query amplification is free in `Fclass`. The one-retrieval comparison needs $`\Delta \ge \ln 2`$. A gap remains for small $`\Delta`$.

### Proposition 9

- **Source** · `summary_en.tex`, `prop:lip`
- **Evidence** · Analytic
- **Status** · Outside Lean at review

Corrected margin $`MR/(4\sqrt 3(N+1))`$ and $`\mathrm{Lip}\le M`$ for a finite ReLU network.

### Instance bounds

- **Source** · `formal_model.tex` §7.5 and `summary_en.tex`
- **Evidence** · Restricted norms
- **Status** · Analytic

Directional D1–D6.

### One retrieval

- **Source** · `summary_en.tex` lines 61–63
- **Evidence** · Earlier work
- **Status** · Background

Separate citation required.

### Experiments

- **Source** · `summary_en.tex` lines 142–144 and 178–188
- **Evidence** · `experiments/e5_mlp/`, `certify_directional_results.jsonl`
- **Status** · Float64

16 designs per row, SVD bases and local GELU bounds on convex hulls. No interval certification.

## First pass

- Identify the architecture `Pzero`.
- Restrict hypotheses to the actual $`L`$ layers.
- Compare the cap $`\Delta`$ with $`\Delta _{\mathrm{max}}`$.
- Check the PC square, coefficients and margin.

## 1. Theorem 7 and Lemma 7.2

### Theorem 7

For `Pzero` of depth $`L`$ with $`H`$ heads per layer, $`n \ge 5`$ and $`N \ge 4 \exp (\Delta _{\mathrm{max}})`$, the claim is

```math
\gamma \le 8 \theta _L \exp (2 \Delta _{\mathrm{max}}) / N^{2}.
```

The proof has four entry points.

- `pcDecoder_margin_bound` proves the PC margin bound directly.
- `pcDecoder_margin_le_half_min_of_size` bounds the margin by half the minimum mixed difference.
- `pcDecoder_half_min_upper_bound_of_size` bounds that quantity from above.
- `pcDecoder_theorem7_chain` combines the two inequalities.

The threshold $`n \ge 5`$ agrees. Lean uses $`n+1`$ for $`N`$ and `hLength : 4 exp Delta ≤ n+1` for the condition involving $`\Delta _{\mathrm{max}}`$. The constant 8, exponential $`\exp (2 \Delta )`$ and denominator $`N^{2}`$ agree. The third component of `layerRecurrenceSequence` is $`\theta`$. Parameters $`H_\ell`$, $`K_\ell = 4 R_\ell \beta _\ell \rho _\ell (1+2 \beta _\ell \rho _\ell ^{2})`$, $`K'_\ell = 2 R_\ell (1+2 \beta _\ell \rho _\ell ^{2})`$ and $`O_\ell =2 \rho _\ell`$ at index $`\ell`$ advance the state from depth $`\ell`$ to $`\ell +1`$.

### Assumptions and adaptations

- `Pzero` uses residual sums of attention heads without an MLP or layer normalization and the causal mask $`j \le i`$.
- `PCMarginCorrect` quantifies over tables $`\pi`$, queries $`s`$ and competing labels $`c`$ with positive margin $`\gamma`$ for `PC_n`. The pair tokens and separate query token have embeddings of norm at most one.
- `hB`, `hV`, `hEmbed` and `hρ₀` encode the norm and initial bounds. The parameters $`\beta`$ and $`R`$ are upper bounds. The paper uses $`\rho _0=1`$ and Lean allows $`\rho _0 \ge 1`$. The step `hRadiusStep` gives $`\rho _{\ell +1}=(1+H_\ell R_\ell )\rho _\ell`$ with the appropriate head count $`H`$.
- For a fixed $`H`$ specialize to $`\mathrm{card}(\mathrm{heads} \ell )=H`$.
- `pcDecoder_margin_bound_finite` requires data only for the first $`L`$ layers.
- `CompleteSpace E` is automatic for $`\mathbb R^d`$.
- Represent each readout of type `E →L[ℝ] ℝ` by `innerSL ℝ w_c` with operator norm bounded by $`\Vert w_c\Vert`$.

Thus `innerSL` provides the paper instance of `pcDecoder_margin_bound_finite`.

### Lemma 7.2

For $`\mu =\max(|S|,|T|)`$ with edit groups $`S,T`$, the paper takes $`\bar a=2 \exp (\Delta _{\mathrm{max}})/N`$ and assumes $`\mu \bar a\le 1`$. The answer bound is $`\theta _L \mu ^{2} \bar a^{2}`$.

In `causalNetwork_fourPoint_propagation` at depth $`n`$, the coordinates $`P`$, $`Q'`$ and $`Q`$ scale by $`\mu \bar a`$, $`\mu \bar a`$ and $`(\mu \bar a)^{2}`$. The lemma `causalNetwork_answer_mixedDiff_bound` applies $`Q`$ outside $`S\cup T`$. The theorem `twoHop_attention_only_margin_bound` uses $`\mu =2`$, $`\bar a=2 \exp (\Delta )/N`$, $`2 \bar a\le 1`$ and $`2 \beta _n \rho _n^{2}\le \Delta`$ to establish `hAlpha`.

Write $`a=\mu \bar a`$.

- $`P_n \le p_n a`$ with $`p_{n+1}=(1+H_n K'_n)p_n+H_n K'_n O_n`$.
- $`Q'_n \le p'_n a`$ with $`p'_{n+1}=(1+2H_n K'_n)p'_n+H_n K'_n \theta _n+13 H_n K_n O_n(p_n+O_n)`$.
- $`Q_n \le \theta _n a^{2}`$ with $`\theta _{n+1}=(1+H_n K'_n)\theta _n+H_n K'_n p'_n+10 H_n K_n(p_n+O_n)^{2}`$.

With $`n=\ell -1`$, transition $`\ell`$ uses the parameters of layer $`\ell`$ and the incoming radius at $`\ell -1`$. The lemma `causalMaskedLayer_fourPoint_envelope_step` supplies the constants 10 and 13 used by `layerRecurrenceSequence`.

A common size bound suffices for $`\mu=\max(\lvert S\rvert,\lvert T\rvert)`$. The condition $`\min(S\cup T)\ge N/2`$ means every $`k\in S`$ and $`k\in T`$ satisfies $`(k.val+1)\ge N/2`$ in one-based numbering.

The proof uses `CompleteSpace E`, indices in `Nat` and the edited inputs $`X^S`$, $`X^T`$ and $`X^{S\cup T}`$.

### Four inputs and cancellation

The base has $`s\mapsto t_1`$, $`t_1\mapsto c_1`$ and $`t_2\mapsto c_3`$. Switching $`S=\{s\}`$ changes $`\pi (s)`$ to $`t_2`$. Switching $`T=\{t_1,t_2\}`$ swaps $`c_1,c_3`$. Under $`c_1\ne c_3`$ the answers are $`c_1,c_3,c_3,c_1`$. The definitions `pcBase`, `pcSwitchS`, `pcSwitchT`, `pcSwitchST` and the lemmas `pcAnswer_fourCorners` and `pcInputSquare_full_locality` verify the answers and token locality. The proof takes $`\pi =\mathrm{id}`$, $`c_1=t_1`$ and $`c_3=t_2`$ with distinct late positions $`s,t_1,t_2`$.

For any admissible square `pcMargin_le_half_mixedDiff` forms $`w=\mathrm{readout}(c_1)-\mathrm{readout}(c_3)`$ with $`\Vert w\Vert \le 2`$ and applies `fourPoint_margin_le_half_mixedNorm`. The signed inequalities give $`4 \gamma \le w(\mathrm{mixedDiff})`$. The operator bound gives $`w(\mathrm{mixedDiff})\le 2\Vert \mathrm{mixedDiff}\Vert`$, hence $`\gamma \le (1/2)\Vert \mathrm{mixedDiff}\Vert`$ with factor `1/2`.

Token edits $`D_S D_T h`$ are represented by `FourPoint.mixedDiff` via `pcFourCornerMixedDiff` with signs $`00 - 10 - 01 + 11`$.

The distinctness requirements and cancellation match. The initial review also called for consistent signs wherever $`D_S D_T`$ occurs.

## 2. D1–D6 and their assembly

In `summary_en.tex`, Step 1, lines 130–142, the logit `BilinearLogit := E →L[ℝ] E →L[ℝ] ℝ` acts as $`q^\top Bx`$. With `V : E →L[ℝ] E`, `output` sums weighted $`V x_k`$ over the visible prefix. Differentiation first separates query $`q`$ from the table $`x`$.

### D1–D6

| Block | Lean | Comparison |
|---|---|---|
| D1 | `output_query_deriv_centered`, `output_query_deriv`, `output_query_deriv_norm_le` in `Query.lean` | The centered sum $`\sum \alpha _k g_k (Vx_k-o)`$ equals $`\sum \alpha _k(u_k-o)g_k`$ and gives $`2R\beta \rho ^{2}`$ without $`\Vert q\Vert \le \rho`$. |
| D2 | `output_key_deriv`, `output_key_deriv_norm_le` in `Key.lean` | $`\alpha _k(Vw + (q^\top Bw)(Vx_k-o))`$ equals $`\alpha _k(Vw+(u_k-o)\lambda (w))`$. Under $`\Vert w\Vert \le 1`$ and $`\Vert q\Vert ,\Vert x_m\Vert \le \rho`$ the bound is $`R(1+2\beta \rho ^{2})\alpha _k=Rc \alpha _k`$. |
| D3 | `output_query_mixed_deriv_centered`, `output_query_mixed_deriv_norm_le` in `Query.lean` | Summing $`\alpha _k(u_k-o)(g_k-\bar g)(g'_k-\bar g')`$ gives the centered formula. The bound $`8R\beta ^{2}\rho ^{3}`$ is dominated by $`K=4R\beta \rho (1+2\beta \rho ^{2})`$ for nonnegative $`\beta ,\rho`$. |
| D4 | `output_query_key_mixed_deriv` and `output_query_key_mixed_deriv_norm_le` in `Key.lean` | All three terms occur, including $`\alpha _k(u_k-o)(v^\top Bw)`$. Unit directions give $`4R\beta \rho (1+2\beta \rho ^{2})\alpha _k=K\alpha _k`$. This resolves the `checkme` note analytically. |
| D5 | `output_key_second_deriv`, `output_key_second_deriv_norm_le` in `Key.lean` | The diagonal estimate $`2R\beta \rho (1+\beta \rho ^{2})\alpha _k`$ implies $`K\alpha _k/2=2R\beta \rho (1+2\beta \rho ^{2})\alpha _k`$ since $`\beta \rho ^{2}\ge 0`$. |
| D6 | `output_key_cross_second_deriv`, `output_key_cross_second_deriv_norm_le` in `Key.lean` | For $`k\ne m`$ the three terms carry coefficient $`-\alpha _k\alpha _m`$. Their norm is at most $`K\alpha _k\alpha _m/2`$. |

The query bound $`\Vert q\Vert \le \rho`$ is available when the query is $`x_j`$.

### Simultaneous variations

Varying $`x_j`$ in both roles gives `head_gradient_action` and `head_hessian_action`. The identities `head_gradient_action_eq_simultaneous_deriv`, `head_gradient_action_deriv_eq_hessian_action` and `head_hessian_action_eq_explicit_blocks` connect these actions to the derivatives and explicit blocks.

The gradient estimate `head_gradient_action_norm_le` contains $`2R\beta \rho ^{2}\Vert e_j\Vert`$ and $`Rc \sum _k \alpha _k\Vert e_k\Vert`$. The Hessian estimate `head_hessian_action_norm_le` uses $`K=4R\beta \rho (1+2\beta \rho ^{2})`$ and the sums $`\sigma _a=\sum _{k\ne j}\alpha _k\Vert a_k\Vert`$, $`\sigma _b`$, $`\tau =\sum _{k\ne j}\alpha _k\Vert a_k\Vert \Vert b_k\Vert`$. The separate treatment of the query explains the exclusions in $`\sigma`$ and $`\tau`$.

The masked versions are `masked_head_state_output_restricted_hessian_integrand` and `masked_head_state_output_restricted_hessian_norm_le`.

The analytic identities and estimates match. Numerical checks are separate.

## 3. Integration, causality and a single layer

### Four-point identity

In `FourPoint.fourPoint_identity_paper_notation` the directions $`A`$, $`B`$, $`B'`$ and residual $`r`$ determine $`z_u`$, $`y_u`$ and $`w_{u,t}`$. For signs $`00-10-01+11`$, differentiating $`z \mapsto DG(z)[A]`$ along $`(1-u)B+uB'`$ gives $`H(w)[A,(1-u)B+uB']`$ under local $`C^{2}`$ regularity.

Convexity preserves the radius $`\rho`$ on `fourPointW`. The conditions `hY` and `hW` justify `head_state_output_fourPoint_norm_le`.

### Causality and softmax weights

- `causalVisiblePrefix j = Finset.Iic j` means $`k\le j`$.
- `causalVisiblePrefix_card_lower` uses $`j.val+1\ge N/2`$ to bound the visible count below by `N/2`.
- `maskedWeight_le_two_exp_div_length` gives $`\alpha_{jk}\le 2\exp(2\beta\rho^2)/N\le 2\exp(\Delta)/N`$ under the radius $`\rho`$ and $`\Vert B\Vert \le \beta`$.
- `causalMaskedNetworkState_fourPoint_early_agreement` and `causalMaskedLayerMap_fourPoint_eq_zero_of_prefix_eq` handle early agreement.
- `causal_fourPointGroupEnvelopes_of_corner_bounds` assembles the group bounds.

For `Fin N` the field `val` is zero-based. Use $`(j.val+1)\ge N/2`$ and take the answer at `Fin.last n` for $`N=n+1`$.

### Applying the gradient and Hessian estimates

The identity `masked_head_state_output_restricted_fourPoint_identity` and estimate `masked_head_state_output_restricted_fourPoint_norm_le` feed into `maskedOneHeadFourPointGroupBound`.

- Outside $`S\cup T`$ the bound $`K'(Q+\mu \bar a Q') + 10 K(P+\mu \bar a O)^{2}`$ controls the update of $`Q`$.
- Within the groups $`K'(Q'+Q+\mu \bar a Q') + 13 K O(P+\mu \bar a O)`$ contributes to $`Q'`$ with gradient factor $`K'`$.

The steps `causalMaskedLayer_fourPoint_scalar_step` and `causalMaskedLayer_fourPoint_envelope_step` use $`O=2\rho`$, $`K=4R \beta \rho (1+2 \beta \rho ^{2})`$ and $`K'=2R(1+2 \beta \rho ^{2})`$ with constants 10 and 13.

### Qualifications

1. The worst finite-difference ratio 0.91 is empirical.
2. The integration argument uses `CompleteSpace E`, automatic in the paper’s space.
3. The identity asks for `ContDiffAt` along the surface. The softmax head is globally smooth, so this imposes no extra network restriction.

The comparison holds with the stated interpretation of `CompleteSpace E`.

## 4. Theorem 10 with bounded curvature

### Updated Lean status

The recurrence `recmlp` uses `SmoothResidualMLP` and $`f(0)=0`$. The finite estimate `causalSmoothMLPNetworkFourPoint_envelopes_finite` yields the mixed-difference step used to obtain margin bound $`8 \theta _L \exp (2\Delta )/N^{2}`$.

SiLU bounds 1.1 and 0.5 give SwiGLU coefficients 2.1 and $`2.2+0.5\Vert W_1\Vert r`$ after factoring out the weight norms and radius as appropriate. The layerwise factors $`A_i`$ avoid a common $`M`$.
The exact solution is

```math
E_L=\left(\prod_{i=0}^{L-1}A_i^{2^{L-1-i}}\right)B_0^{2^L}.
```

The local ball of radius $`\widetilde{\rho }`$ is represented by `smoothRadius`. Only layers in `Fin L` are required. The margin statement retains `hSolve`.

The GELU constants 1.13 and 0.80 remain outside this check.

## 5. Remaining claims in the early summary

| Claim | Evidence | Scope |
|---|---|---|
| One retrieval, lines 61–63 | Earlier literature | Background |
| Proposition 3, `prop:Ffree` | Two layers in `formal_model.tex`. The comparison uses $`\Delta \ge \ln 2`$. | Analytic. The small-$`\Delta`$ gap remains. |
| Proposition 9 | Finite ReLU distance construction and vector Lipschitz bound | Corrected $`N\to N+1`$. Independent review deferred. |
| Instance bound §7.5 | Restricted norms on spans of four-point differences and a visible-key denominator | Requires local derivative bounds and $`\mu \bar \alpha _{\rm inst}\le 1`$. No interval or Lean certificate. |
| Experiments | `experiments/e5_mlp/` and `certify_directional.py` | Float64, 16 designs per row, SVD bases and local GELU bounds. |

The scope of the kernel check must be stated claim by claim.

## Summary at this stage

- Checked in Lean were the attention-only, smooth residual and SwiGLU bounds.
- The early Propositions 3 and 9 had written proofs.
- Directional bounds in `formal_model.tex` still needed separate formalization.
- The GELU constants 1.13 and 0.80 were outside the proof.

Building Lean checks the formal terms. Matching the manuscript requires the comparisons above.

## 6. Assumptions of the explicit SwiGLU margin bound

Follow `pcSwiGLUDecoder_margin_finite_explicit` in `Math/AttentionHead/SwiGLU.lean` through `swigluTheta_finite_from_radius_recurrence` and `pcSwiGLUDecoder_margin_of_theta_bound`. Compare `summary_en.tex` and `formal_model/formal_model.tex`, label `thm:smoothmlp`.

### Architecture

$`\mathrm{attention} \to u + f_\ell (u)`$ and $`f_\ell (0)=0`$

`thm:smoothmlp` requires $`f_\ell (0)=0`$. The map $`W_2(\mathrm{SiLU}(W_1x)\odot W_3x)`$ satisfies it by $`\mathrm{SiLU}(0)=0`$ and $`W_30=0`$.

Matches

### Local smoothness and MLP coefficients

$`C^{2}`$ on the ball $`\widetilde{\rho }_\ell =(1+H R_\ell )\rho _{\ell -1}`$

The bounds are $`m_\ell =2.1\Vert W_1\Vert \Vert W_2\Vert \Vert W_3\Vert r_\ell`$ and $`c_\ell =\Vert W_1\Vert \Vert W_2\Vert \Vert W_3\Vert (2.2+0.5\Vert W_1\Vert r_\ell )`$, with $`\widetilde{\rho }_\ell \le r_\ell`$.

Choose $`r_\ell =\widetilde{\rho }_\ell`$ for literal agreement. A larger $`r_\ell`$ increases the estimates.

### Radius recurrence

$`\widetilde{\rho }_\ell =(1+H R_\ell )\rho _{\ell -1}`$ and $`\rho _\ell =(1+M_\ell )\widetilde{\rho }_\ell`$

`hRadiusStep` gives $`(1+m_\ell )(\rho +H R \rho )`$.

Set $`M_\ell =m_\ell`$.

### Attention coefficients

$`K_\ell =4R_\ell \beta _\ell \rho _{\ell -1}(1+2\beta _\ell \rho _{\ell -1}^{2})`$, $`K'_\ell =2R_\ell (1+2\beta _\ell \rho _{\ell -1}^{2})`$ and $`O_\ell=2\rho_\ell`$

$`K'`$ is called `Kpaper`. The post-attention radius is $`O_{\rm mlp}=\rho +H R\rho =\widetilde{\rho }`$.

`smoothMLPPaperStep` uses the residual multiplier $`1+m`$.

### Head count

The paper fixes $`H`$. Lean uses $`\mathrm{card}(\mathrm{heads}_\ell )`$ with $`\mathrm{card}(\mathrm{heads}_\ell )\le H_0`$.

Take $`H_0=H`$.

### Uniform bound and depth dependence

Common cap $`M`$

Theorem 10 allows $`M_\ell ,M'_\ell`$. Set $`S=Q^L\rho _0`$, $`Q=(1+2.1W^{3}r_0)(1+H_0R_0)`$ and $`B_0=2S`$. Take $`M`$ as the maximum of bounds for $`1,H_0,K,K',O,m,c,O_{\rm mlp}`$ to obtain $`\theta_L\le(168M^5)^{2^L-1}(2S)^{2^L}`$.

The caps $`H_0,R_0,\beta _0,W,r_0`$ and initial radius imply `hMHead`, `hMK`, `hMKpaper`, `hMO`, `hMOmlp`, `hMLip` and `hMSecond`. The dependence on $`L`$ is very fast.

### Layerwise version

`pcSwiGLUDecoder_margin_bound_finite_layerwise` and `pcSwiGLUDecoder_margin_from_basic_layer_caps_layerwise` use $`E_0=2S`$, $`E_{\ell +1}=A_{\ell}E_{\ell}^{2}`$ with $`A_{\ell}`$ given by `smoothMLPPaperStepQuadraticFactor`. Thus $`E_L=\left(\prod_{i=0}^{L-1}A_i^{2^{L-1-i}}\right)B_0^{2^L}`$. Both versions use `hn`, `hL`, `hLength`, `hDelta`, `hEmbed`, `hReadout`, `hSolve`, initial bounds $`1\le \rho _0`$, $`\rho (0)\le \rho _0`$, $`1\le \rho (0)`$, nonnegative $`H_0,R_0,W,r_0`$ and $`\mathrm{heads}\le H_0`$, $`R\le R_0`$, $`\Vert W_j\Vert \le W`$, $`r\le r_0`$. Both derive $`S=Q^L\rho _0`$ and $`B_0=2S`$.

Drop $`\beta _0\ge 0`$ and $`\beta _i\le \beta _0`$. Actual $`\beta _i`$ enter $`A_i`$ and `hDelta` remains. No common $`M`$ is needed. The assumption `hSolve` still requires a solver.

### Initial radius

$`1\le \rho (0)`$ and $`\rho (0)\le \rho _0`$ hold with $`\rho _0=\rho (0)`$ if the decoder has the required initial lower bound.

`hEmbed` keeps the token norm condition.

### Length and margin

$`\Delta`$ and length

Theorem 7 uses $`N\ge 4 \exp (\Delta _{\mathrm{max}})`$ and gives $`\gamma \le 8 \theta _L \exp (2\Delta _{\mathrm{max}})/N^{2}`$. Lean takes $`N=n+1`$, `hLength:4 exp Delta≤n+1` and $`2\beta _\ell \rho _\ell ^{2}\le \Delta`$, preserving $`8 \exp (2\Delta )/(n+1)^{2}`$.

$`\Delta`$ may upper-bound $`\Delta _{\mathrm{max}}`$. The assumption `hSolve` requires margin $`\gamma`$.

### Finite depth

Finite depth versus all $`\ell`$

`FiniteCausalSwiGLUData` and `pcSwiGLUDecoder_margin_bound_finite_explicit` take data on `Fin L`. The theorem `pcSwiGLUDecoder_margin_from_basic_layer_caps` derives the caps.

Beyond $`L`$ use empty heads, $`f=0`$ and constant radius. Inputs are $`H_0,R_0,\beta _0,W,r_0`$, $`\rho _0`$ and a lower bound on $`\rho (0)`$. The build `lake build Math.AttentionHead` passed.

### Assessment

The formulas, two stages of the recurrence and margin factor match `formal_model.tex` and `summary_en.tex`. See [swiglu_bound_scale_review.md](swiglu_bound_scale_review.md) for the size of the bound at moderate $`L`$. Missing experimental parameters limit the numerical comparison.

### Internal checklist at the time of review

- [x] Restrict finite adapters to the actual $`L`$ layers.
- [x] Use `EuclideanSpace ℝ (Fin d)` and `innerSL ℝ w` with the readout norm bound.
- [x] Compare $`\rho`$, $`\Delta`$, masks, local smoothness and interpolation.
- [x] Verify the four answers and factor `1/2`.
- [x] Compare D1–D6 and their assembly.
- [x] Check `recmlp`, SwiGLU constants and the layerwise factor.
- [x] Synchronize the written proofs of the early Propositions 3 and 9.
- [x] Derive directional estimates and specify the visible denominator.
- [x] Recompute the directional table in float64 using 16 designs per row.
- [ ] Formalize the directional recurrence and assess interval certification.
- [ ] Obtain an independent review after publication.
