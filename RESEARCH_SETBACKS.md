# Counterexamples, failed searches, and proof corrections

[Русский](RESEARCH_SETBACKS.ru.md) · [Research history](RESEARCH_HISTORY.md) · [Manuscript](arxiv/dist/Sharp-Margins-Zobnina.pdf) · [Lean verification](README.md)

Reconstructed on 18 December 2026 for *Sharp Margins for Two-Hop Pointer Chasing in Softmax Transformers*.

The starting intuition was that each of two successive lookups should cost another factor in signal strength. Two constructions revealed what this intuition requires. A second layer can amplify a weak signal if only the range of attention logits is bounded. A Lipschitz function can recover the answer from a code for the entire table after just one attention layer. These examples explain why the final paper separately controls attention operator norms and the curvature of the function following attention.

Let n be the number of table rows and N = n + 1 the length including the query. The margin is the minimum gap between the correct score and any competing score over **all** tables and queries. A sampled minimum covers only the inputs tested.

## Reading the record

The [early mathematical model](formal_model/formal_model.tex) and [English summary](summary_en.tex) use their own numbering. Unless stated otherwise, numbers here refer to the named manuscript. The first private Git snapshot on 7 December already includes proofs. Dated notes and the logical dependencies of the arguments suggest the order of the early episodes, but do not establish the precise sequence of conversations or who first proposed each idea.

| Question | Finding | Change |
|---|---|---|
| Does bounding the logit range suffice? | A counterexample uses hidden gain. | Bound operator norms. |
| Does a Lipschitz bound suffice? | A ReLU construction violates the quadratic rate. | Separate smooth and Lipschitz classes. |
| Did E4 find a faster rate? | Additional inputs exposed errors. | Separate model selection from adverse input search. |
| Did E5 refute the mixed-difference bound? | No verified counterexample emerged. | Check budgets, length, and the observable. |
| Did Lean require more than the paper? | An intermediate result quantified over extra layers. | Restrict external assumptions to actual layers. |
| Can we drop D6? | An analytic example isolates D6. | Keep D3–D6 and regroup the sum. |
| Must the construction enumerate every table? | A polynomial-size circuit suffices. | Bound its size and prove the optimal rate. |
| Is the one-head result unique to two-hop lookup? | Code geometry explains part of it. | Separate arbitrary labels from interacting edits. |

## 1. Hidden gain in the second lookup

The early model bounded the range of logits. We expected two lookups to incur roughly twice the logarithmic cost of one. In a two-head construction, the first layer writes a pointer with amplitude

```math
\kappa_N(\Delta)=\frac{e^\Delta-1}{e^\Delta+N-1}
```

The second layer multiplies this block by Δ divided by that amplitude. The target key receives logit Δ and all other keys receive zero. The logit range stays bounded even as the query map’s norm grows with length.

For fixed Δ ≥ ln 2, the construction preserves the order of a single lookup. At n = 4096 and Δ = 1, the early table reports roughly 4.2 × 10⁻⁴, compared with 1.8 × 10⁻⁷ for the squared signal. The construction establishes the counterexample. The random trials illustrate it.

**Correction.** The final model bounds the norm of the bilinear form that generates logits, so it accounts for amplification before softmax. The early note leaves the small-Δ comparison open.

See [Construction labeled prop:F-free and its table](formal_model/formal_model.tex#L268) and the [model in the manuscript](icml2027/model_and_main_results.tex).

## 2. Why Lipschitz continuity alone fell short

An amendment dated **5 November** records a second way around the initial conjecture. Two heads recover the first pointer. A third writes the whole table into separate coordinates at scale 1/N. Codes with different answers are separated. Distances to the corresponding sets of codes yield a Lipschitz ReLU map with the guarantee

```math
\gamma\ge\frac{MR}{4\sqrt{3}\,(N+1)},\qquad e^{\beta/\sqrt{3}}\ge 2
```

With fixed positive budgets, this rules out a universal C/N² margin bound for that class. The early heuristic had an unspecified remainder of order O(Δₘₐₓ + log(1/γ)). It did not by itself determine a precise exponent.

**Correction.** The smooth case now bounds the second derivative on balls containing the relevant intermediate points. The Lipschitz case became a separate result. First-order control limits the effect of one edit. Controlling how two edits interact requires another argument.

See the [amendment](formal_model/formal_model.tex#L302), the [distance-based construction](formal_model/formal_model.tex#L639), and the [four-input proof](icml2027/four_inputs.tex).

## 3. E4 — a model passed selection and failed on a specific input

The early experiments deliberately sought counterexamples. E4 first optimized a two-layer network without MLPs to increase its minimum score gap. It then fixed the network and searched for an input that would drive that gap down.

A recount of the [archived log](experiments/gpu/results_v3_wc.jsonl) gives 48 two-hop runs after excluding one-hop calibrations and separate reference runs. Of these, 26 had a positive minimum on 2,048 selection inputs. Broader testing found a negative gap for 14 of those 26 models.

**One failure.** In [row 26](experiments/gpu/results_v3_wc.jsonl#L26), with n = 8, two heads, seed 1, strategy curr, and T = 300, the gap fell from +0.007051 to −0.006829. With the log’s zero-based indexing, the table was [2, 2, 3, 3, 2, 2, 2, 0] and the query was 2. The required answer was 3 because the path was 2 → 3 → 3. The model failed on this input. The remaining 12 runs still lacked an all-input guarantee.

The [early E4 note](formal_model/formal_model.tex#L835) also mentions an apparent threefold improvement at n = 8 that vanished under adverse input search. The records do not identify that run with row 26. Even outperforming a particular construction would leave the class upper bound intact.

### Recount the runs

Run this Python snippet from the repository root. It needs neither training nor a GPU.

```python
import json
from pathlib import Path

log = Path("experiments/gpu/results_v3_wc.jsonl")
runs = [r for r in map(json.loads, log.read_text().splitlines())
        if r["k"] == 2 and r["strategy"] != "constr"]
selected = [r for r in runs if r["gamma"] > 0]
failed = [r for r in selected if r["gamma_wc"] < 0]
assert (len(runs), len(selected), len(failed)) == (48, 26, 14)
```

The [E4 and E5 protocols](icml2027/search_protocols.tex) describe the additional sample, structured tables, and coordinate search. Recounting the log does not rerun weight optimization.

## 4. E5 — a convincing slope outside the theorem’s assumptions

E5 searched for a large mixed difference of four hidden states without a readout. For a network solving the task, the four margin inequalities imply

```math
2\gamma\le\left\|h_{00}-h_{01}-h_{10}+h_{11}\right\|
```

A large right-hand side is compatible with poor classification. A small one limits the attainable margin.

The [growing-gain control](icml2027/e5_rows.tex) had an endpoint slope near −0.88. Keeping the second logit at 1 required the following length-dependent operator norm, reproducing the mechanism in Section 1.

```math
\frac{4}{R\,\kappa_N(\beta/2)}
```

Even the smallest capped budget in E4 and E5 required N ≥ 4e⁴ > 218, whereas the runs used N ≤ 65. [Appendix C](icml2027/search_protocols.tex) explains both limitations.

**Correction.** We separated margin checks from mixed-difference checks. The [early MLP experiments](experiments/e5_mlp/README_e5_mlp.md) included GELU. Checking the specific SwiGLU result required its own networks and budgets. In the [scale analysis](swiglu_bound_scale_review.md), the initial regime gave log₁₀(Nₘᵢₙ) ≈ 94.55. Evaluating the formula at shorter lengths was an extrapolation. Smaller norms brought the threshold down to about 5.082.

The [final SwiGLU experiment](icml2027/numerical_checks.tex) evaluated all 15,625 inputs of one network at n = 5. A separate experiment measured 40 mixed differences in random networks. The coefficients multiplying the same scale factor differ.

```math
A=\frac{\theta_L e^{2\Delta}}{N^2},\qquad \|\delta h\|\le 16A,\quad \gamma\le 8A
```

The endpoint slope of −1.95 describes the medians of the mixed differences. The asymptotic rate has a separate proof.

## 5. What a successful Lean build left open

The [first comparison with the paper](article_lean_conformance_audit.md) records two stages. For the former Theorem 10, it was initially necessary to propagate the estimate through a smooth residual MLP to a margin statement. The 11 December update identifies the [residual-block lemma](Math/AttentionHead/MLPResidual.lean) and [finite-depth theorem](Math/AttentionHead/MLPFiniteDepth.lean) that closed this gap.

**An extra obligation.** A network of depth L supplies data only for 0 ≤ ℓ < L. An intermediate proof stated the recurrence for every natural number. Applying it directly would have required the user to supply an infinite extension of the network.

**Correction.** The [finite SwiGLU model](Math/AttentionHead/SwiGLUFiniteDepth.lean) indexes layers by Fin L. After the last layer the proof inserts empty attention, a zero residual branch, and a constant radius. These choices preserve the state. At each actual layer the proof checks that the smoothness ball covers the MLP input. Smoothness at the endpoints alone would not justify integrating along the segment.

**A separate obligation for attainability.** A scalar formula for a margin cannot establish that an admissible network realizes it. Proposition 5 connects [two-head cancellation](Math/AttentionHead/SwiGLULowerAttention.lean), [the SwiGLU action](Math/AttentionHead/SwiGLULowerResidual.lean), [readout](Math/AttentionHead/SwiGLULowerMargin.lean), and [membership in the budgeted class](Math/AttentionHead/SwiGLULowerFinite.lean). The [limit](Math/AttentionHead/SwiGLULowerLimit.lean) applies to this family. The optimal constant over the class remains unknown.

The [current theorem](Math/AttentionHead/RegroupMargin.lean) retains the budget assumptions and the length condition N ≥ 4 exp(Δ).

## 6. A loose bound and the attempt to drop D6

At N = 1024 with small norms, the [early analysis](swiglu_bound_scale_review.md) reported a ratio of about 2.8 × 10¹⁰ between the mixed-difference bound and the median. The [final results](icml2027/numerical_checks.tex) report about 3.73 × 10⁴ at that length using a revised bound. A third comparison concerns the margin of a single explicit network at N = 6. The three ratios do not form a single sequence of improvements.

**Why D4 looked sufficient.** In the [specific network](icml2027/swiglu_protocol.tex), one head is linear and only the D4 Hessian block contributes to the interaction under study in the other head. Would the same simplification hold for every admissible solver?

**Where the argument breaks.** Section 1 of the [D4 analysis](swiglu_d4_transfer.md) dated 16 December modifies the construction in [Appendix D.1](icml2027/swiglu_protocol.tex). The key steps follow.

For n ≥ 5, fix the following indices and perturbation size.

```math
s_* = n-2,\quad t_1=n-1,\quad t_2=n,\quad k=1,\quad \varepsilon=\frac{1}{4000N}
```

Add ε times the k-th basis vector to the query block of the code for the pair (t₁, t₂). Its norm stays below one. Replace the zero bilinear form of the second head in layer one by

```math
B_*(x,y)=-\beta(Px)_{s_*}(Py)_k
```

Here P denotes projection onto the query block. The form has norm β = 1/20. All other operators remain unchanged. For the designated query, the marked pair changes one logit from zero to −βε. One table edit changes a row value and the other changes a different row’s logit. Softmax normalization couples these rows even when the query stays fixed.

```math
b=1-e^{-\beta\varepsilon}>0,\qquad \frac{1}{N-b}-\frac{1}{N}=\frac{b}{N(N-b)}>0
```

This gives a D6 contribution while D4 vanishes in the first layer.

**Does the modified network still solve the task?** For any input, at most one unnormalized weight changes at the final query. When it changes, the total variation distance between the two attention distributions satisfies

```math
\frac{(N-1)b}{N(N-b)}\le\frac{b}{N}
```

The value norms are at most R/2, so the head output changes by at most Rβε/N. The note bounds propagation from the pointer to the answer by the first expression below. The final residual update contributes at most 1.04. With R = 1/4, the loss in any pairwise score gap is bounded as follows.

```math
1.026\cdot 2R\beta\rho_1^2<1
```

```math
2\cdot1.04\,\frac{R\beta\varepsilon}{N}=\frac{6.5\cdot10^{-6}}{N^2}<\frac{1}{104968N^2}
```

The last expression is the original solver’s guaranteed margin. The perturbation therefore preserves a positive margin. This check matters because a network that failed the task would fall outside the class of solvers. The argument for this modification is analytic. It has no separate Lean proof in the archive.

**What Lean verifies.** [Regrouping D3–D6](Math/AttentionHead/RegroupHessian.lean) retains every block and uses the weights of visible keys in the sum. The proof carries the estimate [through the layers](Math/AttentionHead/RegroupDepth.lean) to the [SwiGLU margin bound](Math/AttentionHead/RegroupCoordinate.lean). At N = 6 with the same budgets, [Lean checks the intervals and rounding](Math/AttentionHead/RegroupNumeric.lean). The old bound was approximately 28.1964 and the revised bound approximately 5.7630. Rounding upward gives a valid upper bound of 5.7631.

The explicit decoder’s minimum gap is about 2.7353 × 10⁻⁷. The revised bound is about 2.11 × 10⁷ times that value and is looser here than the elementary radius bound. Its ratio to the class optimum remains unknown. A sharp decay exponent can coexist with a loose finite-length constant.

## 7. The hidden cost of enumerating tables

The early ReLU construction uses the distance to the set of codes for each answer. Minima and maxima over finite sets implement these distances, but enumerating all nⁿ⁺¹ table–query pairs gives no polynomial size guarantee. Existence was settled while efficiency remained open.

The [new circuit](icml2027/lipschitz_relu.tex) performs the lookups explicitly. With three heads, it uses at most 18n² hidden units and 2⌈log₂ n⌉ + 2 hidden layers. The [audit](relu_polynomial_audit.md) separates the case n = 1, where the absence of a competitor makes a literal minimum over score gaps inappropriate. The [ReLU witness](Math/AttentionHead/ReLUMargin.lean) and [upper bound](Math/AttentionHead/ReLUUpper.lean) establish the [optimal rate](Math/AttentionHead/ReLUOptimal.lean) under the budgets of Proposition 4.

How much of the difference came from the attention heads themselves? [Theorem 2](Math/AttentionHead/OneHeadComparison.lean) fixes one uniform head, the embedding, and the readout. This required a [separate one-head circuit](Math/AttentionHead/OneHeadReLUCircuit.lean). The 18n² bound belongs to the three-head result.

## 8. Arbitrary labels changed the interpretation

If a uniform head preserves the entire table, could a function simply assign the desired answer to each code? [Appendix F](icml2027/label_geometry.tex) shows how far this objection goes.

For n ≥ 3 and 0 < t = R/N ≤ 1, the exact Lipschitz optimum is Mt for **any** labeling that depends on the table at some fixed query. Smooth interpolation also gives a common lower bound for every labeling.

```math
\Gamma_{\mathrm{sm}}(y)\ge\min\left\{\frac{Mt}{12},\frac{M't^2}{120}\right\}
```

To keep the number of codes out of the derivative estimates, the proof establishes [vanishing derivatives at the boundary](Math/AttentionHead/OneHeadLabelBump.lean), [disjoint balls](Math/AttentionHead/OneHeadLabelBalls.lean), and a [bound on their sum of local functions](Math/AttentionHead/OneHeadLabelSum.lean).

**What still depends on the task?** For [fixed-row lookup](Math/AttentionHead/OneHeadFixedRow.lean), a linear map attains Mt even with zero curvature. Two-hop lookup has four tables with alternating answers. These force the quadratic smooth upper bound. The [Lean specialization](Math/AttentionHead/OneHeadLabelTwoHop.lean) uses groups of one and two edits. The same mechanism applies to other tasks with a suitable rectangle. The [Appendix F audit](internal_review/appendix_f_lean.md) identifies which claims require t ≤ 1.

## Open questions

- What are the optimal constants and minimum widths for each rate with one head?
- How close are the universal finite-length bounds to the best margin in the class? Comparisons with individual networks leave this open.
- What happens under training, internal rounding, and layer normalization? The present experiments do not establish transfer to large deployed networks.
- How closely do the formal definitions match the text? As of 18 December, the independent review was pending. Future findings should be dated separately to preserve this reconstruction.
