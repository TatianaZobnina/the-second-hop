# Appendix F and its Lean formalization

[Русский](appendix_f_lean.ru.md)

> Historical record as of 18 December 2026. Some early experiments and working files remain in the private archive. See the [README](../README.md) for current results and commands.

[Appendix text](../icml2027/label_geometry.tex) · [axiom check](../audits/OneHeadLabels.lean)

The definitions live in `AttentionHead.OneHead.Labels`. A `Label n` accepts any table and query. The predicate `Solves` reuses `layer`, `embed`, `OneLayer.finalState` and `read`. The lemma `twoHop_iff` identifies the original task as a special case.

| Claim | Verified result |
|---|---|
| Lipschitz gap for arbitrary labels | [witness](../Math/AttentionHead/OneHeadLabels.lean) gives the exact class scores with gap $`M\min(1,t)`$. |
| Table dependence at a fixed query | In the same file `single_edit` derives a single-row change from `Depends`. The lemmas `maximum` and `supremum` give $`Mt`$ when $`t\le 1`$. |
| Geometry of two edit groups | [edge and parallel](../Math/AttentionHead/OneHeadLabelRectangle.lean) give lengths and parallelism. The sets consist of rows that differ. The function `combine` constructs the fourth table. |
| Upper bound for alternating labels | In the same file `Rectangle.supremum_le` gives $`\min(Mt,\sqrt{k\ell/2}M't^2)`$ for local budgets on a ball of radius at least $`1+R`$. The zero map proves nonemptiness. This step does not need $`t\le1`$. |
| Reading any fixed row | [fixedRow_maximum](../Math/AttentionHead/OneHeadFixedRow.lean) gives the exact smooth maximum $`Mt`$ for $`n\ge2`$ and nonnegative budgets. The linear witness has zero curvature. |
| One center | [OneHeadLabelBump](../Math/AttentionHead/OneHeadLabelBump.lean) proves $`C^2`$ regularity, both operator bounds and vanishing through order two for $`\Vert x-c\Vert \ge r`$. |
| Closed balls around codes | [OneHeadLabelBalls](../Math/AttentionHead/OneHeadLabelBalls.lean) proves pairwise disjointness, exclusion of the origin and local function values at all centers. |
| Vector interpolation | [OneHeadLabelSum](../Math/AttentionHead/OneHeadLabelSum.lean) proves smoothness of the sum, its values on codes and at zero, and both global bounds. |
| Smooth lower bound | [OneHeadLabelMargin](../Math/AttentionHead/OneHeadLabelMargin.lean) gives the constructed network’s exact margin and a lower bound on the supremum for every labeling. |

## One center

The [Formula check](../audits/OneHeadLabelBump.lean) uses $`\phi(x)=(\max(1-\Vert x-c\Vert ^2/r^2,0))^3`$ in a real inner product space with $`r>0`$. The lemma `bump_eq` connects the paper’s formula to the Lean definition. Its value at the center is one.

For $`p(v)=\max(v,0)^3`$ the proofs give $`p'(v)=3\max(v,0)^2`$ and $`p''(v)=6\max(v,0)`$, including at zero. The lemma `boundary` gives zero for the function and both derivatives on the sphere. The lemmas `outside`, `deriv_zero` and `second_zero` also cover the exterior.

Inside the ball, for $`v=1-\Vert x-c\Vert ^2/r^2`$ we have $`\Vert Dv\Vert \le 2/r`$. The first estimate yields $`3\cdot 2/r=6/r`$. In the second, the product of first derivatives contributes $`24/r^2`$ and the second derivative of the level function contributes $`6/r^2`$. The resulting `deriv_bound` and `second_bound` hold everywhere independently of dimension.

## Separation of codes

The [Statement and axiom check](../audits/OneHeadLabelBalls.lean) uses only $`0<t\le1`$ with $`t=R/(n+1)`$. Each table–query pair indexes one center. For distinct pairs `input_distance` gives distance at least $`\sqrt{2}\min(1,t)`$ regardless of labels. The earlier `code_distance` follows.

At $`r=t/2`$ we have $`2r=t<\sqrt{2}t`$. By `balls_disjoint` the closed balls are pairwise disjoint. By `zero_outside` their centers are farther than $`r`$ from zero because each center has norm at least one. At most one index applies at any point (`unique_ball`). The function and its first two derivatives vanish outside its ball (`vanish_off_ball`), including at $`0`$ by `zero_not_mem`. At center $`X_j`$ the function $`\phi_i`$ equals one for $`i=j`$ and zero for $`i\ne j`$ (`bump_at_code`).

## Finite sum

For any labeling $`y`$ and $`\lambda\ge0`$, the map $`F(x)=\lambda\sum_i\phi_i(x)e_{y_i}`$ is $`C^2`$. When $`0<t\le1`$ and $`r=t/2`$, it satisfies $`F(0)=0`$ and $`F(X_j)=\lambda e_{y_j}`$. The index ranges over all table–query pairs. Multiple inputs may share a label.

Outside all balls, the sum is identically zero on a neighborhood (`local_zero`). In the closed ball indexed by $`i`$ the sum locally agrees with the corresponding term (`local_term`). Intersect the open complements of the finitely many other balls. This also works on the boundary. Local equality transfers to both Fréchet derivatives.

Theorem `interpolate_bounds` gives $`\Vert DF(x)\Vert \le 6\lambda/r`$ and $`\Vert D^2F(x)\Vert \le 30\lambda/r^2`$ without a factor counting the inputs. Theorem `interpolate_budgets` substitutes $`\lambda=\min(Mt/12,M't^2/120)`$ and yields bounds $`M,M'`$ for every $`x`$. The [Formula check](../audits/OneHeadLabelSum.lean) places the scalar outside the sum.

## Full decoder margin

In `decoder` the interpolant becomes part of `SmoothResidualMLP` with radius $`1+R`$ and budgets $`M,M'`$. The residual identity has zero second derivative. The code at the common head’s output contributes zero to readout. Adding the interpolant gives the correct class $`\lambda=\min(Mt/12,M't^2/120)`$ and every competitor zero. The lemmas `class_score` and `exact_gap` compute the scores via `OneLayer.finalState`.

For $`n\ge2`$, $`0<t\le1`$ and $`M,M'>0`$, theorem `smooth_witness` gives the exact positive margin of one decoder shared by all inputs of this length. Theorem `attained` places that gap in the set of attainable margins. For `smooth_bddAbove` it suffices to compare two class scores on the identity table and use local Lipschitz continuity between the code and the origin. Constant labels are allowed. Theorem `smooth_lower` gives $`\lambda\le\Gamma_{\rm sm}(y)`$ and `Rectangle.smooth_bounds` combines both bounds when an alternating rectangle exists. Optimality of $`\lambda`$ over the class is open.

The [Manuscript statement check](../audits/OneHeadLabelMargin.lean) substitutes $`t=R/(n+1)`$ and restores $`n\ge3`$. The proof only needs $`n\ge2`$ to choose a competing class.

## Specialization to two-hop lookup

[OneHeadLabelTwoHop](../Math/AttentionHead/OneHeadLabelTwoHop.lean) identifies the set of attainable margins with `OneHead.smoothMargins` from Theorem 2. For any distinct $`s,a,b`$, obtain $`p`$ from the identity by setting $`s\mapsto a`$. The first group changes the target in row $`s`$ to $`b`$. The second swaps the targets in rows $`a,b`$. The lemma `twoHop_rectangle` checks both edit sets, the fourth table and answers $`a,b,b,a`$. Under $`n\ge3`$ the lemma `twoHop_factor` gives $`k=1`$, $`\ell=2`$ and $`\sqrt{k\ell/2}=1`$.

For $`0<t\le1`$ the lemma `twoHop_bounds` specializes both bounds in Appendix F. For every $`t\ge0`$ the lemma `twoHop_curvature` derives the curvature bound from the general rectangle. Combining this with the earlier two-distance Lipschitz bound, `twoHop_upper` recovers $`\Gamma_{\rm sm}\le\min(M\min(1,t),M't^2)`$ without assuming $`t\le1`$.

The [Audit](../audits/OneHeadLabelTwoHop.lean) checks both lower bounds together for $`0<t\le1`$. For the same supremum we can take the maximum of the bounds from the normalized cubic and from interpolation. They need not be equal and no coefficient is claimed optimal.

## Cross-check against the manuscript

Appendix F lists eight declarations. Together with the 41 in Appendix B they appear in `CheckClaims.lean`. The full check runs all six audits below. The [Instructions](../REPRODUCE.md) explains how to reproduce the checks in this edition.

Run `lake build`, then run `lake env lean` with each path listed below.

- `audits/OneHeadLabels.lean`
- `audits/OneHeadLabelBump.lean`
- `audits/OneHeadLabelBalls.lean`
- `audits/OneHeadLabelSum.lean`
- `audits/OneHeadLabelMargin.lean`
- `audits/OneHeadLabelTwoHop.lean`
