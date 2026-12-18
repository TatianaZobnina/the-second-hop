# A polynomial-size ReLU decoder for two-hop lookup

[Русский](relu_polynomial_audit.ru.md)

> Historical record as of 18 December 2026. Some early experiments and working files remain in the private archive. See the [README](README.md) for current results and commands.

16 December 2026 · [Proposition 3 and model](icml2027/model_and_main_results.tex) · [original proof](icml2027/lipschitz_relu.tex)

**Finding.** For every $`n\ge1`$ the construction meets the budgets of Proposition 3. It uses one attention layer, three heads and a shared positionwise ReLU block with $`O(n^2)`$ hidden units and $`2\lceil\log_2 n\rceil+2`$ hidden layers. For $`n\ge2`$ the exact gap on every table and query is

```math
\frac{MR}{4\sqrt3}\min\left\{\frac{e^{\beta/\sqrt3}-1}{e^{\beta/\sqrt3}+N-1},\frac1N\right\}
\ge \frac{MR}{4\sqrt3(N+1)}.
```

For $`n=1`$ the condition over competitors holds vacuously. The expression then gives the only logit. A minimum over competing scores requires $`n\ge2`$.

## 1. Decoder and budgets

Set $`M,R>0`$, $`N=n+1`$, $`E=\exp(\beta/\sqrt3)\ge2`$, $`Z=E+N-1`$, $`\lambda=N/Z`$, $`\kappa=(E-1)/Z`$ and $`r=R/\sqrt3`$. Parameters may depend on $`n`$ and the budgets. They are fixed across all $`\pi:[n]\to[n]`$ and $`s\in[n]`$.

Use seven orthogonal blocks for the key, value, pair, query, pointer, table and answer, with total dimension $`5n+2n^2`$. Encode $`(j,k)`$ as $`(e_j,e_k,e_{jk})/\sqrt3`$ in the first three blocks and the query as $`e_s`$ in the fourth. All other components vanish. Both codes have unit norm.

The first bilinear form is $`\beta\langle x_{\rm query},y_{\rm key}\rangle`$ with norm $`\beta`$. The other two vanish. The first two value maps copy the value into the pointer with factors $`R,-\lambda R`$. The third copies the pair into the table with factor $`R`$. These scaled partial isometries have norms $`R,\lambda R,R`$, where $`0<\lambda\le1`$.

At the last position the mask includes the query itself. Its value contributes zero to the numerators and its exponential weight contributes one to the first denominator. For row $`j\le n`$ the combined coefficient of the first two heads after factoring out $`r`$ is

```math
\frac{1+(E-1)\mathbf{1}_{j=s}}Z-\frac{\lambda}{N}
=\kappa\mathbf{1}_{j=s}.
```

Cancellation occurs row by row, so repeated values of $`\pi(j)`$ are allowed. The third head is uniform. Thus

```math
\begin{aligned}
&p_k=r\kappa\mathbf{1}_{k=\pi(s)},\\
&T_{kc}=\frac rN\mathbf{1}_{c=\pi(k)}.
\end{aligned}
```

The residual preserves the query and the zero answer block.

## 2. Readout

For any real state, take its projections $`p,T`$ and define

```math
\begin{aligned}
&z_c=\max_k\min(p_k,T_{kc}),\\
&b_c=\max\big(\{0\}\cup\{z_j:j\ne c\}\big),\\
&f_c=\frac M4[z_c-b_c]_+ .
\end{aligned}
```

Write $`f_c`$ into the answer block and set the other blocks of $`f`$ to zero. This gives $`f(0)=0`$. The same function acts at every position. No attention follows it.

Let $`k_*=\pi(s)`$ and $`y=\pi(k_*)`$. On valid codes, for $`k\ne k_*`$ the minimum vanishes by nonnegativity of the table. For $`k=k_*`$ it equals $`\delta=r\min(\kappa,1/N)`$ when $`c=y`$ and zero otherwise. Thus $`z=\delta e_y`$, $`b_y=0`$ and $`f=(M\delta/4)e_y`$ in the answer block. Unit-norm coordinate functionals give the same logits after $`g=\mathrm{id}+f`$. The required inequality follows from

```math
(E-1)(N+1)-(E+N-1)=N(E-2)\ge0.
```

Hence $`\kappa\ge1/(N+1)`$ and $`1/N>1/(N+1)`$. Equality in the lower bound holds at $`E=2`$. This includes the case $`\pi(s)=s`$.

## 3. Global Lipschitz continuity

For any $`x,x'`$ set $`D=\Vert x-x'\Vert _2`$. Each input coordinate changes by at most $`D`$. The minimum and maximum of finitely many arguments change by at most the largest individual change, by monotonicity and translation of all arguments by $`\pm D`$. Thus $`z_c,b_c`$ change by at most $`D`$ and $`f_c`$ by at most $`MD/2`$.

A positive output requires $`z_c>0`$ and $`z_c>z_j`$ for every $`j\ne c`$. At most one coordinate can be positive. Ties for first place and nonpositive maxima give zero. Even if the winner changes, the difference has at most two nonzero coordinates. Therefore

```math
\Vert f(x)-f(x')\Vert _2^2\le 2(MD/2)^2\le M^2D^2.
```

This bounds $`f`$. For $`g`$ the bound $`1+M`$ suffices. To see the role of subtracting $`b_c`$, set $`p_1=1`$ and $`T_{1c}=2`$ for all $`c`$, with all other coordinates zero. Decreasing $`p_1`$ by $`0<\epsilon<1`$ decreases every $`z_c`$ by $`\epsilon`$. Reading out $`[z_c]_+`$ alone would introduce a factor $`\sqrt n`$.

**Exact constant for orthogonal blocks.** For $`n\ge2`$ this implementation has Lipschitz constant $`M\sqrt2/4`$. Split the segment from $`x`$ to $`x'`$ at all intersections of the finitely many affine functions defined by $`p,T`$ and zero. Skip identical pairs. The order, including permanent ties, is fixed on each open interval. The output vanishes or has a single fixed coordinate equal to $`M/4`$ times the difference of two coordinates or one coordinate and zero. The linear part has norm at most $`M\sqrt2/4`$. Continuity extends the bound to endpoints. The subsegment lengths sum to the original length. For equality take $`p_1=3,T_{11}=2,T_{12}=1`$ with all other entries zero. Perturb $`(T_{11},T_{12})`$ by $`(\epsilon,-\epsilon)`$ with $`0<\epsilon<1`$. The unscaled gap increases by $`2\epsilon`$ over distance $`\sqrt2\epsilon`$. For $`n=1`$ the constant is $`M/4`$ by the scaled formula $`[\min(p_1,T_{11})]_+`$, attained by varying $`0<p_1<T_{11}`$. Proposition 3 only needs the preceding bound.

## 4. A standard layered implementation

Let $`d=\lceil\log_2 n\rceil`$ and $`m=2^d`$. For inputs of either sign, one hidden layer with three ReLU units followed by linear decoding implements either comparator.

```math
\begin{aligned}
&\min(u,v)=[u]_+-[-u]_+-[u-v]_+,\\
&\max(u,v)=[v]_+-[-v]_++[u-v]_+.
\end{aligned}
```

Absorb the linear decoding into the next weight matrix. A signed scalar passes through a layer as $`[u]_+-[-u]_+`$. The MLP requires no biases or internal skip connections.

| Operation | Hidden layers | ReLU units |
|---|---:|---:|
| All minima | 1 | $`3n^2`$ |
| $`n`$ maximum trees for $`z_c`$ | $`d`$ | $`3n(m-1)`$ |
| $`n`$ trees for $`b_c`$ while carrying $`z_c`$ | $`d`$ | $`3n(m-1)+2nd`$ |
| Positive parts of differences | 1 | $`n`$ |

For each $`b_c`$ replace leaf $`c`$ by zero. Pad both kinds of tree to $`m`$ leaves by repeating an existing leaf (the first in Lean, the last in the numerical check). Zero padding could change a negative maximum for $`z_c`$. For $`n=1`$ both trees have depth zero and $`b_1=0`$. A final linear map scales the result and writes it into the answer block.

The totals are $`2d+2`$ hidden layers and $`3n^2+6n(m-1)+2nd+n`$ units. Since $`m<2n`$ and $`d\le n`$, both unit count and width are $`O(n^2)`$. After decoding is folded in, each hidden row needs at most six coefficients from the preceding layer. Each receiver counts a reused leaf separately. The MLP has $`O(n^2)`$ nonzero weights. Even for dense matrices the sum of products of consecutive widths is bounded by the square of the total width including input and output, hence $`O(n^4)`$.

## 5. Optimal rate for one attention layer

### 5.1. Upper bound

Let $`n\ge2`$ and $`N=n+1`$. Choose $`s\ne k`$. The first table is constant at $`k`$. In the second change row $`k`$ alone to $`s`$. For query $`s`$ the answers are $`k`$ and $`s`$ respectively. The final causal row sees all $`N`$ tokens. With the query unchanged, at most one logit and one value change per head.

Denote the two sets of weights by $`a_i,b_i`$. Within each head order the inputs so the first softmax denominator is at least the second. Then $`a_i\le b_i`$ for $`i\ne k`$. The values have norm at most $`R`$. For head outputs $`o,o'`$ we obtain

```math
\Vert o-o'\Vert \le R\left(a_k+b_k+\sum_{i\ne k}(b_i-a_i)\right)
=2R a_k\le\frac{2R e^{2\beta}}{N}.
```

The middle equality follows from normalization. The final inequality uses logits in $`[-\beta,\beta]`$. This halves the initial bound via the common conditional mean. Each head may order the inputs independently because we bound a norm of a difference.

Sum over $`H`$ active heads. The query residual cancels, and $`u\mapsto u+f(u)`$ has Lipschitz constant at most $`1+M`$. For final states $`x,y`$ in the original order, the two margin inequalities give

```math
\begin{aligned}
&2\gamma\le(w_k-w_s)(x-y)\le2\Vert x-y\Vert ,\\
&\boxed{\gamma\le\frac{2HR(1+M)e^{2\beta}}{N}}.
\end{aligned}
```

[OneLayer.upper](Math/AttentionHead/ReLUUpper.lean) allows any real normed space, any globally $`M`$-Lipschitz map $`f`$, unit upper bounds for embeddings and readouts, and budgets $`\beta,R`$ on active heads. It does not require $`f(0)=0`$. Fixed budgets and bounded head count give $`O(1/N)`$. For a growing number of heads the explicit factor $`H`$ remains.

### 5.2. Supremum and sharp rate

Here $`H`$ is a fixed head cap. [OneLayer.optimum](Math/AttentionHead/ReLUOptimal.lean) takes the supremum of positive uniform margins at each $`n\ge2`$. For smaller $`n`$ the function is zero by convention because there is no competitor. For optimality restore the paper’s condition $`f(0)=0`$. The parameters, space and dimension may depend on length. There are two classes.

- With `p = false` the MLP needs only the zero condition and the Lipschitz bound.
- With `p = true` it must also have a ReLU circuit of depth at most $`2\lceil\log_2 n\rceil+2`$ with at most $`18n^2`$ units.

For both classes under $`H\ge3`$, $`M,R>0`$ and $`e^{\beta/\sqrt3}\ge2`$, theorem `bounds` gives

```math
\frac{MR}{4\sqrt3(N+1)}\le\gamma^*_{p,H}(n)
\le\frac{2HR(1+M)e^{2\beta}}{N}.
```

One explicit three-head network guarantees the lower bound. No maximizer is assumed. Since $`N+1\le2N`$, one may weaken the lower bound to $`MR/(8\sqrt3 N)`$. The theorem `optimal_order` proves in Mathlib’s `IsTheta` notation that $`\gamma^*_{p,H}(n)=\Theta(1/N)`$ as $`n\to\infty`$. For three heads the upper coefficient is $`6R(1+M)e^{2\beta}`$. The exponent is sharp. The best constant remains open. This result alone does not settle one or two heads, growing budgets or multiple attention layers.

## 6. Reproduction and scope

With dependencies built, run from the project root

```sh
lake build Math
lake env lean audits/ReLUPolynomial.lean
python3 audits/relu_polynomial_check.py
```

**End-to-end result.** [AttentionHead.PolyReLU.polynomial_relu](Math/AttentionHead/ReLUMargin.lean) chooses one set of parameters for each positive table length and admissible budgets before the table, query or competitor is chosen. For natural numbers `[NeZero n]` is equivalent to $`n\ge1`$. Neither injectivity of the table nor a unique maximum on arbitrary MLP inputs is required.

| Module | Lean verification |
|---|---|
| [ReLUReadout](Math/AttentionHead/ReLUReadout.lean) | Class selection on codes, value at zero, global Lipschitz bound and scalar estimate |
| [ReLUCircuit](Math/AttentionHead/ReLUCircuit.lean) | Layered `Net` circuits, signed transport, comparators, balanced trees, exact unit count and the $`18n^2`$ bound |
| [ReLUBlocks](Math/AttentionHead/ReLUBlocks.lean) | Seven blocks, dimension, read and write operators, unit input norms |
| [ReLUAttention](Math/AttentionHead/ReLUAttention.lean) | Three heads in causalMaskedLayerMap, budgets, cancellation and exact post-attention state |
| [ReLUMargin](Math/AttentionHead/ReLUMargin.lean) | Projections, residual, unit readout budget, exact `class_score` logits and lower bound against all competitors |
| [ReLUUpper](Math/AttentionHead/ReLUUpper.lean) | One-row edit and upper bound for any one-layer decoder |
| [ReLUOptimal](Math/AttentionHead/ReLUOptimal.lean) | Asymptotic upper bound, supremum, two-sided bounds and `IsTheta` for both classes |

`Net` charges zero ReLU units for linear maps. Serial composition adds depths and unit counts. Parallel composition requires equal depths. This models bias-free layered circuits and counts nonlinear units separately from weights. Depth counts hidden MLP layers.

- The [axiom check](audits/ReLUPolynomial.lean) reports the axioms of 22 results, including the final theorem. Only propext, Classical.choice and Quot.sound appeared.
- The [finite check](audits/relu_polynomial_check.py) covers 16,739 table–query pairs for $`1\le n\le5`$ at three amplitude ratios, yielding 50,217 cases. A further 1,338 checks compare the layered algorithm with the direct formula before scaling by $`M/4`$ and verify unit counts. Of these, 738 exhaust inputs from $`\{-1,0,1\}`$ at $`n=1,2`$. The rest use a fixed seed. These tests cover the post-attention readout.
- The sharp Lipschitz constant of this implementation and the matrix coefficient count remain analytic results. Neither is used in the Lean proof of Proposition 3.

## 7. Recommendations at the time of the audit

Report hidden depth and quadratic unit count in Proposition 3. Keep the three heads in Section 5 and replace the argument after the encoding formula. Remove the claims of exponential size for this implementation and an open polynomial-size exponent. Add the optimality consequence from Section 5.2 above and clarify $`n=1`$. Retain the qualifications on growing dimension and MLP depth, lack of control of the product of spectral norms, and distinction from the smooth class. The proof does not cover fixed MLP depth, fixed width or bounded weight precision. The audit itself did not change the manuscript or PDF.
