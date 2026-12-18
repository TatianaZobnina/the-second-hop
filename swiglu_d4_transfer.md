# Can the D4 simplification in Appendix D.3 hold for every decoder?

[Русский](swiglu_d4_transfer.ru.md)

> Historical record as of 18 December 2026. Some early experiments and working files remain in the private archive. See the [README](README.md) for current results and commands.

16 December 2026 · [D1–D6 definitions](icml2027/head_derivatives.tex) · [Recurrence](icml2027/model_and_main_results.tex) · [D.3 diagnostics](icml2027/swiglu_protocol.tex)

**Finding.** Even at the original budgets and with positive margin, D4 alone cannot represent the mixed derivative. In the family below a layer has a nonzero mixed difference with no D4 contribution. A general improvement keeps D3–D6 separate while summing them. Lean verifies the regrouping with the earlier coefficients through the finite-depth SwiGLU margin bound. Development commit 6fa5900 updated both upper bounds and Appendix D.3.

## 1. A counterexample to dropping D6

Keep two layers with two heads each, width $`5n`$, hidden width $`n`$, $`n\ge5`$, $`N=n+1`$, $`\beta=1/20`$, $`R=1/4`$ and $`w=1/5`$. Fix $`s_*=n-2,t_1=n-1,t_2=n`$ and $`k=1`$ in the paper’s indexing. These are network constants. The table and query remain arbitrary.

In decoder D.1 modify only the embedding of $`(t_1,t_2)`$ by adding $`\varepsilon e_k`$ to the query block, with $`\varepsilon=1/(4000N)`$. Its new norm is $`\sqrt{1/2+\varepsilon^2}<1`$. In **one** layer $`\ell`$ replace the zero bilinear form of the second head by

```math
B_*(x,y)=-\beta (P_Qx)_{s_*}(P_Qy)_k .
```

Its norm is $`\beta`$. The value operator remains $`-\lambda_\ell R P_{\rm dst}^{\top}P_V`$ with $`\lambda_\ell=N/Z_\ell`$ from the original construction. All other operators and radii stay fixed. Both layers preserve the key, value and query blocks in every row. Changes to pointers on short prefixes cannot enter the table keys or values.

On the four inputs of Section 4 the final query is fixed. The second head’s only varying logit occurs at row $`t_1`$ and equals $`-j\beta\varepsilon`$ for second bit $`j`$. Write $`b=1-\exp(-\beta\varepsilon)>0`$. The denominator is $`N-jb`$. Flipping the first bit $`i`$ changes only the value read from row $`s_*`$, from $`e_{t_1}/2`$ to $`e_{t_2}/2`$. Its logit is zero. Thus in the destination block

```math
\delta F_*=\frac{\lambda_\ell R}{2}\left(\frac1{N-b}-\frac1N\right)
(e_{t_1}-e_{t_2})\ne0 .
```

The query is constant under this head’s projections. One edit changes a value and the other changes a different row’s logit. The maps annihilate the incoming mixed difference. Only the distinct-index D6 term survives integration. The minus sign in $`B_*`$ fixes the sign.

- At $`\ell=1`$ the main head has fixed query and keys, and the edits affect values additively. Its mixed difference vanishes. Thus D4 vanishes across the first attention layer while the pre-MLP mixed difference has positive norm. A universal estimate cannot force zero generation of mixed differences at $`P=Q=Q'=0`$.
- At $`\ell=2`$ the final pointer after layer one is unchanged. The main head contributes $`2z_2(e_{t_1}-e_{t_2})`$ through D4. D6 in the second head strictly increases the norm. Cancellation is not guaranteed.

This rules out dropping blocks by analogy with D.1. Whether another nonzero term with a suitable coefficient could absorb D6 remains open.

### Why every input is still solved

When the start differs from $`s_*`$ or the marked pair is absent, the final row is computed as in D.1. Otherwise one unnormalized weight changes from 1 to $`1-b`$. Total variation from uniform is $`(N-1)b/[N(N-b)]\le b/N`$. The value norms are at most $`R/2`$, including the zero query value. The head output changes by at most $`R\beta\varepsilon/N`$.

A second-layer edit is amplified by the residual MLP by at most $`1.04`$ because $`1+2.1 w^3r_2<1.04`$. For a first-layer edit the additional factor is at most $`1.026\cdot 2R\beta\rho_1^2<1`$. Here $`1+2.1w^3r_1<1.026`$, and the main head of layer two reads the changed pointer only as a query, controlled by D1. The pointer residual does not reach the answer block directly. In layer two compare answer projections because the MLP reads and writes only there.

The loss in any pairwise score gap is at most

```math
2\cdot1.04 R\beta\varepsilon/N
=6.5\cdot10^{-6}/N^2 < 1/(104968N^2).
```

The original finite lower bound therefore ensures positive margin for each $`n\ge5`$. All four inputs use the same fixed decoder.

| Edited layer | Minimum margin at $`n=5`$ | D4 norm | D6 norm | Norm of sum |
|---|---:|---:|---:|---:|
| 1 | $`2.7350\cdot10^{-7}`$ | 0 | $`1.0187\cdot10^{-8}`$ | $`1.0187\cdot10^{-8}`$ |
| 2 | $`2.0843\cdot10^{-7}`$ | $`7.7367\cdot10^{-7}`$ | $`1.0230\cdot10^{-8}`$ | $`7.8390\cdot10^{-7}`$ |

Each margin covers 15,625 inputs. Contributions were measured on the four inputs before the MLP. Their assignment to D4 and D6 follows from the identities above.

## 2. A refinement for arbitrary heads

In the notation of the paper take $`b_0=\beta\rho^2`$, $`c=1+2b_0`$ and $`O=2\rho`$. For D1–D6 use the following coefficients after removing $`\alpha_k`$ from D2, D4 and D5 and $`\alpha_k\alpha_m`$ from D6.

```math
\begin{aligned}
&J_1=Rb_0,\quad J_2=Rc,\quad J_3=2R\beta^2\rho^3,\\
&J_4=4R\beta\rho(1+b_0),\quad J_5=J_4/2,\quad J_6=2R\beta\rho c.
\end{aligned}
```

Appendix A suffices for D2, D5 and D6. For D3 use $`\Vert d_k\Vert \le2R\rho`$ and Cauchy–Schwarz on two centered scalar projections. Each has variance at most $`\beta^2\rho^2`$ for unit directions. For D1 applying a unit functional gives a covariance with standard deviations bounded by $`R\rho`$ and $`\beta\rho`$. The argument also holds in a real Banach space.

### Sharpening D4

For a unit functional $`f`$ and unit directions $`v,w`$ set $`X_i=\mathcal B(v,x_i)/(\beta\rho)`$ and $`Y_i=f(Vx_i)/(R\rho)`$. Both lie in $`[-1,1]`$. Let $`u=|\mathbb{E}X|`$ and $`v_0=|\mathbb{E}Y|`$ under weights $`\alpha_i`$. Then

```math
\begin{aligned}
&|(X_k-\mathbb{E}X)(Y_k-\mathbb{E}Y)-\operatorname{Cov}(X,Y)|\\
&\le (1+u)(1+v_0)+\sqrt{(1-u^2)(1-v_0^2)}\\
&\le 2+u+v_0\le4 .
\end{aligned}
```

The last step uses $`uv_0+\sqrt{(1-u^2)(1-v_0^2)}\le1`$. The left side is the absolute normalized expression for $`f(b_k d_k-\partial_q o[v])`$. Multiplication by $`\lambda(w)`$ in D4 gives $`4R\beta^2\rho^3`$. The remaining two terms together contribute $`4R\beta\rho`$. Duality gives $`J_4`$. If any of $`R,\beta`$ or $`\rho`$ vanishes, the corresponding terms vanish directly. This needs neither orthogonal blocks nor a special parameterization.

### Sum before merging indices

For directions $`v,w`$ set $`m_v=\sum_k\alpha_k\Vert v_k\Vert`$ and $`d_{vw}=\sum_k\alpha_k\Vert v_k\Vert \Vert w_k\Vert`$. The sums **include the query as a key**. Substituting $`q=x_j`$ in the chain rule gives

```math
\Vert D^2F_j[v,w]\Vert \le
J_3\Vert v_j\Vert \Vert w_j\Vert +
J_4(\Vert v_j\Vert m_w+\Vert w_j\Vert m_v)+J_5d_{vw}+J_6 m_vm_w .
```

We extend the D6 double sum to the diagonal only in the nonnegative bound. We no longer count the local row again as a separate block.

On the four-input surface, for $`v=A,w=C_u`$ we have $`m_v,m_w\le P+aO`$ and $`d_{vw}\le P^2+2aOP`$. Outside $`U`$ both local norms are at most $`P`$. On $`U`$ one is bounded by $`O`$ and the other by $`P`$. With $`P\le ap`$ and $`P\le O`$ the bound outside $`U`$ is $`a^2 F`$ and the bound inside $`U`$ is $`a F'`$.

```math
F=J_3 p^2+2J_4p(p+O)+J_5(p^2+2Op)+J_6(p+O)^2,
```

```math
F'=J_3Op+2J_4O(p+O)+J_5 O(p+2O)+2J_6 O(p+O).
```

Inside the union we used $`P^2\le OP`$ and $`(P+aO)^2\le2Oa(p+O)`$. Even with the verified coarse coefficients $`J_3=J_4=K`$ and $`J_5=J_6=K/2`$, we obtain $`F=K(4p^2+4pO+O^2/2)`$ and $`F'=K(4.5Op+4O^2)`$ in place of $`10K(p+O)^2`$ and $`13KO(p+O)`$. The D6 term survives at $`p=0`$.

### Recurrence and possible refinements

Let $`G=J_1+J_2`$ and $`J=J_2`$. Outside its own group the derivative bound on a first difference is $`GP+JaO`$. Outside $`U`$ the mixed difference propagates by at most $`GQ+JaQ'`$. On $`U`$ the corresponding bound is $`(G+J)Q'+JQ`$ because $`a\le1`$ and the two groups carry mass at most $`2a`$. Thus

```math
\begin{aligned}
&\tilde p=p+H(Gp+JO),\\
&\tilde\theta=\theta+H(G\theta+Jp'+F),\\
&\tilde p'=p'+H((G+J)p'+J\theta+F').
\end{aligned}
```

The MLP update, radii, length condition, zero initialization and final bound $`8e^{2\Delta}\theta_L/N^2`$ remain unchanged. By $`G,J\le K'`$ and nonnegativity, the new recurrence is componentwise no larger than the original, including at zero budgets.

## 3. Numerical effect

For the paper’s common budgets at $`N=6`$ use the same slack $`1+10^{-12}`$, the same $`\Delta`$ and identical MLP estimates.

| Variant | Margin upper bound |
|---|---:|
| Original | 28.19637 |
| Manuscript regrouping with original $`K,K/2`$ | 5.76302 |
| Also refine D4 only | 5.57417 |
| Also refine D3 and D5 | 5.14414 |
| Also refine D1 and propagate D2 separately | 2.26269 |

The cumulative improvement is a factor of 12.46. Refining D4 alone after regrouping reduces the bound by about 3.3%. The earlier factor of 4,112 in D.3 also excluded blocks for a specific network and used measured inputs. The two factors are not directly comparable. The remaining ratio to the original network is about $`8.27\cdot10^6`$.

These numbers come from exploratory runs. This edition includes the [paper experiments](icml2027/swiglu_checks.py). The modification in Section 1 has an analytic justification only.

## 4. What Lean verifies

The following steps were checked in AttentionHead.Regroup.

1. [hessian](Math/AttentionHead/RegroupHessian.lean) sums D3–D6 over all visible keys using the original coefficients $`K,K,K/2,K/2`$.
2. [scale and compare](Math/AttentionHead/RegroupScalar.lean) normalize the bound and compare it with the original.
3. [masked_scaled and mixed_bound](Math/AttentionHead/RegroupMasked.lean) give branches $`a^2 F`$ and $`aF'`$ from Section 2 and integrate them for one head. The linear term remains. The local proof uses $`0\le a\le 1`$, $`0\le P\le O`$, $`P\le ap`$ and $`|S|\bar\alpha,|T|\bar\alpha\le a`$ explicitly. Before normalization the layer also uses `masked_raw` and `mixed_raw`.
4. [layer_step](Math/AttentionHead/RegroupLayer.lean) sums all heads with the residual. For $`M=P+aO`$ and $`D=P^2+2aOP`$ it gives $`K(P^2+2PM+D/2+M^2/2)`$ outside the groups and $`K(OP+2OM+D/2+M^2/2)`$ inside. The first-difference estimate and linear propagation are unchanged. The [RegroupCheck](audits/RegroupCheck.lean) compares all 39 inputs with `causalMaskedLayer_fourPoint_envelope_step`. This step requires no $`P\le ap`$ and does not divide by $`a`$.

5. [normalized_layer](Math/AttentionHead/RegroupRecurrence.lean) propagates the bounds through the residual MLP. All 40 inputs match the original layer theorem. `Covers` requires nonnegativity of the triple and $`P\le ap`$, $`Q\le a^2\theta`$ and $`Q'\le ap'`$. The theorem preserves this invariant. The radii imply $`P\le O`$, with no restriction $`ap\le O`$. The step uses $`G=J=K'`$ and the original $`K,K/2`$. The theorem `step_compare` compares the two updates at identical inputs.

6. [network_majorized and recurrence_compare](Math/AttentionHead/RegroupDepth.lean) prove the three bounds at every depth by induction and compare the two recurrences. All 44 inputs match the original network theorem. Only the recurrence function changes in the conclusion. For identical nonnegative coefficients in the first $`L`$ layers, the first coordinate agrees and both mixed coordinates are no larger. Equality is possible.

7. [swiglu_margin](Math/AttentionHead/RegroupMargin.lean) and [swiglu_margin_finite, swiglu_margin_caps](Math/AttentionHead/RegroupCoordinate.lean) prove $`\gamma \le 8\theta _L e^{2\Delta }/N^2`$ with the regrouped recurrence. The three variants retained their 34, 20 and 22 inputs. Lean checked definitional equality of the initial-radius conditions at index zero. Only the coefficient function changes in the conclusions. By `theta_caps_le_paper` the refinement holds at the same common budgets over the first $`L`$ layers.

From the project root run `lake build Math && lake env lean audits/RegroupCheck.lean`.

## 5. Certified bounds at N = 6

[RegroupBudgets](Math/AttentionHead/RegroupBudgets.lean) defines exact real budgets. With $`b=1+10^{-12}`$ take $`\beta =b/20`$, $`R=b/4`$, $`W^3=b^3/100`$ and $`W>0`$. The slack applies to each of the three norms. Lean checks the maximum over both layers, $`0.23939825625\le \Delta \le 0.239398256251`$, the condition $`4e^\Delta \le 6`$ and an enclosure of $`e^{2\Delta }`$ via a series remainder.

[RegroupNumeric](Math/AttentionHead/RegroupNumeric.lean) checks both recurrences at identical budgets. Write $`U`$ for the right side of the margin bound.

| Variant | Interval for θ₂ | Strict interval for U | Nearest, 4 decimals | Upward, 4 decimals |
|---|---|---|---:|---:|
| Original | [78.60806381, 78.60806382] | (28.19637440, 28.19637445) | 28.1964 | 28.1964 |
| Regrouped | [16.06658759, 16.06658760] | (5.76301586, 5.76301588) | 5.7630 | 5.7631 |

The original bound divided by the revised one lies strictly between 4.892 and 4.893 for this example. [RegroupExample](Math/AttentionHead/RegroupExample.lean) verifies domination of seven coefficients across both layers in Appendix D and applies the two theorems to the same margin. Since 5.7630 is below the new right side, use $`\gamma <5.7631`$ or $`\gamma <5.76301588`$ for an upper bound.

This certificate covers the mathematical formulas with exact real parameters. It excludes the float64 implementation, random networks, the Section 1 counterexample and the further coefficient refinements.
