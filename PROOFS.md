# Proof index

The order follows Appendix B, then Appendix F. If your reader ignores line anchors, search the linked file for the declaration's last component.

## Theorem 1 · Multilayer bound and attention-only case

| Lean declaration | File and line |
|---|---|
| `AttentionHead.Regroup.attention_margin` | [RegroupAttention.lean L20](Math/AttentionHead/RegroupAttention.lean#L20) |
| `AttentionHead.Regroup.smooth_margin_finite` | [RegroupMargin.lean L144](Math/AttentionHead/RegroupMargin.lean#L144) |

## Theorem 2 · Comparison on a common uniform head

| Lean declaration | File and line |
|---|---|
| `AttentionHead.OneHead.comparison` | [OneHeadComparison.lean L137](Math/AttentionHead/OneHeadComparison.lean#L137) |
| `AttentionHead.OneHead.strict_separation` | [OneHeadComparison.lean L116](Math/AttentionHead/OneHeadComparison.lean#L116) |
| `AttentionHead.OneHead.Lip.maximum` | [OneHeadLipschitz.lean L110](Math/AttentionHead/OneHeadLipschitz.lean#L110) |
| `AttentionHead.FiniteExtension.extend` | [FiniteExtension.lean L120](Math/AttentionHead/FiniteExtension.lean#L120) |
| `AttentionHead.OneHead.polynomial_relu` | [OneHeadReLUCircuit.lean L68](Math/AttentionHead/OneHeadReLUCircuit.lean#L68) |
| `AttentionHead.OneHead.Smooth.attainment` | [OneHeadSmoothMargin.lean L115](Math/AttentionHead/OneHeadSmoothMargin.lean#L115) |

## Four inputs and the mixed difference

| Lean declaration | File and line |
|---|---|
| `AttentionHead.pcChooseLatePositions` | [PointerChasing.lean L270](Math/AttentionHead/PointerChasing.lean#L270) |
| `AttentionHead.pcAnswer_fourCorners` | [PointerChasing.lean L166](Math/AttentionHead/PointerChasing.lean#L166) |
| `AttentionHead.pcInputSquare_full_locality` | [PointerChasing.lean L348](Math/AttentionHead/PointerChasing.lean#L348) |
| `AttentionHead.fourPoint_margin_le_half_mixedNorm` | [MaskedSoftmax.lean L3617](Math/AttentionHead/MaskedSoftmax.lean#L3617) |
| `FourPoint.fourPoint_identity_paper_notation` | [FourPoint.lean L441](Math/FourPoint.lean#L441) |

## Head derivatives, residual layers and depth induction

| Lean declaration | File and line |
|---|---|
| `AttentionHead.head_gradient_action_norm_le` | [GradientHessian.lean L556](Math/AttentionHead/GradientHessian.lean#L556) |
| `AttentionHead.head_hessian_action_eq_explicit_blocks` | [GradientHessian.lean L1329](Math/AttentionHead/GradientHessian.lean#L1329) |
| `AttentionHead.Regroup.hessian` | [RegroupHessian.lean L16](Math/AttentionHead/RegroupHessian.lean#L16) |
| `AttentionHead.Regroup.layer_step` | [RegroupLayer.lean L17](Math/AttentionHead/RegroupLayer.lean#L17) |
| `AttentionHead.Regroup.normalized_layer` | [RegroupRecurrence.lean L104](Math/AttentionHead/RegroupRecurrence.lean#L104) |
| `AttentionHead.SmoothResidualMLP.residual_mixedDiff_bound` | [MLPResidual.lean L1284](Math/AttentionHead/MLPResidual.lean#L1284) |
| `AttentionHead.Regroup.network_majorized` | [RegroupDepth.lean L16](Math/AttentionHead/RegroupDepth.lean#L16) |

## SiLU and SwiGLU derivative bounds

| Lean declaration | File and line |
|---|---|
| `AttentionHead.silu_deriv_abs_le_eleven_tenths` | [MLPActivations.lean L697](Math/AttentionHead/MLPActivations.lean#L697) |
| `AttentionHead.silu_second_deriv_abs_le_half` | [MLPActivations.lean L275](Math/AttentionHead/MLPActivations.lean#L275) |
| `AttentionHead.swigluSmoothResidualMLP` | [SwiGLU.lean L855](Math/AttentionHead/SwiGLU.lean#L855) |
| `AttentionHead.FiniteCausalSwiGLUData.smoothMLPData` | [SwiGLUFiniteDepth.lean L66](Math/AttentionHead/SwiGLUFiniteDepth.lean#L66) |

## Proposition 5 and Appendix D.1 · Two-layer SwiGLU witness

| Lean declaration | File and line |
|---|---|
| `AttentionHead.SwiGLULower.gap_eq` | [SwiGLULowerMargin.lean L61](Math/AttentionHead/SwiGLULowerMargin.lean#L61) |
| `AttentionHead.SwiGLULower.finite_greatest` | [SwiGLULowerFinite.lean L154](Math/AttentionHead/SwiGLULowerFinite.lean#L154) |
| `AttentionHead.SwiGLULower.exists_admissible` | [SwiGLULowerFinite.lean L162](Math/AttentionHead/SwiGLULowerFinite.lean#L162) |
| `AttentionHead.SwiGLULower.two_sided` | [SwiGLULowerFinite.lean L181](Math/AttentionHead/SwiGLULowerFinite.lean#L181) |
| `AttentionHead.SwiGLULower.finite_margin_limit` | [SwiGLULowerLimit.lean L102](Math/AttentionHead/SwiGLULowerLimit.lean#L102) |
| `AttentionHead.SwiGLULower.limit_pos` | [SwiGLULowerLimit.lean L85](Math/AttentionHead/SwiGLULowerLimit.lean#L85) |

## Regrouped recurrence and numerical certificate

| Lean declaration | File and line |
|---|---|
| `AttentionHead.Regroup.swiglu_margin_finite` | [RegroupCoordinate.lean L90](Math/AttentionHead/RegroupCoordinate.lean#L90) |
| `AttentionHead.Regroup.swiglu_margin_caps` | [RegroupCoordinate.lean L62](Math/AttentionHead/RegroupCoordinate.lean#L62) |
| `AttentionHead.Regroup.recurrence_compare` | [RegroupDepth.lean L114](Math/AttentionHead/RegroupDepth.lean#L114) |
| `AttentionHead.Regroup.Budgets.model_caps` | [RegroupExample.lean L29](Math/AttentionHead/RegroupExample.lean#L29) |
| `AttentionHead.Regroup.Budgets.decoder_bounds` | [RegroupExample.lean L49](Math/AttentionHead/RegroupExample.lean#L49) |
| `AttentionHead.Regroup.Budgets.bounds` | [RegroupNumeric.lean L58](Math/AttentionHead/RegroupNumeric.lean#L58) |
| `AttentionHead.Regroup.Budgets.rounding` | [RegroupNumeric.lean L73](Math/AttentionHead/RegroupNumeric.lean#L73) |

## Proposition 3 · Three-head polynomial ReLU construction

| Lean declaration | File and line |
|---|---|
| `AttentionHead.PolyReLU.polynomial_relu` | [ReLUMargin.lean L102](Math/AttentionHead/ReLUMargin.lean#L102) |

## Proposition 4 · Variable heads and optimal order

| Lean declaration | File and line |
|---|---|
| `AttentionHead.OneLayer.upper` | [ReLUUpper.lean L119](Math/AttentionHead/ReLUUpper.lean#L119) |
| `AttentionHead.OneLayer.bounds` | [ReLUOptimal.lean L64](Math/AttentionHead/ReLUOptimal.lean#L64) |
| `AttentionHead.OneLayer.optimal_order` | [ReLUOptimal.lean L75](Math/AttentionHead/ReLUOptimal.lean#L75) |

## Appendix F · Arbitrary labels and two-hop specialization

| Lean declaration | File and line |
|---|---|
| `AttentionHead.OneHead.Labels.maximum` | [OneHeadLabels.lean L165](Math/AttentionHead/OneHeadLabels.lean#L165) |
| `AttentionHead.OneHead.Labels.fixedRow_maximum` | [OneHeadFixedRow.lean L43](Math/AttentionHead/OneHeadFixedRow.lean#L43) |
| `AttentionHead.OneHead.Labels.interpolate_budgets` | [OneHeadLabelSum.lean L125](Math/AttentionHead/OneHeadLabelSum.lean#L125) |
| `AttentionHead.OneHead.Labels.smooth_witness` | [OneHeadLabelMargin.lean L83](Math/AttentionHead/OneHeadLabelMargin.lean#L83) |
| `AttentionHead.OneHead.Labels.smooth_lower` | [OneHeadLabelMargin.lean L116](Math/AttentionHead/OneHeadLabelMargin.lean#L116) |
| `AttentionHead.OneHead.Labels.Rectangle.smooth_bounds` | [OneHeadLabelMargin.lean L121](Math/AttentionHead/OneHeadLabelMargin.lean#L121) |
| `AttentionHead.OneHead.Labels.twoHop_bounds` | [OneHeadLabelTwoHop.lean L81](Math/AttentionHead/OneHeadLabelTwoHop.lean#L81) |
| `AttentionHead.OneHead.Labels.twoHop_upper` | [OneHeadLabelTwoHop.lean L105](Math/AttentionHead/OneHeadLabelTwoHop.lean#L105) |
