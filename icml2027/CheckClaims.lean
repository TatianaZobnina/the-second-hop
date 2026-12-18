/- Run from the repository root after lake build:
   lake env lean icml2027/CheckClaims.lean
   These commands report dependencies. They do not compare the paper to Lean. -/
import Math.AttentionHead

open AttentionHead

-- Inspect the quantified hypotheses and the two finite-depth conclusions.
#check Regroup.attention_margin
#check Regroup.smooth_margin_finite
#print axioms Regroup.attention_margin
#print axioms Regroup.smooth_margin_finite

-- Theorem 2 on a common uniform head.
#check OneHead.comparison
#check OneHead.strict_separation
#print axioms OneHead.comparison
#print axioms OneHead.strict_separation
#print axioms OneHead.Lip.maximum
#print axioms FiniteExtension.extend
#print axioms OneHead.polynomial_relu
#print axioms OneHead.Smooth.attainment

-- The four tables, derivative estimates, and layerwise propagation.
#print axioms pcChooseLatePositions
#print axioms pcAnswer_fourCorners
#print axioms pcInputSquare_full_locality
#print axioms fourPoint_margin_le_half_mixedNorm
#print axioms FourPoint.fourPoint_identity_paper_notation
#print axioms head_gradient_action_norm_le
#print axioms head_hessian_action_eq_explicit_blocks
#print axioms Regroup.hessian
#print axioms Regroup.layer_step
#print axioms Regroup.normalized_layer
#print axioms SmoothResidualMLP.residual_mixedDiff_bound
#print axioms Regroup.network_majorized

-- The scalar SiLU bounds and the concrete SwiGLU instance.
#print axioms silu_deriv_abs_le_eleven_tenths
#print axioms silu_second_deriv_abs_le_half
#print axioms swigluSmoothResidualMLP
#print axioms FiniteCausalSwiGLUData.smoothMLPData

-- Proposition 5 and Appendix D.1. The greatest margin is for this decoder at each length.
#check SwiGLULower.gap_eq
#check SwiGLULower.finite_greatest
#check SwiGLULower.exists_admissible
#check SwiGLULower.two_sided
#check SwiGLULower.finite_margin_limit
#check SwiGLULower.limit_pos
#print axioms SwiGLULower.gap_eq
#print axioms SwiGLULower.finite_greatest
#print axioms SwiGLULower.exists_admissible
#print axioms SwiGLULower.two_sided
#print axioms SwiGLULower.finite_margin_limit
#print axioms SwiGLULower.limit_pos

-- Regrouping and the common-budget certificate at N = 6.
#print axioms Regroup.swiglu_margin_finite
#print axioms Regroup.swiglu_margin_caps
#print axioms Regroup.recurrence_compare
#print axioms Regroup.Budgets.model_caps
#print axioms Regroup.Budgets.decoder_bounds
#print axioms Regroup.Budgets.bounds
#print axioms Regroup.Budgets.rounding

-- One-layer Lipschitz decoders and the polynomial ReLU witness.
#check PolyReLU.polynomial_relu
#check OneLayer.upper
#check OneLayer.bounds
#check OneLayer.optimal_order
#print axioms PolyReLU.polynomial_relu
#print axioms OneLayer.upper
#print axioms OneLayer.bounds
#print axioms OneLayer.optimal_order

-- Appendix F. Arbitrary labels and the specialization to two lookups.
#print axioms OneHead.Labels.maximum
#print axioms OneHead.Labels.fixedRow_maximum
#print axioms OneHead.Labels.interpolate_budgets
#check OneHead.Labels.smooth_witness
#print axioms OneHead.Labels.smooth_witness
#print axioms OneHead.Labels.smooth_lower
#check OneHead.Labels.Rectangle.smooth_bounds
#print axioms OneHead.Labels.Rectangle.smooth_bounds
#check OneHead.Labels.twoHop_bounds
#print axioms OneHead.Labels.twoHop_bounds
#check OneHead.Labels.twoHop_upper
#print axioms OneHead.Labels.twoHop_upper
