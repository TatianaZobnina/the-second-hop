import Math.AttentionHead.OneHeadSmooth

/- Run with lake env lean audits/OneHeadSmooth.lean after building Math. -/
open AttentionHead.OneHead.Smooth
#print axioms weight_pos
#print axioms weight_smooth
#print axioms weight_deriv
#print axioms weight_second
#print axioms weight_deriv_le
#print axioms weight_second_le
#print axioms weight_radius
#print axioms normalized_smooth
#print axioms normalized_deriv
#print axioms normalized_second
#print axioms normalized_deriv_le
#print axioms normalized_second_le
#print axioms normalized_hessian_le
#print axioms mlp_zero
#print axioms mlp_smooth
#print axioms mlp_deriv_le
#print axioms mlp_second_le
#print axioms mlp_hessian_le
#print axioms residual_second_le
#print axioms certified
#print axioms mlp_lipschitz
#check mlp_deriv_le
#check mlp_hessian_le
#check residual_second_le
#check certified
#check mlp_lipschitz
