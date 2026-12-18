import Math.AttentionHead.OneHeadCubic

/- Run with lake env lean audits/OneHeadCubic.lean after building Math. -/
open AttentionHead.OneHead.Smooth
#print axioms project_le
#print axioms query_le
#print axioms action_le
#print axioms tri_apply
#print axioms tri_le
#print axioms tri_norm_le
#print axioms tri_norm
#print axioms cubic_coord
#print axioms cubic_le
#print axioms project_norm_sq
#print axioms cubic_project
#print axioms cubic_smooth
#print axioms cubic_deriv
#print axioms cubic_deriv_le
#print axioms cubic_second_action
#print axioms cubic_second_action_le
#print axioms cubic_second_eq
#print axioms cubic_second_le
#check tri_norm
#check cubic_deriv_le
#check cubic_second_le
#check cubic_second_action_le
#check cubic_project
#check project_norm_sq
