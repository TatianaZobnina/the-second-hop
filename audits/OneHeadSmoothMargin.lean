import Math.AttentionHead.OneHeadSmoothMargin

/- Run with lake env lean audits/OneHeadSmoothMargin.lean after building Math. -/
open AttentionHead.OneHead.Smooth
#print axioms coeff_pos
#print axioms coeff_bounds
#print axioms gap_pos
#print axioms gap_eq
#print axioms class_score
#print axioms exact_gap
#print axioms solves
#print axioms solves_iff
#print axioms witness
#print axioms scaled_gap
#print axioms normalized_limit
#print axioms attainment
#check exact_gap
#check solves_iff
#check normalized_limit
#check attainment
