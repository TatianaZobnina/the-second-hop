import Math.AttentionHead.OneHeadComparison

/- Run with lake env lean audits/OneHeadComparison.lean after building Math. -/
open AttentionHead.OneHead
#print axioms relu_subset
#print axioms relu_bounds
#print axioms smooth_bounds
#print axioms lip_order
#print axioms relu_order
#print axioms smooth_order
#print axioms strict_separation
#print axioms eventually_strict
#print axioms comparison
#print Lip.margins
#print reluMargins
#print smoothMargins
#check strict_separation
#check eventually_strict
#check comparison
