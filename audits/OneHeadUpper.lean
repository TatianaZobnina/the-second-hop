import Math.AttentionHead.OneHeadUpper

/- Run with lake env lean audits/OneHeadUpper.lean after building Math. -/
open AttentionHead.OneHead
#print axioms dimension
#print axioms embed_norm
#print axioms read_bound
#print axioms budgets
#print axioms row_bound
#print axioms X_eq
#print axioms X_query
#print axioms X_table
#print axioms read_X
#print axioms lipschitz_upper
#print axioms curvature_upper
#print axioms smooth_upper
#check lipschitz_upper
#check curvature_upper
#check smooth_upper
