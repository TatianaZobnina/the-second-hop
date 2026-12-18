import Math.AttentionHead.ReLUOptimal

/- Standalone dependency audit for Proposition 3. Run after lake build Math. -/
open AttentionHead.PolyReLU
#print axioms PolyReadout.cancel
#print axioms PolyReadout.margin
#print axioms PolyReadout.encoded
#print axioms PolyReadout.zero
#print axioms PolyReadout.full_state
#print axioms PolyReadout.Net.readout
#print axioms PolyReadout.Net.quadratic
#print axioms dimension
#print axioms after_eq
#print axioms codes
#print axioms class_score
#print axioms gap_bound
#print axioms polynomial_relu
#check polynomial_relu

open AttentionHead.OneLayer
#print axioms AttentionHead.OneLayer.ordered
#print axioms AttentionHead.OneLayer.head
#print axioms AttentionHead.OneLayer.layer
#print axioms AttentionHead.OneLayer.upper
#print axioms achievable_upper
#print axioms upper_order
#print axioms witness
#print axioms bounds
#print axioms optimal_order
#check AttentionHead.OneLayer.upper
#check upper_order
#check bounds
#check optimal_order
