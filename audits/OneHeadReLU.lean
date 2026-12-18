import Math.AttentionHead.OneHeadReLUCircuit

/- Run with lake env lean audits/OneHeadReLU.lean after building Math. -/
open AttentionHead.OneHead
#print axioms relu_code
#print axioms relu_bound
#print axioms write_norm
#print axioms relu_zero
#print axioms relu_lipschitz
#print axioms relu_class_score
#print axioms relu_gap
#print axioms relu_solves
#print axioms relu_net
#print axioms relu_size
#print axioms relu_polynomial_size
#print axioms polynomial_relu
#check relu_gap
#check polynomial_relu
