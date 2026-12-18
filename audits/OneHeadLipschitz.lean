import Math.AttentionHead.OneHeadLipschitz

/- Run with lake env lean audits/OneHeadLipschitz.lean after building Math. -/
open AttentionHead
#print axioms FiniteExtension.nonexpansive
#print axioms FiniteExtension.extend
#print axioms OneHead.Lip.code_distance
#print axioms OneHead.Lip.code_radius
#print axioms OneHead.Lip.extension
#print axioms OneHead.Lip.witness
#print axioms OneHead.Lip.maximum
#print axioms OneHead.Lip.supremum
#check FiniteExtension.extend
#check OneHead.Lip.witness
#print OneHead.Lip.margins
#check OneHead.Lip.maximum
#check OneHead.Lip.supremum
