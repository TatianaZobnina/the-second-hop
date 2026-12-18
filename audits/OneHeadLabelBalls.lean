import Math.AttentionHead.OneHeadLabelBalls

/- Appendix F. No label map, distinct-label premise or dimension bound. -/
open AttentionHead.OneHead AttentionHead.OneHead.Labels

example {n : ℕ} {R : ℝ} (ht : 0 < scale n R) (hu : scale n R ≤ 1) :
    let B := fun i : (Fin n → Fin n) × Fin n =>
      Metric.closedBall (X R i.1 i.2) (scale n R / 2)
    (Pairwise fun i j => Disjoint (B i) (B j)) ∧ ∀ i, 0 ∉ B i :=
  ⟨balls_disjoint ht hu, zero_not_mem hu⟩

#print axioms Labels.input_distance
#print axioms Labels.code_gap
#print axioms Labels.balls_disjoint
#print axioms Labels.zero_outside
#print axioms Labels.zero_not_mem
#print axioms Labels.other_outside
#print axioms Labels.unique_ball
#print axioms Labels.vanish_off_ball
#print axioms Labels.bump_at_code
