import Math.AttentionHead.OneHeadLabelTwoHop

open AttentionHead.OneHead

/- The original smooth class, the interpolation lower bound, and the same
upper bound as in Theorem 2. No rectangle data are assumed. -/
example {n : ℕ} {R M M' : ℝ} (hn : 3 ≤ n) (hr : 0 < R)
    (hu : R / (n + 1 : ℝ) ≤ 1) (hm : 0 < M) (hc : 0 < M') :
    let t := R / (n + 1 : ℝ)
    let G := sSup (smoothMargins n R M M')
    max (Smooth.gap n R (Smooth.coeff M M')) (min (M * t / 12) (M' * t^2 / 120)) ≤ G ∧
      G ≤ min (sSup (Lip.margins n R M)) (M' * t^2) := by
  exact ⟨max_le (smooth_bounds hn hr hm hc).1 (Labels.twoHop_bounds hn hr hu hm.le hc.le).1,
    Labels.twoHop_upper hn hr.le hm.le hc.le⟩

#print axioms Labels.twoHop_margins
#print axioms Labels.twoHop_rectangle
#print axioms Labels.twoHop_factor
#print axioms Labels.twoHop_bounds
#print axioms Labels.twoHop_curvature
#print axioms Labels.twoHop_upper
