import Math.AttentionHead.OneHeadLabelMargin

open AttentionHead AttentionHead.OneHead AttentionHead.OneHead.Labels

/- The paper hypotheses, including arbitrary labels with no table-dependence premise. -/
example {n : ℕ} (hn : 3 ≤ n) (y : Label n) {R M M' : ℝ} (hr : 0 < R)
    (hu : R / (n + 1 : ℝ) ≤ 1) (hm : 0 < M) (hc : 0 < M') :
    let t := R / (n + 1 : ℝ)
    let a := min (M * t / 12) (M' * t^2 / 120)
    (∃ D : SmoothResidualMLP (State n),
      D.radius = 1 + R ∧ D.lipschitz = M ∧ D.curvature = M' ∧
      (∀ p s j, read j (OneLayer.finalState (layer n R) D.f embed p s) =
        if j = y p s then a else 0) ∧
      0 < a ∧ IsGreatest {g : ℝ | Labels.Solves y R D.f g} a) ∧
    a ≤ sSup (Labels.smoothMargins y R M M') := by
  have ht : 0 < scale n R := by unfold scale; positivity
  have h : 2 ≤ n := by omega
  obtain ⟨D, _, hd, hl, hk, _, _, _, _, hs, ha, hg⟩ := smooth_witness y h ht hu hm hc
  exact ⟨⟨D, hd, hl, hk, hs, ha, hg⟩, smooth_lower y h ht hu hm.le hc.le⟩

#print axioms Labels.decoder
#print axioms Labels.class_score
#print axioms Labels.exact_gap
#print axioms Labels.attained
#print axioms Labels.smooth_witness
#print axioms Labels.smooth_bddAbove
#print axioms Labels.smooth_lower
#print axioms Labels.Rectangle.smooth_bounds
