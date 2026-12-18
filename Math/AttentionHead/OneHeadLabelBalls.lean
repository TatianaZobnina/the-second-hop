module
public import Math.AttentionHead.OneHeadLabels
public import Math.AttentionHead.OneHeadLabelBump

/-! Appendix F. The closed balls are indexed by inputs, independently of labels. -/
public section
noncomputable section
namespace AttentionHead.OneHead.Labels

abbrev Sample (n : ℕ) := (Fin n → Fin n) × Fin n

variable {n : ℕ} {R : ℝ}

abbrev code (R : ℝ) (i : Sample n) := X R i.1 i.2

abbrev codeBall (R : ℝ) (i : Sample n) :=
  Metric.closedBall (code R i) (scale n R / 2)

theorem code_gap (ht : 0 < scale n R) (hu : scale n R ≤ 1) {i j : Sample n}
    (hne : i ≠ j) : scale n R < dist (code R i) (code R j) := by
  have hd := input_distance R i.1 j.1 i.2 j.2 hne
  rw [min_eq_right hu] at hd
  rw [dist_eq_norm]
  have hs : 1 < Real.sqrt 2 := by
    nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2), Real.sqrt_nonneg 2]
  exact (lt_mul_of_one_lt_right ht hs).trans_le hd

theorem balls_disjoint (ht : 0 < scale n R) (hu : scale n R ≤ 1) :
    Pairwise (fun i j : Sample n => Disjoint (codeBall R i) (codeBall R j)) := by
  intro i j h
  apply Metric.closedBall_disjoint_closedBall
  rw [add_halves]
  exact code_gap ht hu h

theorem zero_outside (hu : scale n R ≤ 1) (i : Sample n) :
    scale n R / 2 < ‖(0 : State n) - code R i‖ := by
  rw [zero_sub, norm_neg]
  exact lt_of_lt_of_le (by linarith : scale n R / 2 < 1) (Lip.code_radius R i.1 i.2)

theorem zero_not_mem (hu : scale n R ≤ 1) (i : Sample n) : 0 ∉ codeBall R i := by
  rw [codeBall, Metric.mem_closedBall, dist_eq_norm]
  exact (zero_outside hu i).not_ge

theorem other_outside (ht : 0 < scale n R) (hu : scale n R ≤ 1)
    {x : State n} {i j : Sample n} (hi : x ∈ codeBall R i) (hne : i ≠ j) :
    scale n R / 2 < ‖x - code R j‖ := by
  have hj : x ∉ codeBall R j := Set.disjoint_left.mp (balls_disjoint ht hu hne) hi
  rwa [codeBall, Metric.mem_closedBall, dist_eq_norm, not_le] at hj

theorem unique_ball (ht : 0 < scale n R) (hu : scale n R ≤ 1) (x : State n) :
    Set.Subsingleton {i : Sample n | x ∈ codeBall R i} := by
  intro i hi j hj
  by_contra h
  exact Set.disjoint_left.mp (balls_disjoint ht hu h) hi hj

/-- All three quantities vanish simultaneously, as needed for the finite sum. -/
theorem vanish_off_ball (ht : 0 < scale n R) {x : State n} {i : Sample n}
    (hx : x ∉ codeBall R i) :
    let φ := Bump.bump (code R i) (scale n R / 2)
    φ x = 0 ∧ fderiv ℝ φ x = 0 ∧ fderiv ℝ (fderiv ℝ φ) x = 0 := by
  rw [codeBall, Metric.mem_closedBall, dist_eq_norm, not_le] at hx
  have hr : 0 < scale n R / 2 := by positivity
  exact ⟨Bump.outside hr hx.le, Bump.deriv_zero hr hx.le, Bump.second_zero hr hx.le⟩

theorem bump_at_code (ht : 0 < scale n R) (hu : scale n R ≤ 1) (i j : Sample n) :
    Bump.bump (code R i) (scale n R / 2) (code R j) = if i = j then 1 else 0 := by
  classical
  by_cases h : i = j
  · subst j
    rw [ite_eq_left rfl, Bump.center]
  rw [ite_eq_right h]
  apply Bump.outside (by positivity)
  rw [← dist_eq_norm]
  exact (half_lt_self ht).le.trans (code_gap ht hu (Ne.symm h)).le

end AttentionHead.OneHead.Labels
