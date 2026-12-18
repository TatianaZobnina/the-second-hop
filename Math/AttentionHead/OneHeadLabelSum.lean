module
public import Math.AttentionHead.OneHeadLabelBalls

/-! Appendix F. Near every point the finite sum equals one term or zero.
Equality on a neighborhood transfers both Fréchet derivatives, even on a sphere. -/
public section
noncomputable section
namespace AttentionHead.OneHead.Labels

open Filter Topology
variable {n : ℕ} {R a : ℝ} (y : Label n)

def term (R a : ℝ) (i : Sample n) (x : State n) : State n :=
  Bump.bump (code R i) (scale n R / 2) x • (a • unitVec (ans (y i.1 i.2)))

def interpolate (R a : ℝ) (x : State n) : State n :=
  ∑ i : Sample n, term y R a i x

theorem interpolate_eq (R a : ℝ) (x : State n) :
    interpolate y R a x = a • ∑ i : Sample n,
      Bump.bump (code R i) (scale n R / 2) x • unitVec (ans (y i.1 i.2)) := by
  rw [interpolate, Finset.smul_sum]
  exact Finset.sum_congr rfl fun _ _ => smul_comm _ _ _

theorem interpolate_smooth (R a : ℝ) : ContDiff ℝ 2 (interpolate y R a) := by
  unfold interpolate
  apply ContDiff.sum
  intro i _
  exact (Bump.smooth _ _).smul contDiff_const

theorem interpolate_code (ht : 0 < scale n R) (hu : scale n R ≤ 1) (a : ℝ) (j : Sample n) :
    interpolate y R a (code R j) = a • unitVec (ans (y j.1 j.2)) := by
  classical
  simp [interpolate, term, bump_at_code ht hu, ite_smul]

private theorem term_local_zero (ht : 0 < scale n R) (a : ℝ) {x : State n} {i : Sample n}
    (hi : x ∉ codeBall R i) : term y R a i =ᶠ[𝓝 x] 0 := by
  have hc : IsClosed (codeBall R i) := Metric.isClosed_closedBall
  filter_upwards [hc.isOpen_compl.mem_nhds hi] with z hz
  rw [term, (vanish_off_ball ht (i := i) (x := z) hz).1, zero_smul]
  rfl

theorem local_zero (ht : 0 < scale n R) (a : ℝ) {x : State n}
    (hx : ∀ i, x ∉ codeBall R i) : interpolate y R a =ᶠ[𝓝 x] 0 := by
  have all : ∀ᶠ z in 𝓝 x, ∀ i, term y R a i z = 0 :=
    eventually_all.mpr fun i => term_local_zero y ht a (hx i)
  filter_upwards [all] with z hz
  exact Finset.sum_eq_zero fun i _ => hz i

theorem local_term (ht : 0 < scale n R) (hu : scale n R ≤ 1) (a : ℝ)
    {x : State n} {i : Sample n} (hx : x ∈ codeBall R i) :
    interpolate y R a =ᶠ[𝓝 x] term y R a i := by
  have all : ∀ᶠ z in 𝓝 x, ∀ j, j ≠ i → term y R a j z = 0 := by
    apply eventually_all.mpr
    intro j
    by_cases h : j = i
    · exact Eventually.of_forall fun _ h' => (h' h).elim
    have hj : x ∉ codeBall R j := Set.disjoint_left.mp (balls_disjoint ht hu (Ne.symm h)) hx
    filter_upwards [term_local_zero y ht a hj] with z hz
    exact fun _ => hz
  filter_upwards [all] with z hz
  exact Finset.sum_eq_single_of_mem i (Finset.mem_univ _) fun j _ hj => hz j hj

theorem interpolate_zero (ht : 0 < scale n R) (hu : scale n R ≤ 1) (a : ℝ) :
    interpolate y R a 0 = 0 :=
  (local_zero y ht a (zero_not_mem hu)).eq_of_nhds

private theorem term_bounds (ht : 0 < scale n R) (ha : 0 ≤ a) (i : Sample n) (x : State n) :
    ‖fderiv ℝ (term y R a i) x‖ ≤ 6 * a / (scale n R / 2) ∧
    ‖fderiv ℝ (fderiv ℝ (term y R a i)) x‖ ≤ 30 * a / (scale n R / 2)^2 := by
  let r := scale n R / 2
  have hr : 0 < r := half_pos ht
  let φ := Bump.bump (code R i) r
  let v := a • unitVec (ans (y i.1 i.2))
  have hv : ‖v‖ = a := by simp [v, norm_smul, Real.norm_of_nonneg ha]
  have hs : ContDiff ℝ 2 φ := Bump.smooth _ _
  let L := (ContinuousLinearMap.smulRightL ℝ (State n) (State n)).flip v
  have hL (u : State n →L[ℝ] ℝ) : ‖L u‖ = ‖u‖ * a := by
    change ‖u.smulRight v‖ = _
    rw [ContinuousLinearMap.norm_smulRight_apply, hv]
  have df : fderiv ℝ (term y R a i) = L ∘ fderiv ℝ φ := by
    funext z
    exact (((hs.differentiable (by norm_num) z).hasFDerivAt).smul_const v).fderiv
  rw [df]
  constructor
  · rw [Function.comp_apply, hL]
    exact (mul_le_mul_of_nonneg_right (Bump.deriv_bound (code R i) hr x) ha).trans_eq
      (by change 6 / r * a = 6 * a / r; ring)
  · have hd : ContDiff ℝ 1 (fderiv ℝ φ) := hs.fderiv_right (by norm_num)
    rw [(L.hasFDerivAt.comp x ((hd.differentiable (by norm_num) x).hasFDerivAt)).fderiv]
    apply ContinuousLinearMap.opNorm_le_bound _ (by positivity)
    intro k
    rw [ContinuousLinearMap.comp_apply, hL]
    have b : ‖fderiv ℝ (fderiv ℝ φ) x‖ ≤ 30 / r^2 := Bump.second_bound _ hr _
    exact (mul_le_mul_of_nonneg_right
      (ContinuousLinearMap.le_of_opNorm_le _ b k) ha).trans_eq
        (by change 30 / r^2 * ‖k‖ * a = 30 * a / r^2 * ‖k‖; ring)

theorem interpolate_bounds (ht : 0 < scale n R) (hu : scale n R ≤ 1)
    (ha : 0 ≤ a) (x : State n) :
    ‖fderiv ℝ (interpolate y R a) x‖ ≤ 6 * a / (scale n R / 2) ∧
    ‖fderiv ℝ (fderiv ℝ (interpolate y R a)) x‖ ≤ 30 * a / (scale n R / 2)^2 := by
  by_cases hx : ∃ i, x ∈ codeBall R i
  · obtain ⟨i, hi⟩ := hx
    have h := local_term y ht hu a hi
    rw [h.fderiv_eq, (h.fderiv (𝕜 := ℝ)).fderiv_eq]
    exact term_bounds y ht ha i x
  · have h := local_zero y ht a (not_exists.mp hx)
    rw [h.fderiv_eq, (h.fderiv (𝕜 := ℝ)).fderiv_eq, fderiv_zero, fderiv_zero]
    simp only [Pi.zero_apply, norm_zero]
    constructor <;> positivity

/-- Amplitude giving the two prescribed budgets in Appendix F. -/
def amplitude (t M M' : ℝ) : ℝ := min (M * t / 12) (M' * t^2 / 120)

theorem amplitude_bounds {t M M' : ℝ} (ht : 0 < t) (hm : 0 ≤ M) (hc : 0 ≤ M') :
    0 ≤ amplitude t M M' ∧ 6 * amplitude t M M' / (t / 2) ≤ M ∧
      30 * amplitude t M M' / (t / 2)^2 ≤ M' := by
  unfold amplitude
  refine ⟨by positivity, (div_le_iff₀ (by positivity)).mpr ?_,
    (div_le_iff₀ (by positivity)).mpr ?_⟩
  · linarith [min_le_left (M * t / 12) (M' * t^2 / 120)]
  · linarith [min_le_right (M * t / 12) (M' * t^2 / 120)]

theorem interpolate_budgets {M M' : ℝ} (ht : 0 < scale n R) (hu : scale n R ≤ 1)
    (hm : 0 ≤ M) (hc : 0 ≤ M') (x : State n) :
    let F := interpolate y R (amplitude (scale n R) M M')
    ‖fderiv ℝ F x‖ ≤ M ∧ ‖fderiv ℝ (fderiv ℝ F) x‖ ≤ M' := by
  obtain ⟨ha, h₁, h₂⟩ := amplitude_bounds ht hm hc
  obtain ⟨d₁, d₂⟩ := interpolate_bounds y ht hu ha x
  exact ⟨d₁.trans h₁, d₂.trans h₂⟩

end AttentionHead.OneHead.Labels
