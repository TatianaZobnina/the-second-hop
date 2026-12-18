module

public import Math.AttentionHead.PointerChasing

/-! Audit of the readout from the pointer and table blocks in (18).
   No assumption about signs or distinct winners in the Lipschitz bound. -/
public section
namespace PolyReadout
noncomputable section
variable {I : Type} [Fintype I] [Nonempty I] [DecidableEq I]

def peak (x : I → ℝ) : ℝ := Finset.univ.sup' Finset.univ_nonempty x

omit [DecidableEq I] in
lemma below (x : I → ℝ) (i : I) : x i ≤ peak x :=
  Finset.le_sup' x (Finset.mem_univ i)

omit [DecidableEq I] in
lemma peak_le {x : I → ℝ} {a : ℝ} (h : ∀ i, x i ≤ a) : peak x ≤ a :=
  Finset.sup'_le _ _ (fun i _ => h i)

def score (p : I → ℝ) (t : I → I → ℝ) (c : I) :=
  peak fun k => min (p k) (t k c)

def rival (z : I → ℝ) (c : I) := peak fun j => if j = c then 0 else z j

def gap (z : I → ℝ) (c : I) := max (z c - rival z c) 0

def output (M : ℝ) (p : I → ℝ) (t : I → I → ℝ) : EuclideanSpace ℝ I :=
  WithLp.toLp 2 fun c => M / 4 * gap (score p t) c

lemma rival_nonneg (z : I → ℝ) (c : I) : 0 ≤ rival z c := by
  simpa [rival] using below (fun j => if j = c then 0 else z j) c

theorem encoded (π : I → I) (s : I) (a b M : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (c : I) :
    output M (fun k => if k = π s then a else 0)
      (fun k j => if j = π k then b else 0) c =
      if c = π (π s) then M / 4 * min a b else 0 := by
  let p := fun k => if k = π s then a else 0
  let t := fun k j => if j = π k then b else 0
  have hz (j : I) : score p t j = if j = π (π s) then min a b else 0 := by
    apply le_antisymm
    · apply peak_le
      intro k
      by_cases hk : k = π s
      · subst k
        by_cases hj : j = π (π s) <;> simp [p, t, hj, ha]
      · simp only [p, ite_eq_right hk]
        exact (min_le_left _ _).trans (by split <;> simp [ha, hb])
    · refine le_trans ?_ (below (fun k => min (p k) (t k j)) (π s))
      by_cases hj : j = π (π s) <;> simp [p, t, hj, ha]
  change M / 4 * gap (score p t) c = _
  unfold gap
  rw [hz]
  by_cases hc : c = π (π s)
  · have hr : rival (score p t) c = 0 := by
      refine le_antisymm (peak_le ?_) (rival_nonneg _ _)
      intro j
      simp only [hz, hc]
      split <;> exact le_rfl
    rw [hr, ite_eq_left hc, ite_eq_left hc, sub_zero, max_eq_left (le_min ha hb)]
  · simp [hc, max_eq_right (neg_nonpos.mpr (rival_nonneg (score p t) c))]

theorem zero (M : ℝ) : output M (fun _ : I => 0) (fun _ _ => 0) = 0 := by
  ext c
  simpa using encoded (id : I → I) c 0 0 M le_rfl le_rfl c

lemma support (z : I → ℝ) : ∃ i, ∀ c, c ≠ i → gap z c = 0 := by
  obtain ⟨i, _, hi⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty z
  refine ⟨i, fun c hc => max_eq_right (sub_nonpos.mpr ?_)⟩
  have h : z c ≤ z i := (below z c).trans_eq hi
  have hu := below (fun j => if j = c then (0 : ℝ) else z j) i
  rw [ite_eq_right (Ne.symm hc)] at hu
  exact h.trans hu

lemma gap_le {z w : I → ℝ} {d : ℝ} (hd : 0 ≤ d)
    (h : ∀ j, |z j - w j| ≤ d) (c : I) : gap z c - gap w c ≤ 2 * d := by
  have hr : rival w c ≤ rival z c + d := by
    apply peak_le
    intro j
    have hj := below (fun k => if k = c then 0 else z k) j
    change (if j = c then 0 else z j) ≤ rival z c at hj
    split
    · exact add_nonneg (rival_nonneg z c) hd
    · rename_i hn
      rw [ite_eq_right hn] at hj
      linarith [(abs_le.mp (h j)).1]
  unfold gap
  rw [sub_le_iff_le_add]
  apply max_le <;> linarith [(abs_le.mp (h c)).2, le_max_left (w c - rival w c) 0,
    le_max_right (w c - rival w c) 0]

omit [DecidableEq I] in
lemma score_le {p q : I → ℝ} {t u : I → I → ℝ} {d : ℝ}
    (hp : ∀ k, p k - q k ≤ d) (ht : ∀ k j, t k j - u k j ≤ d) (c : I) :
    score p t c - score q u c ≤ d := by
  rw [sub_le_iff_le_add]
  apply peak_le
  intro k
  have hk : min (q k) (u k c) ≤ score q u c := below (fun j => min (q j) (u j c)) k
  rcases le_total (q k) (u k c) with h | h
  · rw [min_eq_left h] at hk
    exact (min_le_left _ _).trans (by linarith [hp k])
  · rw [min_eq_right h] at hk
    exact (min_le_right _ _).trans (by linarith [ht k c])

theorem lipschitz {p q : I → ℝ} {t u : I → I → ℝ} {d M : ℝ}
    (hd : 0 ≤ d) (hM : 0 ≤ M)
    (hp : ∀ k, |p k - q k| ≤ d) (ht : ∀ k j, |t k j - u k j| ≤ d) :
    ‖output M p t - output M q u‖ ≤ M * d := by
  have hs (j : I) : |score p t j - score q u j| ≤ d := by
    rw [abs_sub_le_iff]
    exact ⟨score_le (fun k => (abs_sub_le_iff.mp (hp k)).1)
      (fun k l => (abs_sub_le_iff.mp (ht k l)).1) j,
      score_le (fun k => (abs_sub_le_iff.mp (hp k)).2)
      (fun k l => (abs_sub_le_iff.mp (ht k l)).2) j⟩
  have hg (c : I) : |gap (score p t) c - gap (score q u) c| ≤ 2*d := by
    rw [abs_sub_le_iff]
    exact ⟨gap_le hd hs c, gap_le hd (fun j => (abs_sub_comm _ _).trans_le (hs j)) c⟩
  let v := output M p t - output M q u
  let B := M/2*d
  have hv (c : I) : ‖v c‖ ≤ B := by
    change ‖M/4 * gap (score p t) c - M/4 * gap (score q u) c‖ ≤ M/2*d
    rw [Real.norm_eq_abs, ← mul_sub, abs_mul, abs_of_nonneg (by positivity : 0 ≤ M/4)]
    exact (mul_le_mul_of_nonneg_left (hg c) (by positivity : 0 ≤ M/4)).trans_eq (by ring)
  obtain ⟨i, hi⟩ := support (score p t)
  obtain ⟨j, hj⟩ := support (score q u)
  change ‖v‖ ≤ _
  rw [EuclideanSpace.norm_eq, Real.sqrt_le_iff]
  refine ⟨by positivity, ?_⟩
  calc
    _ ≤ ∑ c : I, ((if c=i then B^2 else 0)+(if c=j then B^2 else 0)) := by
      apply Finset.sum_le_sum
      intro c _
      have hu : ‖v c‖ ^2 ≤ B^2 := pow_le_pow_left₀ (norm_nonneg _) (hv c) 2
      by_cases hci : c=i
      · rw [ite_eq_left hci]
        exact hu.trans (le_add_of_nonneg_right (by split <;> positivity))
      by_cases hcj : c=j
      · rw [ite_eq_left hcj]
        exact hu.trans (le_add_of_nonneg_left (by split <;> positivity))
      have hzero : v c = 0 := by
        change M/4 * gap (score p t) c - M/4 * gap (score q u) c = 0
        rw [hi c hci,hj c hcj]
        ring
      simp [hzero,hci,hcj]
    _ = M^2*d^2/2 := by rw [Finset.sum_add_distrib]; simp [B]; ring
    _ ≤ (M*d)^2 := by rw [mul_pow]; exact half_le_self (by positivity)

theorem full_state {J : Type} [Fintype J] (P : I → J) (T : I → I → J)
    (x y : EuclideanSpace ℝ J) {M : ℝ} (hM : 0 ≤ M) :
    ‖output M (fun k => x (P k)) (fun k j => x (T k j)) -
      output M (fun k => y (P k)) (fun k j => y (T k j))‖ ≤ M * ‖x-y‖ := by
  apply lipschitz (norm_nonneg _) hM
  · intro k
    simpa only [Real.norm_eq_abs, PiLp.sub_apply] using PiLp.norm_apply_le (x-y) (P k)
  · intro k j
    simpa only [Real.norm_eq_abs, PiLp.sub_apply] using PiLp.norm_apply_le (x-y) (T k j)

theorem cancel (N E : ℝ) (hn : 0 < N) (he : 2 ≤ E) (selected : Prop) [Decidable selected] :
    (if selected then E else 1) / (E + N - 1) - (N / (E + N - 1)) / N =
      if selected then (E - 1) / (E + N - 1) else 0 := by
  have hz : 0 < E + N - 1 := by linarith
  split <;> field_simp; ring

theorem margin (N E r M : ℝ) (hn : 0 < N) (he : 2 ≤ E) (hr : 0 ≤ r) (hm : 0 ≤ M) :
    M*r/(4*(N+1)) ≤ M/4 * min (r*((E-1)/(E+N-1))) (r/N) := by
  have hz : 0 < E + N - 1 := by linarith
  have hk : 1/(N+1) ≤ (E-1)/(E+N-1) := by
    rw [div_le_div_iff₀ (by positivity) hz]
    nlinarith [mul_nonneg hn.le (sub_nonneg.mpr he)]
  rw [show M*r/(4*(N+1)) = M/4 * (r*(1/(N+1))) by field_simp]
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  refine le_min (mul_le_mul_of_nonneg_left hk hr) ?_
  rw [mul_one_div]
  exact div_le_div_of_nonneg_left hr hn (by linarith)

end
end PolyReadout
