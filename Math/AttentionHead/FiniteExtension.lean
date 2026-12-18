module
public import Mathlib.Analysis.Convex.Topology
public import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.InnerProductSpace.Continuous

/-! Exact Lipschitz extension of finite Hilbert-space data.
A quadratic minimization on a compact convex hull gives all new values at once. -/
public section
noncomputable section
namespace AttentionHead.FiniteExtension

variable {E F : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F]

private abbrev Lift (E F : Type) := E × F × ℝ

private def energy (x : E) (p : Lift E F) :=
  ‖p.1‖^2 + ‖p.2.1‖^2 + p.2.2 - 4 * inner ℝ x p.1

private def slope (x : E) (p q : Lift E F) :=
  2 * inner ℝ p.1 q.1 + 2 * inner ℝ p.2.1 q.2.1 + q.2.2 - 4 * inner ℝ x q.1

private theorem quadratic (a b : ℝ) (hb : 0 ≤ b)
    (h : ∀ t : ℝ, 0 < t → t ≤ 1 → 0 ≤ t * a + t^2 * b) : 0 ≤ a := by
  by_contra! ha
  have hp : 0 < b - a := by linarith
  let t := -a / (b - a)
  have ht : 0 < t := div_pos (by linarith) hp
  have he : t * (b - a) = -a := div_mul_cancel₀ _ hp.ne'
  have hg := h t ht ((div_le_iff₀ hp).mpr (by linarith))
  have hz : a + t*b < 0 := by nlinarith [mul_neg_of_pos_of_neg ht ha]
  nlinarith [mul_neg_of_pos_of_neg ht hz]

private theorem segment_sq (p q : E) (t : ℝ) :
    ‖(1 - t) • p + t • q‖^2 =
      ‖p‖^2 + t * (2 * inner ℝ p q - 2 * ‖p‖^2) + t^2 * ‖q - p‖^2 := by
  rw [norm_add_sq_real, norm_sub_sq_real, real_inner_smul_left, real_inner_smul_right,
    real_inner_comm p q, norm_smul, norm_smul, mul_pow, mul_pow,
    Real.norm_eq_abs, Real.norm_eq_abs, sq_abs, sq_abs]
  ring

private theorem optimal {K : Set (Lift E F)} (hK : Convex ℝ K)
    (x : E) {p : Lift E F} (hp : p ∈ K) (hm : ∀ q ∈ K, energy x p ≤ energy x q)
    (q : Lift E F) (hq : q ∈ K) : slope x p p ≤ slope x p q := by
  apply sub_nonneg.mp
  apply quadratic _ (‖q.1 - p.1‖^2 + ‖q.2.1 - p.2.1‖^2) (by positivity)
  intro t ht ht'
  have h := sub_nonneg.mpr (hm _ (hK hp hq (sub_nonneg.mpr ht') ht.le (sub_add_cancel _ _)))
  refine h.trans_eq ?_
  simp only [energy, slope, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd,
    segment_sq, inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq, smul_eq_mul]
  ring

private theorem contraction {p q : Lift E F} {x y : E}
    (hp : slope x p p ≤ slope x p q) (hq : slope y q q ≤ slope y q p) :
    ‖p.2.1 - q.2.1‖ ≤ ‖x - y‖ := by
  have h : ‖p.1 - q.1‖^2 + ‖p.2.1 - q.2.1‖^2 ≤
      2 * inner ℝ (x - y) (p.1 - q.1) := by
    simp only [slope, real_inner_self_eq_norm_sq] at hp hq
    rw [real_inner_comm p.1 q.1, real_inner_comm p.2.1 q.2.1] at hq
    rw [norm_sub_sq_real, norm_sub_sq_real, inner_sub_left, inner_sub_right, inner_sub_right]
    linarith
  nlinarith [norm_nonneg (x - y), real_inner_le_norm (x - y) (p.1 - q.1),
    sq_nonneg (‖x - y‖ - ‖p.1 - q.1‖)]

private def point (x : E) (y : F) : Lift E F := (x, y, ‖x‖^2 - ‖y‖^2)

private theorem data_slope {x y : E} {u v : F} (h : ‖u - v‖ ≤ ‖x - y‖) :
    slope x (point x u) (point x u) ≤ slope x (point x u) (point y v) := by
  have hs := pow_le_pow_left₀ (norm_nonneg _) h 2
  rw [norm_sub_sq_real, norm_sub_sq_real] at hs
  simp only [slope, point, real_inner_self_eq_norm_sq]
  linarith

private theorem slope_convex (x : E) (p : Lift E F) :
    Convex ℝ {q | slope x p p ≤ slope x p q} := by
  intro u hu v hv a b ha hb hab
  change slope x p p ≤ slope x p u at hu
  change slope x p p ≤ slope x p v at hv
  change slope x p p ≤ slope x p (a • u + b • v)
  calc
    _ = a * slope x p p + b * slope x p p := by rw [← add_mul, hab, one_mul]
    _ ≤ a * slope x p u + b * slope x p v := by gcongr
    _ = _ := by
      simp only [slope, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd,
        inner_add_right, real_inner_smul_right, smul_eq_mul]
      ring

/-- Finite data may contain duplicate inputs. Pairwise contraction forces
their prescribed values to coincide. -/
theorem nonexpansive {I : Type} [Finite I] (a : I → E) (b : I → F)
    (h : ∀ i j, ‖b i - b j‖ ≤ ‖a i - a j‖) :
    ∃ f : E → F, (∀ i, f (a i) = b i) ∧ ∀ x y, ‖f x - f y‖ ≤ ‖x - y‖ := by
  classical
  cases isEmpty_or_nonempty I with
  | inl he => exact ⟨fun _ => 0, fun i => isEmptyElim i, by simp⟩
  | inr hi =>
    let v := fun i => point (a i) (b i)
    let K := convexHull ℝ (Set.range v)
    have hK : Convex ℝ K := convex_convexHull _ _
    have mem (i : I) : v i ∈ K := subset_convexHull ℝ _ (Set.mem_range_self i)
    have exist (x : E) : ∃ p ∈ K, ∀ q ∈ K, slope x p p ≤ slope x p q := by
      have cont : Continuous (energy (F := F) x) := by unfold energy; fun_prop
      obtain ⟨p, hp, hm⟩ := ((Set.finite_range v).isCompact_convexHull ℝ).exists_isMinOn
        ⟨_, mem hi.some⟩ cont.continuousOn
      exact ⟨p, hp, optimal hK x hp (fun _ hq => hm hq)⟩
    choose p hp opt using exist
    refine ⟨fun x => (p x).2.1, ?_, fun x y =>
      contraction (opt x _ (hp y)) (opt y _ (hp x))⟩
    intro i
    have hs : K ⊆ {q | slope (a i) (v i) (v i) ≤ slope (a i) (v i) q} := by
      refine convexHull_min (s := Set.range v) ?_ (slope_convex (a i) (v i))
      rintro _ ⟨j, rfl⟩
      exact data_slope (h i j)
    have hz := contraction (opt (a i) _ (mem i)) (hs (hp (a i)))
    rw [sub_self, norm_zero, norm_le_zero_iff, sub_eq_zero] at hz
    exact hz

/-- A Lipschitz extension with the original real constant, even at M = 0. -/
theorem extend {I : Type} [Finite I] {M : ℝ} (hm : 0 ≤ M) (a : I → E) (b : I → F)
    (h : ∀ i j, ‖b i - b j‖ ≤ M * ‖a i - a j‖) :
    ∃ f : E → F, (∀ i, f (a i) = b i) ∧ ∀ x y, ‖f x - f y‖ ≤ M * ‖x - y‖ := by
  have sm (x y : E) : ‖M • x - M • y‖ = M * ‖x - y‖ := by
    rw [← smul_sub, norm_smul, Real.norm_of_nonneg hm]
  obtain ⟨f, hf, hl⟩ := nonexpansive (fun i => M • a i) b
    (fun i j => (h i j).trans_eq (sm _ _).symm)
  exact ⟨fun x => f (M • x), hf, fun x y => (hl _ _).trans_eq (sm x y)⟩

end AttentionHead.FiniteExtension
