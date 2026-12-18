module
import all Math.AttentionHead.OneHead
import all Math.AttentionHead.ReLUReadout
public import Math.AttentionHead.OneHead
public import Math.AttentionHead.ReLUReadout

/-! Two lookups in the same table, followed by the positive winner gap. -/
public section
noncomputable section
namespace AttentionHead.OneHead
open PolyReadout
section
variable {I : Type} [Fintype I] [Nonempty I] [DecidableEq I]

@[expose] def tab (π : I → I) (t : ℝ) (i j : I) := if j = π i then t else 0
@[expose] def vec (i : I) (b : ℝ) (j : I) := if j = i then b else 0

theorem relu_code (π : I → I) (s c : I) (M t : ℝ) (ht : 0 ≤ t) :
    PolyReadout.output M (score (vec s 1) (tab π t)) (tab π t) c =
      if c = π (π s) then M / 4 * min 1 t else 0 := by
  have h : score (vec s 1) (tab π t) = vec (π s) (min 1 t) := by
    funext j
    apply le_antisymm
    · apply peak_le
      intro k
      by_cases hk : k = s
      · subst k
        by_cases hj : j = π s <;> simp [vec, tab, hj]
      · exact (min_le_left _ _).trans (by simp [vec, hk]; split <;> simp [ht])
    · refine le_trans ?_ (below (fun k => min (vec s 1 k) (tab π t k j)) s)
      by_cases hj : j = π s <;> simp [vec, tab, hj]
  rw [h]
  unfold vec tab
  simpa [min_assoc] using
    encoded π s (min 1 t) t M (le_min zero_le_one ht) ht c

theorem relu_bound {p q : I → ℝ} {a b : I → I → ℝ} {d M : ℝ}
    (hd : 0 ≤ d) (hM : 0 ≤ M)
    (hp : ∀ i, |p i - q i| ≤ d) (ha : ∀ i j, |a i j - b i j| ≤ d) :
    ‖PolyReadout.output M (score p a) a - PolyReadout.output M (score q b) b‖ ≤ M * d := by
  apply lipschitz hd hM _ ha
  intro j
  exact abs_sub_le_iff.mpr ⟨score_le (fun i => (abs_sub_le_iff.mp (hp i)).1)
    (fun i k => (abs_sub_le_iff.mp (ha i k)).1) j,
    score_le (fun i => (abs_sub_le_iff.mp (hp i)).2)
    (fun i k => (abs_sub_le_iff.mp (ha i k)).2) j⟩

end

variable {n : ℕ} {R M : ℝ}

def writeAnswer : EuclideanSpace ℝ (Fin n) →L[ℝ] State n :=
  LinearMap.toContinuousLinearMap (𝕜 := ℝ) (E := EuclideanSpace ℝ (Fin n)) (F' := State n)
    { toFun := fun x => WithLp.toLp 2 (Sum.elim (Sum.elim (fun _ => 0) (fun i => x i))
        (fun _ => 0))
      map_add' := by
        intro x y
        ext i
        rcases i with ((i | i) | i) <;> simp
      map_smul' := by
        intro a x
        ext i
        rcases i with ((i | i) | i) <;> simp }

@[simp] theorem read_write (c : Fin n) (x : EuclideanSpace ℝ (Fin n)) :
    read c (writeAnswer x) = x c := by simp [read, ans, writeAnswer]

@[simp] theorem write_norm (x : EuclideanSpace ℝ (Fin n)) : ‖writeAnswer x‖ = ‖x‖ := by
  rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq, Fintype.sum_sum_type,
    Fintype.sum_sum_type]
  change Real.sqrt ((∑ _ : Fin n, ‖(0 : ℝ)‖^2) + (∑ i, ‖x i‖^2) +
    ∑ _ : Fin n × Fin n, ‖(0 : ℝ)‖^2) = _
  simp

def qBlock (x : State n) (i : Fin n) := x (.inl (.inl i))
def tBlock (x : State n) (i j : Fin n) := x (.inr (i,j))

variable [NeZero n]

def reluMLP (M : ℝ) (x : State n) : State n :=
  writeAnswer (PolyReadout.output M (score (qBlock x) (tBlock x)) (tBlock x))

theorem relu_zero (M : ℝ) : reluMLP (n := n) M 0 = 0 := by
  have hs : score (qBlock (0 : State n)) (tBlock 0) = fun _ => 0 := by
    funext j
    apply le_antisymm
    · exact peak_le fun _ => min_le_left _ _
    · exact le_trans (le_min le_rfl le_rfl) (PolyReadout.below
        (fun k => min (qBlock (0 : State n) k) (tBlock 0 k j)) j)
  rw [reluMLP, hs]
  change writeAnswer (PolyReadout.output M (fun _ : Fin n => 0) (fun _ _ => 0)) = 0
  rw [PolyReadout.zero, map_zero]

theorem relu_lipschitz (hm : 0 ≤ M) (x y : State n) :
    ‖reluMLP M x - reluMLP M y‖ ≤ M * ‖x - y‖ := by
  unfold reluMLP
  rw [← map_sub, write_norm]
  apply relu_bound (norm_nonneg _) hm
  · intro i
    simpa only [Real.norm_eq_abs, PiLp.sub_apply, qBlock] using
      PiLp.norm_apply_le (x - y) (.inl (.inl i))
  · intro i j
    simpa only [Real.norm_eq_abs, PiLp.sub_apply, tBlock] using
      PiLp.norm_apply_le (x - y) (.inr (i,j))

theorem relu_class_score (hr : 0 ≤ R) (M : ℝ) (π : Fin n → Fin n) (s c : Fin n) :
    read c (OneLayer.finalState (layer n R) (reluMLP M) embed π s) =
      if c = π (π s) then M / 4 * min 1 (R / (n + 1 : ℝ)) else 0 := by
  have hq : qBlock (X R π s) = vec s 1 := funext (X_query R π s)
  have ht : tBlock (X R π s) = tab π (scale n R) :=
    funext fun i => funext (X_table R π s i)
  change read c (X R π s + reluMLP M (X R π s)) = _
  rw [map_add, read_X, zero_add, reluMLP, read_write, hq, ht]
  exact relu_code π s c M _ (scale_nonneg n hr)

theorem relu_gap (hr : 0 ≤ R) (M : ℝ) (π : Fin n → Fin n) (s c : Fin n)
    (hc : c ≠ π (π s)) :
    let y := OneLayer.finalState (layer n R) (reluMLP M) embed π s
    read (π (π s)) y - read c y = M / 4 * min 1 (R / (n + 1 : ℝ)) := by
  dsimp only
  rw [relu_class_score hr, relu_class_score hr, ite_eq_left rfl, ite_eq_right hc, sub_zero]

theorem relu_solves (hr : 0 ≤ R) (M : ℝ) :
    Solves R (reluMLP (n := n) M) (M / 4 * min 1 (R / (n + 1 : ℝ))) :=
  fun π s c hc => (relu_gap hr M π s c hc).ge

end AttentionHead.OneHead
