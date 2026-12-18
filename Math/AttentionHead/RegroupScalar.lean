module

public import Math.AttentionHead.HessianBounds

/-! # Scaling the full-row Hessian estimate on and off the edited groups -/

public section
noncomputable section
namespace AttentionHead.Regroup

def outside (j₃ j₄ j₅ j₆ P E D : ℝ) : ℝ :=
  j₃ * P ^ 2 + 2 * j₄ * P * E + j₅ * D + j₆ * E ^ 2

def inside (j₃ j₄ j₅ j₆ P E D O : ℝ) : ℝ :=
  j₃ * O * P + 2 * j₄ * O * E + j₅ * D + j₆ * E ^ 2

variable {a P p O E D j₃ j₄ j₅ j₆ : ℝ}

theorem scale (ha : 0 ≤ a) (ha1 : a ≤ 1) (hP : 0 ≤ P) (hp : 0 ≤ p) (hO : 0 ≤ O)
    (hPO : P ≤ O) (hPp : P ≤ a * p) (hE : 0 ≤ E) (he : E ≤ P + a * O)
    (hd : D ≤ P ^ 2 + 2 * a * O * P) (h₃ : 0 ≤ j₃) (h₄ : 0 ≤ j₄)
    (h₅ : 0 ≤ j₅) (h₆ : 0 ≤ j₆) :
    outside j₃ j₄ j₅ j₆ P E D ≤
      a ^ 2 * outside j₃ j₄ j₅ j₆ p (p + O) (p ^ 2 + 2 * O * p) ∧
    inside j₃ j₄ j₅ j₆ P E D O ≤
      a * (j₃ * O * p + 2 * j₄ * O * (p + O) + j₅ * O * (p + 2 * O) + 2 * j₆ * O * (p + O)) := by
  have he' : E ≤ a * (p + O) := by rw [mul_add]; linarith
  have heO : E ≤ 2 * O := by nlinarith
  have hdi : D ≤ a * O * p + 2 * a * O * O := by
    refine hd.trans (add_le_add ?_ (mul_le_mul_of_nonneg_left hPO (by positivity)))
    rw [sq, mul_right_comm a O p]
    gcongr
  constructor
  · calc
      _ ≤ outside j₃ j₄ j₅ j₆ (a * p) (a * (p + O)) ((a * p) ^ 2 + 2 * a * O * (a * p)) := by
        have hdo : D ≤ (a * p) ^ 2 + 2 * a * O * (a * p) := hd.trans (by gcongr)
        unfold outside
        gcongr
      _ = _ := by unfold outside; ring
  · have hsq : E ^ 2 ≤ 2 * O * (a * (p + O)) := by rw [sq]; gcongr
    calc
      _ ≤ j₃ * O * (a * p) + 2 * j₄ * O * (a * (p + O)) + j₅ * (a * O * p + 2 * a * O * O) +
          j₆ * (2 * O * (a * (p + O))) := by
        unfold inside
        gcongr
      _ = _ := by ring

theorem compare {K : ℝ} (hK : 0 ≤ K) (hp : 0 ≤ p) (hO : 0 ≤ O) :
    outside K K (K / 2) (K / 2) p (p + O) (p ^ 2 + 2 * O * p) ≤ 10 * K * (p + O) ^ 2 ∧
    K * O * p + 2 * K * O * (p + O) + (K / 2) * O * (p + 2 * O) + 2 * (K / 2) * O * (p + O) ≤
      13 * K * O * (p + O) := by
  unfold outside
  constructor <;> apply sub_nonneg.mp <;> ring_nf <;> positivity

end AttentionHead.Regroup
