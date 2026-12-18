module

import all Math.AttentionHead.MLPResidual
import all Math.AttentionHead.SwiGLULowerBlocks
import all Math.AttentionHead.SwiGLULowerAttention
import all Math.AttentionHead.SwiGLULowerScalar
public import Math.AttentionHead.SwiGLULowerScalar
public import Math.AttentionHead.SwiGLULowerResidual

/-! # Unit readouts and the exact uniform two-hop margin (Appendix D) -/

public section
noncomputable section
namespace AttentionHead.SwiGLULower

variable {n : ℕ}

/-- Class c reads coordinate c of the answer block. -/
def readout (c : Fin n) : State n →L[ℝ] ℝ :=
  (EuclideanSpace.proj c).comp (project answer)

theorem readout_apply (c : Fin n) (x : State n) :
    readout c x = project answer x c := by rfl

theorem readout_bound (c : Fin n) : ‖readout c‖ ≤ 1 := by
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro x
  rw [readout_apply, one_mul]
  exact (PiLp.norm_apply_le (project answer x) c).trans (norm_project_le answer x)

theorem readout_norm (c : Fin n) : ‖readout c‖ = 1 := by
  apply le_antisymm (readout_bound c)
  simpa [readout_apply, project_inject, basis, EuclideanSpace.single, PiLp.single_apply]
    using (readout c).le_opNorm (inject answer (basis c))

/-- Only indices 0 and 1 are evaluated at depth two. -/
def decoder (n : ℕ) (k : ℕ) : CausalSmoothMLPLayer (State n) (n + 1) (Fin 2) :=
  if k = 0 then layer pointer (score query) (compensation n 1) (3/2) (by norm_num)
  else layer answer (score pointer) (compensation n (amplitude n 1))
    (3/2 * 1.5378) (by norm_num)

def output (π : Fin n → Fin n) (s : Fin n) : State n :=
  causalSmoothMLPNetworkState (decoder n) (pcInputState embed π s) 2 (Fin.last n)

def margin (n : ℕ) : ℝ := amplitude n (amplitude n 1)

theorem margin_pos (n : ℕ) : 0 < margin n :=
  amplitude_pos n (amplitude_pos n zero_lt_one)

theorem output_eq (π : Fin n → Fin n) (s : Fin n) :
    output π s = run (compensation n 1) (compensation n (amplitude n 1))
      (pcInputState embed π s) (Fin.last n) := by
  simp [output, causalSmoothMLPNetworkState, decoder, run]

theorem class_score (π : Fin n → Fin n) (s c : Fin n) :
    readout c (output π s) = if c = π (π s) then margin n else 0 := by
  rw [readout_apply, output_eq, run_answer]
  by_cases h : c = π (π s) <;>
    simp [basis, EuclideanSpace.single, h, margin]

theorem gap_eq (π : Fin n → Fin n) (s c : Fin n) (hc : c ≠ π (π s)) :
    readout (π (π s)) (output π s) - readout c (output π s) = margin n := by
  simp [class_score, hc]

theorem solves (n : ℕ) :
    SmoothMLPPCMarginCorrect (decoder n) embed readout 2 (margin n) := by
  refine ⟨margin_pos n, ?_⟩
  intro π s c hc
  exact (gap_eq π s c hc).ge

/-- Two classes suffice to witness maximality via the identity table. -/
theorem greatest_margin (hn : 2 ≤ n) :
    IsGreatest {γ : ℝ | SmoothMLPPCMarginCorrect (decoder n) embed readout 2 γ}
      (margin n) := by
  refine ⟨solves n, ?_⟩
  intro γ hγ
  change SmoothMLPPCMarginCorrect (decoder n) embed readout 2 γ at hγ
  let s : Fin n := ⟨0, by omega⟩
  let c : Fin n := ⟨1, by omega⟩
  have hc : c ≠ id (id s) := by simp [c, s]
  exact (hγ.2 id s c hc).trans (gap_eq id s c hc).le

theorem amplitude_eq_step (n : ℕ) (a : ℝ) :
    amplitude n a = SwiGLUScalarCheck.step (n + 1 : ℝ) a := by
  unfold amplitude signal denom SwiGLUScalarCheck.step
  rfl

/-- Both finite lower bounds, with N including the query. -/
theorem margin_lower (n : ℕ) :
    let N := ((n + 1 : ℕ) : ℝ)
    1 / (104968 * N^2) ≤ 1 / (102400 * N^2 + 2560 * N + 8) ∧
    1 / (102400 * N^2 + 2560 * N + 8) ≤ margin n := by
  dsimp only [margin]
  rw [Nat.cast_add, Nat.cast_one, amplitude_eq_step, amplitude_eq_step]
  exact SwiGLUScalarCheck.finite_lower (by simp)

/-- Uniform guarantee in the same correctness predicate as the upper bound. -/
theorem solves_lower (n : ℕ) :
    let N := ((n + 1 : ℕ) : ℝ)
    SmoothMLPPCMarginCorrect (decoder n) embed readout 2
      (1 / (102400 * N^2 + 2560 * N + 8)) ∧
    SmoothMLPPCMarginCorrect (decoder n) embed readout 2 (1 / (104968 * N^2)) := by
  have weaken (γ : ℝ) (hp : 0 < γ) (hle : γ ≤ margin n) :
      SmoothMLPPCMarginCorrect (decoder n) embed readout 2 γ := by
    refine ⟨hp, ?_⟩
    intro π s c hc
    exact hle.trans (gap_eq π s c hc).ge
  obtain ⟨h₁, h₂⟩ := margin_lower n
  exact ⟨weaken _ (by positivity) h₂, weaken _ (by positivity) (h₁.trans h₂)⟩

end AttentionHead.SwiGLULower
