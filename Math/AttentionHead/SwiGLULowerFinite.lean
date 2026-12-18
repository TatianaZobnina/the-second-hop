module

import Mathlib.Tactic.FinCases
import all Math.AttentionHead.MLPResidual
import all Math.AttentionHead.MLPFiniteDepth
import all Math.AttentionHead.SwiGLUFiniteDepth
import all Math.AttentionHead.SwiGLULowerBlocks
import all Math.AttentionHead.SwiGLULowerMargin
public import Math.AttentionHead.SwiGLUFiniteDepth
public import Math.AttentionHead.SwiGLULowerMargin

/-! # The two-hop construction as an admissible finite decoder (Appendix D) -/

public section
noncomputable section
namespace AttentionHead.SwiGLULower

open FiniteCausalSwiGLUData

variable {n : ℕ}

def destination (i : Fin 2) : Fin 5 := if i = 0 then pointer else answer

def sourceBlock (i : Fin 2) : Fin 5 := if i = 0 then query else pointer

def coefficient (n : ℕ) (i : Fin 2) : ℝ :=
  if i = 0 then compensation n 1 else compensation n (amplitude n 1)

theorem coefficient_bounds (n : ℕ) (i : Fin 2) :
    0 < coefficient n i ∧ coefficient n i ≤ 1 := by
  unfold coefficient
  split
  · exact (both_compensations n).1
  · exact (both_compensations n).2

/-- Pre-MLP radius, after both heads have been added to the residual. -/
def localRadius (i : Fin 2) : ℝ := if i = 0 then 3/2 else 3/2 * 1.5378

/-- State radii at depths 0, 1 and 2. All decimals are exact rationals. -/
def stateRadius (j : Fin 3) : ℝ :=
  if j = 0 then 1 else if j = 1 then 1.5378 else 2.396090530152

theorem local_exact (i : Fin 2) :
    stateRadius i.castSucc + 2 * (1/4 * stateRadius i.castSucc) = localRadius i := by
  fin_cases i <;> norm_num [localRadius, stateRadius, Fin.ext_iff]

theorem state_step (i : Fin 2) :
    stateRadius i.succ = (1 + 21/10 * (1/5)^3 * localRadius i) * localRadius i := by
  fin_cases i <;> norm_num [localRadius, stateRadius, Fin.ext_iff]

/-- The model depends only on n. Positivity is used for exact operator norms. -/
def model (hn : 0 < n) : FiniteCausalSwiGLUData (n + 1) 2 (Fin 2) (5 * n) n where
  attention i := heads (destination i) (score (sourceBlock i)) (coefficient n i)
  W₁ i := (1/5 : ℝ) • project (destination i)
  W₂ i := (1/5 : ℝ) • inject (destination i)
  W₃ i := (1/5 : ℝ) • project (destination i)
  smoothRadius := localRadius
  R _ := 1/4
  beta _ := 1/20
  rho := stateRadius
  hSmoothRadius := by intro i; unfold localRadius; split <;> norm_num
  hR := by intro i; norm_num
  hBeta := by intro i; norm_num
  hRho := by intro j; unfold stateRadius; split_ifs <;> norm_num
  hV := by
    intro i h _
    obtain ⟨hl, hu⟩ := coefficient_bounds n i
    exact value_bound _ _ hl.le hu h
  hB := by
    intro i h _
    simp only [heads]
    split
    · exact score_bound _
    · apply ContinuousLinearMap.opNorm_le_bound _ (by norm_num)
      intro x
      apply ContinuousLinearMap.opNorm_le_bound _ (by positivity)
      intro y
      simp only [zero_apply, norm_zero]
      positivity
  hLocalRadius := by
    intro i
    simpa [heads] using (local_exact i).le
  hRadiusStep := by
    intro i
    have hc : (((heads (destination i) (score (n := n) (sourceBlock i))
        (coefficient n i)).heads.card : ℝ)) = 2 := by simp [heads]
    rw [hc, local_exact, state_step]
    norm_num [norm_smul, project_norm hn, inject_norm hn]

theorem radius_cap (hn : 0 < n) (i : Fin 2) :
    (model hn).smoothRadius i ≤ 2.3067 := by
  change localRadius i ≤ _
  unfold localRadius
  split <;> norm_num

theorem delta_cap (hn : 0 < n) (i : Fin 2) :
    2 * (model hn).beta i * ((model hn).rho i.castSucc)^2 ≤ 1/4 := by
  change 2 * (1/20 : ℝ) * (stateRadius i.castSucc)^2 ≤ 1/4
  fin_cases i <;> norm_num [stateRadius, Fin.ext_iff]

theorem length_cap (hn : 5 ≤ n) : 4 * Real.exp (1/4) ≤ ((n + 1 : ℕ) : ℝ) := by
  apply SwiGLUScalarCheck.length_ok
  exact_mod_cast (show 6 ≤ n + 1 by omega)

theorem head_count (hn : 0 < n) (i : Fin 2) :
    ((model hn).attention i).heads.card = 2 := by simp [model, heads]

theorem weight_norms (hn : 0 < n) (i : Fin 2) :
    ‖(model hn).W₁ i‖ = 1/5 ∧ ‖(model hn).W₂ i‖ = 1/5 ∧
    ‖(model hn).W₃ i‖ = 1/5 := by
  norm_num [model, norm_smul, project_norm hn, inject_norm hn]

/-- Equality only at the two indices used by the forward pass. -/
theorem active_layers (hn : 0 < n) (i : Fin 2) :
    (model hn).smoothMLPData.layersNat i.val = decoder n i.val := by
  fin_cases i <;> rfl

theorem finite_output (hn : 0 < n) (x : Fin (n + 1) → State n) :
    causalSmoothMLPNetworkState (model hn).smoothMLPData.layersNat x 2 =
      causalSmoothMLPNetworkState (decoder n) x 2 := by
  have h₀ : (model hn).smoothMLPData.layersNat 0 = decoder n 0 := active_layers hn 0
  have h₁ : (model hn).smoothMLPData.layersNat 1 = decoder n 1 := active_layers hn 1
  simp only [causalSmoothMLPNetworkState, h₀, h₁]

theorem finite_correct_iff (hn : 0 < n) (γ : ℝ) :
    (model hn).smoothMLPData.SmoothMLPPCFiniteMarginCorrect embed readout γ ↔
      SmoothMLPPCMarginCorrect (decoder n) embed readout 2 γ := by
  simp only [FiniteCausalSmoothMLPData.SmoothMLPPCFiniteMarginCorrect,
    SmoothMLPPCMarginCorrect, finite_output hn]

theorem finite_solves (hn : 0 < n) :
    (model hn).smoothMLPData.SmoothMLPPCFiniteMarginCorrect embed readout (margin n) :=
  (finite_correct_iff hn _).2 (solves n)

/-- The constant from the general finite-depth theorem, independent of the length. -/
def upperConstant : ℝ :=
  let S := swigluFiniteDepthRadiusCap 2 1 2 (1/4) (1/5) 2.3067
  let M := swigluFiniteDepthCoefficientCap S 2 (1/4) (1/20) (1/5) 2.3067
  8 * ((168 * M ^ 5) ^ (2 ^ (2 : ℕ) - 1) * (2 * S) ^ (2 ^ (2 : ℕ))) *
    Real.exp (2 * (1/4))

/-- Apply the project's general theorem to this very decoder and its exact margin. -/
theorem upper (hn : 5 ≤ n) : margin n ≤ upperConstant / (((n + 1 : ℕ) : ℝ)^2) := by
  have hp : 0 < n := by omega
  exact pcSwiGLUDecoder_margin_from_basic_layer_caps hn (by decide : 0 < 2)
    (model hp) embed readout (margin n) (1/4) 1 2 (1/4) (1/20) (1/5) 2.3067
    (length_cap hn) (delta_cap hp) embed_bound le_rfl le_rfl le_rfl
    readout_bound (finite_solves hp) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (fun i => by rw [head_count]; norm_num)
    (fun _ => le_rfl) (fun _ => le_rfl)
    (fun i => (weight_norms hp i).1.le) (fun i => (weight_norms hp i).2.1.le)
    (fun i => (weight_norms hp i).2.2.le) (radius_cap hp)

theorem finite_greatest (hn : 2 ≤ n) :
    IsGreatest {γ : ℝ | (model (n := n) (by omega)).smoothMLPData.SmoothMLPPCFiniteMarginCorrect
      embed readout γ} (margin n) := by
  simp only [finite_correct_iff]
  exact greatest_margin hn

/-- One admissible model per length, with fixed budgets and a sharp uniform
margin over all tables and starts. All parameters are chosen before the input. -/
theorem exists_admissible (hn : 5 ≤ n) :
    ∃ D : FiniteCausalSwiGLUData (n + 1) 2 (Fin 2) (5 * n) n,
      (∀ t : PCToken n, ‖embed t‖ ≤ 1) ∧ (∀ c : Fin n, ‖readout c‖ ≤ 1) ∧
      D.rho 0 = 1 ∧ 4 * Real.exp (1/4) ≤ ((n + 1 : ℕ) : ℝ) ∧
      (∀ i, (D.attention i).heads.card = 2 ∧ D.R i = 1/4 ∧ D.beta i = 1/20 ∧
        ‖D.W₁ i‖ = 1/5 ∧ ‖D.W₂ i‖ = 1/5 ∧ ‖D.W₃ i‖ = 1/5 ∧
        D.smoothRadius i ≤ 2.3067 ∧ 2 * D.beta i * (D.rho i.castSucc)^2 ≤ 1/4) ∧
      IsGreatest {γ : ℝ | D.smoothMLPData.SmoothMLPPCFiniteMarginCorrect embed readout γ}
        (margin n) ∧
      D.smoothMLPData.SmoothMLPPCFiniteMarginCorrect embed readout
        (1 / (104968 * ((n + 1 : ℕ) : ℝ)^2)) := by
  have hp : 0 < n := by omega
  refine ⟨model hp, embed_bound, readout_bound, rfl, length_cap hn, ?_,
    finite_greatest (by omega), (finite_correct_iff hp _).2 (solves_lower n).2⟩
  intro i
  obtain ⟨h₁, h₂, h₃⟩ := weight_norms hp i
  exact ⟨head_count hp i, rfl, rfl, h₁, h₂, h₃, radius_cap hp i, delta_cap hp i⟩

/-- Both sides concern the same exact margin. Only N varies with the length. -/
theorem two_sided (hn : 5 ≤ n) :
    let N := ((n + 1 : ℕ) : ℝ)
    1 / (104968 * N^2) ≤ 1 / (102400 * N^2 + 2560 * N + 8) ∧
    1 / (102400 * N^2 + 2560 * N + 8) ≤ margin n ∧
    margin n ≤ upperConstant / N^2 :=
  ⟨(margin_lower n).1, (margin_lower n).2, upper hn⟩

end AttentionHead.SwiGLULower
