module

public import Math.AttentionHead.SwiGLUFiniteDepth

/-! Coordinate bounds for a finite decoder. Only the first L entries are compared. -/
public section
namespace AttentionHead

/-- Coefficients in the order used by the paper recurrence. -/
structure PaperCoefficients where
  H : ℕ → ℝ
  K : ℕ → ℝ
  Kpaper : ℕ → ℝ
  O : ℕ → ℝ
  lip : ℕ → ℝ
  curv : ℕ → ℝ
  radius : ℕ → ℝ

namespace PaperCoefficients

def Nonneg (a : PaperCoefficients) : Prop :=
  ∀ i, 0 ≤ a.H i ∧
    0 ≤ a.K i ∧
    0 ≤ a.Kpaper i ∧
    0 ≤ a.O i ∧
    0 ≤ a.lip i ∧
    0 ≤ a.curv i ∧
    0 ≤ a.radius i

def Below (a b : PaperCoefficients) (L : ℕ) : Prop :=
  ∀ i < L, a.H i ≤ b.H i ∧
    a.K i ≤ b.K i ∧
    a.Kpaper i ≤ b.Kpaper i ∧
    a.O i ≤ b.O i ∧
    a.lip i ≤ b.lip i ∧
    a.curv i ≤ b.curv i ∧
    a.radius i ≤ b.radius i

noncomputable def state (a : PaperCoefficients) :=
  smoothMLPPaperRecurrence a.H a.K a.Kpaper a.O a.lip a.curv a.radius

theorem state_mono {a b : PaperCoefficients} {L : ℕ}
    (ha : a.Nonneg) (hab : a.Below b L) : a.state L ≤ b.state L := by
  have hn := smoothMLPPaperRecurrence_nonneg a.H a.K a.Kpaper a.O a.lip a.curv a.radius
    (fun j => (ha j).1)
    (fun j => (ha j).2.1)
    (fun j => (ha j).2.2.1)
    (fun j => (ha j).2.2.2.1)
    (fun j => (ha j).2.2.2.2.1)
    (fun j => (ha j).2.2.2.2.2.1)
    (fun j => (ha j).2.2.2.2.2.2)
  unfold state
  induction L with
  | zero => exact le_rfl
  | succ i ih =>
    obtain ⟨hp, hpp, ht⟩ := hn i
    obtain ⟨hpLe, hppLe, htLe⟩ := ih (fun j hj => hab j (Nat.lt_succ_of_lt hj))
    obtain ⟨hH, hK, hKpaper, hO, hlip, hcurv, hradius⟩ := ha i
    obtain ⟨uH, uK, uKpaper, uO, ulip, ucurv, uradius⟩ := hab i (Nat.lt_succ_self i)
    have bH := hH.trans uH
    have bK := hK.trans uK
    have bKpaper := hKpaper.trans uKpaper
    have bO := hO.trans uO
    have blip := hlip.trans ulip
    have bcurv := hcurv.trans ucurv
    have bradius := hradius.trans uradius
    have bp := hp.trans hpLe
    have bpp := hpp.trans hppLe
    have bt := ht.trans htLe
    rw [smoothMLPPaperRecurrence_succ, smoothMLPPaperRecurrence_succ]
    refine ⟨?_, ?_, ?_⟩ <;> simp only [smoothMLPPaperStep] <;> gcongr

/-- For identical coefficients the coordinate estimate costs at most the scalar one. -/
theorem theta_le_scalar {a : PaperCoefficients} {L : ℕ} {B : ℝ}
    (ha : a.Nonneg) (hB : 1 ≤ B) (hO : ∀ i < L, a.O i ≤ B) :
    (a.state L).2.2 ≤ smoothMLPQuadraticEnvelopeLayerwise
      (smoothMLPPaperStepQuadraticFactor a.H a.K a.Kpaper a.O a.lip a.curv a.radius) B L := by
  apply smoothMLPPaperRecurrence_theta_finite_layerwise_bound
    a.H a.K a.Kpaper a.O a.lip a.curv a.radius
    (smoothMLPPaperStepQuadraticFactor a.H a.K a.Kpaper a.O a.lip a.curv a.radius) B L hB
    (fun j => (ha j).1)
    (fun j => (ha j).2.1)
    (fun j => (ha j).2.2.1)
    (fun j => (ha j).2.2.2.1)
    (fun j => (ha j).2.2.2.2.1)
    (fun j => (ha j).2.2.2.2.2.1)
    (fun j => (ha j).2.2.2.2.2.2)
    hO
  · intro j _
    obtain ⟨hH, hK, hKpaper, hO, hlip, hcurv, hradius⟩ := ha j
    exact smoothMLPPaperStepQuadraticFactor_ge_one
      a.H a.K a.Kpaper a.O a.lip a.curv a.radius j
      hH hK hKpaper hO hlip hcurv hradius
  · exact fun _ _ => le_rfl

end PaperCoefficients

namespace FiniteCausalSwiGLUData

/-- The seven sequences read from the finite network with its existing padding. -/
noncomputable def coefficients
    {N L : ℕ} {κ : Type*} [DecidableEq κ] {d m : ℕ}
    (D : FiniteCausalSwiGLUData N L κ d m) : PaperCoefficients := by
  let E := D.smoothMLPData
  exact PaperCoefficients.mk
    (fun j => ((E.layersNat j).attention.heads.card : ℝ))
    (fun j => 4 * E.RNat j * E.betaNat j * E.rhoNat j *
      (1 + 2 * E.betaNat j * E.rhoNat j ^ 2))
    (fun j => 2 * E.RNat j * (1 + 2 * E.betaNat j * E.rhoNat j ^ 2))
    (fun j => 2 * E.rhoNat j)
    (fun j => (E.layersNat j).mlp.lipschitz)
    (fun j => (E.layersNat j).mlp.curvature)
    (fun j => E.rhoNat j +
      ((E.layersNat j).attention.heads.card : ℝ) *
        (E.RNat j * E.rhoNat j))

theorem coefficients_nonneg {N L : ℕ} {κ : Type*} [DecidableEq κ] {d m : ℕ}
    (D : FiniteCausalSwiGLUData N L κ d m) : D.coefficients.Nonneg := by
  let E := D.smoothMLPData
  intro i
  refine ⟨?_, ?_, ?_, ?_, (E.layersNat i).mlp.lipschitz_nonneg,
    (E.layersNat i).mlp.curvature_nonneg, ?_⟩ <;>
    dsimp [coefficients] <;> positivity [D.smoothMLPData.RNat_nonneg i,
      D.smoothMLPData.betaNat_nonneg i, D.smoothMLPData.rhoNat_nonneg i]

/-- A cap need only dominate coefficients before L. No scalar initial radius is needed. -/
theorem pcSwiGLUDecoder_margin_coordinate_caps
    {n L : ℕ} (hn : 5 ≤ n) (hL : 0 < L) {κ : Type*}
    [Finite κ] [DecidableEq κ] {d m : ℕ}
    (D : FiniteCausalSwiGLUData (n + 1) L κ d m)
    (embed : PCToken n → EuclideanSpace ℝ (Fin d))
    (readout : Fin n → EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ)
    (gamma Delta : ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ i : Fin L,
      2 * D.beta i * (D.rho i.castSucc) ^ 2 ≤ Delta)
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1)
    (hρ₀ : 1 ≤ D.rho ⟨0, by omega⟩)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : D.smoothMLPData.SmoothMLPPCFiniteMarginCorrect
      embed readout gamma)
    (cap : PaperCoefficients) (hcap : D.coefficients.Below cap L) :
    gamma ≤ 8 * (cap.state L).2.2 * Real.exp (2 * Delta) /
      (((n + 1 : ℕ) : ℝ) ^ 2) := by
  have ht := (PaperCoefficients.state_mono D.coefficients_nonneg hcap).2.2
  have hm : gamma ≤ 8 * (D.coefficients.state L).2.2 * Real.exp (2 * Delta) /
      (((n + 1 : ℕ) : ℝ) ^ 2) :=
    FiniteCausalSmoothMLPData.pcSmoothMLPDecoder_margin_bound_finite
      hn hL D.smoothMLPData embed readout gamma Delta hLength
      (by rw [D.smoothMLPData_beta, D.smoothMLPData_rho]; exact hDelta)
      hEmbed (by rw [D.smoothMLPData_rho]; exact hρ₀) hReadout hSolve
  exact hm.trans (by gcongr)

/-- Taking the actual coefficients discharges the comparison by reflexivity. -/
theorem pcSwiGLUDecoder_margin_finite_coordinate
    {n L : ℕ} (hn : 5 ≤ n) (hL : 0 < L) {κ : Type*}
    [Finite κ] [DecidableEq κ] {d m : ℕ}
    (D : FiniteCausalSwiGLUData (n + 1) L κ d m)
    (embed : PCToken n → EuclideanSpace ℝ (Fin d))
    (readout : Fin n → EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ)
    (gamma Delta : ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ i : Fin L,
      2 * D.beta i * (D.rho i.castSucc) ^ 2 ≤ Delta)
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1)
    (hρ₀ : 1 ≤ D.rho ⟨0, by omega⟩)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : D.smoothMLPData.SmoothMLPPCFiniteMarginCorrect
      embed readout gamma) :
    gamma ≤ 8 * (D.coefficients.state L).2.2 * Real.exp (2 * Delta) /
      (((n + 1 : ℕ) : ℝ) ^ 2) :=
  pcSwiGLUDecoder_margin_coordinate_caps hn hL D embed readout gamma Delta
    hLength hDelta hEmbed hρ₀ hReadout hSolve D.coefficients
    (fun _ _ => ⟨le_rfl, le_rfl, le_rfl, le_rfl, le_rfl, le_rfl, le_rfl⟩)

end FiniteCausalSwiGLUData
end AttentionHead
