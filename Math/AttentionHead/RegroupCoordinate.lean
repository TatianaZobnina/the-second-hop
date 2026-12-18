module

import all Math.AttentionHead.SwiGLUCoordinate
public import Math.AttentionHead.RegroupMargin
public import Math.AttentionHead.SwiGLUCoordinate

/-! # Finite SwiGLU margin with regrouped coordinates and optional common caps -/

public section
noncomputable section
namespace AttentionHead.Regroup

@[expose] def state (a : PaperCoefficients) :=
  recurrence a.H a.K a.Kpaper a.O a.lip a.curv a.radius

/-- Only indices strictly below the requested depth enter the comparison. -/
theorem state_mono {a b : PaperCoefficients} {L : ℕ}
    (ha : a.Nonneg) (hab : a.Below b L) : state a L ≤ state b L := by
  unfold state
  induction L with
  | zero => exact le_rfl
  | succ i ih =>
    have hn := recurrence_compare a.H a.K a.Kpaper a.O a.lip a.curv a.radius i
      (fun j _ => ha j)
    obtain ⟨hp, hpp, ht, _⟩ := hn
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
    rw [recurrence, recurrence]
    refine ⟨?_, ?_, ?_⟩ <;> simp only [step] <;> gcongr

/-- The regrouped coefficient never exceeds the original one for the same budgets. -/
theorem theta_le_paper {a : PaperCoefficients} (ha : a.Nonneg) (L : ℕ) :
    (state a L).2.2 ≤ (a.state L).2.2 :=
  (recurrence_compare a.H a.K a.Kpaper a.O a.lip a.curv a.radius L
    (fun j _ => ha j)).2.2.2.2.2

/-- Common caps need not be nonnegative after the final layer. On the finite
prefix this follows from domination of the actual decoder coefficients. -/
theorem theta_caps_le_paper {N L : ℕ} {κ : Type*} [DecidableEq κ] {d m : ℕ}
    (D : FiniteCausalSwiGLUData N L κ d m) {cap : PaperCoefficients}
    (hcap : D.coefficients.Below cap L) :
    (state cap L).2.2 ≤ (cap.state L).2.2 := by
  refine (recurrence_compare cap.H cap.K cap.Kpaper cap.O cap.lip cap.curv cap.radius
    L ?_).2.2.2.2.2
  intro i hi
  obtain ⟨h, k, l, o, u, v, r⟩ := D.coefficients_nonneg i
  obtain ⟨h', k', l', o', u', v', r'⟩ := hcap i hi
  exact ⟨h.trans h', k.trans k', l.trans l', o.trans o', u.trans u', v.trans v', r.trans r'⟩

/-- The same cap comparison as in the original finite decoder theorem. -/
theorem swiglu_margin_caps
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
    gamma ≤ 8 * (state cap L).2.2 * Real.exp (2 * Delta) /
      (((n + 1 : ℕ) : ℝ) ^ 2) := by
  have ht := (state_mono D.coefficients_nonneg hcap).2.2
  have hm : gamma ≤ 8 * (state D.coefficients L).2.2 * Real.exp (2 * Delta) /
      (((n + 1 : ℕ) : ℝ) ^ 2) :=
    smooth_margin_finite
      hn hL D.smoothMLPData embed readout gamma Delta hLength
      (by rw [D.smoothMLPData_beta, D.smoothMLPData_rho]; exact hDelta)
      hEmbed (by rw [D.smoothMLPData_rho]; exact hρ₀) hReadout hSolve
  exact hm.trans (by gcongr)

/-- Taking the actual coefficients discharges the comparison by reflexivity. -/
theorem swiglu_margin_finite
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
    gamma ≤ 8 * (state D.coefficients L).2.2 * Real.exp (2 * Delta) /
      (((n + 1 : ℕ) : ℝ) ^ 2) :=
  swiglu_margin_caps hn hL D embed readout gamma Delta
    hLength hDelta hEmbed hρ₀ hReadout hSolve D.coefficients
    (fun _ _ => ⟨le_rfl, le_rfl, le_rfl, le_rfl, le_rfl, le_rfl, le_rfl⟩)

end AttentionHead.Regroup
