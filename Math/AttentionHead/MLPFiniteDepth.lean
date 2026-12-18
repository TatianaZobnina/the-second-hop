module

public import Math.AttentionHead.FiniteDepth
public import Math.AttentionHead.MLPResidual

/-!
# Finite-depth smooth-MLP decoder interface

Finite attention-plus-MLP data are extended by empty attention and identity
residual-MLP layers. The state radius is held constant after the final layer.
-/

public section

namespace AttentionHead

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Zero residual MLP used for finite-depth padding. -/
@[expose]
noncomputable def emptySmoothResidualMLP (radius : ℝ) (hradius : 0 ≤ radius) :
    SmoothResidualMLP E where
  f := fun _ => 0
  radius := radius
  lipschitz := 0
  curvature := 0
  radius_nonneg := hradius
  lipschitz_nonneg := le_rfl
  curvature_nonneg := le_rfl
  map_zero := rfl
  smoothAt := by
    intro x hx
    exact contDiffAt_const
  deriv_bound := by
    intro x hx
    simp
  second_deriv_action_bound := by
    intro x hx a b
    simp

/-- Empty smooth-MLP decoder layer, with an identity residual MLP. -/
@[expose]
noncomputable def emptyCausalSmoothMLPLayer {N : ℕ} (κ : Type*)
    [DecidableEq κ] (radius : ℝ) (hradius : 0 ≤ radius) :
    CausalSmoothMLPLayer E N κ where
  attention := emptyCausalMaskedLayerConfig (N := N) κ
  mlp := emptySmoothResidualMLP radius hradius

/-- Extend finite smooth-MLP layers with empty residual-attention layers and
zero residual MLPs. The padded MLP regularity ball is the terminal state ball. -/
@[expose]
noncomputable def extendCausalSmoothMLPLayers {N L : ℕ} {κ : Type*}
    [DecidableEq κ] (layers : Fin L → CausalSmoothMLPLayer E N κ)
    (terminalRadius : ℝ) (hterminalRadius : 0 ≤ terminalRadius) :
    ℕ → CausalSmoothMLPLayer E N κ := fun n =>
  if hn : n < L then layers ⟨n, hn⟩
  else emptyCausalSmoothMLPLayer (N := N) κ terminalRadius hterminalRadius

@[simp] theorem extendCausalSmoothMLPLayers_of_lt {N L : ℕ} {κ : Type*}
    [DecidableEq κ] (layers : Fin L → CausalSmoothMLPLayer E N κ)
    (terminalRadius : ℝ) (hterminalRadius : 0 ≤ terminalRadius)
    (n : ℕ) (hn : n < L) :
    extendCausalSmoothMLPLayers layers terminalRadius hterminalRadius n =
      layers ⟨n, hn⟩ := by
  simp [extendCausalSmoothMLPLayers, hn]

@[simp] theorem extendCausalSmoothMLPLayers_of_ge {N L : ℕ} {κ : Type*}
    [DecidableEq κ] (layers : Fin L → CausalSmoothMLPLayer E N κ)
    (terminalRadius : ℝ) (hterminalRadius : 0 ≤ terminalRadius)
    (n : ℕ) (hn : L ≤ n) :
    extendCausalSmoothMLPLayers layers terminalRadius hterminalRadius n =
      emptyCausalSmoothMLPLayer (N := N) κ terminalRadius hterminalRadius := by
  simp [extendCausalSmoothMLPLayers, Nat.not_lt.mpr hn]

/-- Finite smooth-MLP layer data and the hypotheses required by Theorem 10. -/
structure FiniteCausalSmoothMLPData (N L : ℕ) (κ : Type*)
    [DecidableEq κ] where
  layers : Fin L → CausalSmoothMLPLayer E N κ
  R : Fin L → ℝ
  beta : Fin L → ℝ
  rho : Fin (L + 1) → ℝ
  hR : ∀ i, 0 ≤ R i
  hBeta : ∀ i, 0 ≤ beta i
  hRho : ∀ i, 0 ≤ rho i
  hV : ∀ i h, h ∈ (layers i).attention.heads →
    ‖(layers i).attention.values h‖ ≤ R i
  hB : ∀ i h, h ∈ (layers i).attention.heads →
    ‖(layers i).attention.logits h‖ ≤ beta i
  hMLPradius : ∀ i,
    rho i.castSucc + ((layers i).attention.heads.card : ℝ) *
      (R i * rho i.castSucc) ≤ (layers i).mlp.radius
  hRadiusStep : ∀ i,
    rho i.succ = (1 + (layers i).mlp.lipschitz) *
      (rho i.castSucc + ((layers i).attention.heads.card : ℝ) *
        (R i * rho i.castSucc))

namespace FiniteCausalSmoothMLPData

@[expose]
noncomputable def layersNat {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ) :
    ℕ → CausalSmoothMLPLayer E N κ :=
  extendCausalSmoothMLPLayers D.layers (D.rho ⟨L, by omega⟩)
    (D.hRho ⟨L, by omega⟩)

@[simp] theorem layersNat_eq_tail {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ) (n : ℕ) (hn : L ≤ n) :
    D.layersNat n = emptyCausalSmoothMLPLayer (N := N) κ
      (D.rho ⟨L, by omega⟩) (D.hRho ⟨L, by omega⟩) := by
  exact extendCausalSmoothMLPLayers_of_ge D.layers _ _ n hn

@[expose]
def RNat {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ) : ℕ → ℝ :=
  extendFiniteLayerParameter D.R

@[expose]
def betaNat {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ) : ℕ → ℝ :=
  extendFiniteLayerParameter D.beta

@[expose]
def rhoNat {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ) : ℕ → ℝ :=
  extendFiniteRadius D.rho

@[simp] theorem rhoNat_eq_of_le {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ) (n : ℕ) (hn : n ≤ L) :
    D.rhoNat n = D.rho ⟨n, by omega⟩ := by
  simp [rhoNat, extendFiniteRadius, Nat.min_eq_left hn]

@[simp] theorem rhoNat_eq_tail {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ) (n : ℕ) (hn : L ≤ n) :
    D.rhoNat n = D.rho ⟨L, by omega⟩ := by
  simp [rhoNat, extendFiniteRadius, Nat.min_eq_right hn]

theorem RNat_nonneg {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ) (n : ℕ) :
    0 ≤ D.RNat n := by
  by_cases hn : n < L
  · simpa [RNat, extendFiniteLayerParameter, hn] using D.hR ⟨n, hn⟩
  · simp [RNat, extendFiniteLayerParameter, hn]

theorem betaNat_nonneg {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ) (n : ℕ) :
    0 ≤ D.betaNat n := by
  by_cases hn : n < L
  · simpa [betaNat, extendFiniteLayerParameter, hn] using D.hBeta ⟨n, hn⟩
  · simp [betaNat, extendFiniteLayerParameter, hn]

theorem rhoNat_nonneg {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ) (n : ℕ) :
    0 ≤ D.rhoNat n := D.hRho ⟨min n L, by omega⟩

theorem layersNat_value_bound {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ) (n : ℕ) (h : κ)
    (hh : h ∈ (D.layersNat n).attention.heads) :
    ‖(D.layersNat n).attention.values h‖ ≤ D.RNat n := by
  by_cases hn : n < L
  · have hh' : h ∈ (D.layers ⟨n, hn⟩).attention.heads := by
      simpa [layersNat, extendCausalSmoothMLPLayers, hn] using hh
    simpa [layersNat, RNat, extendCausalSmoothMLPLayers,
      extendFiniteLayerParameter, hn] using D.hV ⟨n, hn⟩ h hh'
  · have hfalse : False := by
      simp [layersNat, extendCausalSmoothMLPLayers,
        emptyCausalSmoothMLPLayer, emptyCausalMaskedLayerConfig, hn] at hh
    exact hfalse.elim

theorem layersNat_logit_bound {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ) (n : ℕ) (h : κ)
    (hh : h ∈ (D.layersNat n).attention.heads) :
    ‖(D.layersNat n).attention.logits h‖ ≤ D.betaNat n := by
  by_cases hn : n < L
  · have hh' : h ∈ (D.layers ⟨n, hn⟩).attention.heads := by
      simpa [layersNat, extendCausalSmoothMLPLayers, hn] using hh
    simpa [layersNat, betaNat, extendCausalSmoothMLPLayers,
      extendFiniteLayerParameter, hn] using D.hB ⟨n, hn⟩ h hh'
  · have hfalse : False := by
      simp [layersNat, extendCausalSmoothMLPLayers,
        emptyCausalSmoothMLPLayer, emptyCausalMaskedLayerConfig, hn] at hh
    exact hfalse.elim

theorem layersNat_mlp_radius {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ) (n : ℕ) :
    D.rhoNat n + ((D.layersNat n).attention.heads.card : ℝ) *
      (D.RNat n * D.rhoNat n) ≤ (D.layersNat n).mlp.radius := by
  by_cases hn : n < L
  · have hnle : n ≤ L := Nat.le_of_lt hn
    rw [rhoNat_eq_of_le D n hnle]
    simpa [layersNat, RNat, extendCausalSmoothMLPLayers,
      extendFiniteLayerParameter, hn] using D.hMLPradius ⟨n, hn⟩
  · have hL : L ≤ n := by omega
    rw [rhoNat_eq_tail D n hL, layersNat_eq_tail D n hL]
    simp [RNat, extendFiniteLayerParameter, emptyCausalSmoothMLPLayer,
      emptySmoothResidualMLP, emptyCausalMaskedLayerConfig]

theorem rhoNat_step {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ) (n : ℕ) :
    D.rhoNat (n + 1) = (1 + (D.layersNat n).mlp.lipschitz) *
      (D.rhoNat n + ((D.layersNat n).attention.heads.card : ℝ) *
        (D.RNat n * D.rhoNat n)) := by
  by_cases hn : n < L
  · have hn1 : n + 1 ≤ L := by omega
    rw [rhoNat_eq_of_le D (n + 1) hn1,
      rhoNat_eq_of_le D n (Nat.le_of_lt hn)]
    simpa [layersNat, RNat, extendCausalSmoothMLPLayers,
      extendFiniteLayerParameter, hn] using D.hRadiusStep ⟨n, hn⟩
  · have hL : L ≤ n := by omega
    rw [rhoNat_eq_tail D (n + 1) (by omega), rhoNat_eq_tail D n hL,
      layersNat_eq_tail D n hL]
    simp [RNat, extendFiniteLayerParameter, emptyCausalSmoothMLPLayer,
      emptyCausalMaskedLayerConfig, emptySmoothResidualMLP]




/-- Finite-depth scalar envelope bound for arbitrary disjoint edit groups and
four initial trajectories. The hypotheses concern only the first `L` actual
layers; the zero/identity tail is discharged by the finite-data adapter. -/
theorem causalSmoothMLPNetworkFourPoint_envelopes_finite
    [CompleteSpace E] {N L : ℕ} (hN : 0 < N) (hLpos : 0 < L)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (μ : ℕ) (abar : ℝ)
    (hbar : 0 ≤ abar) (hsmall : (μ : ℝ) * abar ≤ 1)
    (hAlpha : ∀ i : Fin L,
      2 * Real.exp (2 * D.beta i * (D.rho i.castSucc) ^ 2) / (N : ℝ) ≤ abar)
    (hx00 : ∀ k, ‖x00 k‖ ≤ D.rho ⟨0, by omega⟩)
    (hx10 : ∀ k, ‖x10 k‖ ≤ D.rho ⟨0, by omega⟩)
    (hx01 : ∀ k, ‖x01 k‖ ≤ D.rho ⟨0, by omega⟩)
    (hx11 : ∀ k, ‖x11 k‖ ≤ D.rho ⟨0, by omega⟩)
    (h10Initial : ∀ k ∉ S, x10 k = x00 k)
    (h01Initial : ∀ k ∉ T, x01 k = x00 k)
    (h11SInitial : ∀ k ∉ S, x11 k = x01 k)
    (h11TInitial : ∀ k ∉ T, x11 k = x10 k)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hSlate : ∀ k ∈ S, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hTlate : ∀ k ∈ T, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hST : Disjoint S T) :
    let a := (μ : ℝ) * abar
    let H : ℕ → ℝ := fun n => ((D.layersNat n).attention.heads.card : ℝ)
    let K : ℕ → ℝ := fun n =>
      4 * D.RNat n * D.betaNat n * D.rhoNat n *
        (1 + 2 * D.betaNat n * D.rhoNat n ^ 2)
    let Khalf : ℕ → ℝ := fun n =>
      D.RNat n * (1 + 2 * D.betaNat n * D.rhoNat n ^ 2)
    let O : ℕ → ℝ := fun n => 2 * D.rhoNat n
    let m : ℕ → ℝ := fun n => (D.layersNat n).mlp.lipschitz
    let c : ℕ → ℝ := fun n => (D.layersNat n).mlp.curvature
    let Omlp : ℕ → ℝ := fun n => D.rhoNat n +
      ((D.layersNat n).attention.heads.card : ℝ) *
        (D.RNat n * D.rhoNat n)
    causalSmoothMLPNetworkFourPointP D.layersNat S T x00 x10 x01 x11 L ≤
        a * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
          O m c Omlp L).1 ∧
      causalSmoothMLPNetworkFourPointQ D.layersNat S T x00 x10 x01 x11 L ≤
        a ^ 2 * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
          O m c Omlp L).2.2 ∧
      causalSmoothMLPNetworkFourPointQ' D.layersNat S T x00 x10 x01 x11 L ≤
        a * (smoothMLPPaperRecurrence H K (fun n => 2 * Khalf n)
          O m c Omlp L).2.1 := by
  classical
  have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
  have hAlphaNat : ∀ n, 2 * Real.exp
      (2 * D.betaNat n * D.rhoNat n ^ 2) / (N : ℝ) ≤ abar := by
    intro n
    by_cases hn : n < L
    · have hni : n ≤ L := by omega
      have hBeta : D.betaNat n = D.beta ⟨n, hn⟩ := by
        simp [betaNat, extendFiniteLayerParameter, hn]
      have hRho : D.rhoNat n = D.rho (Fin.castSucc ⟨n, hn⟩) := by
        rw [D.rhoNat_eq_of_le n hni]
        rfl
      rw [hBeta, hRho]
      exact hAlpha ⟨n, hn⟩
    · have hL : L ≤ n := by omega
      have hBeta : D.betaNat n = 0 := by
        simp [betaNat, extendFiniteLayerParameter, hn]
      rw [hBeta, D.rhoNat_eq_tail n hL]
      have hAlphaZero : (2 : ℝ) / (N : ℝ) ≤ abar := by
        let i : Fin L := ⟨0, hLpos⟩
        have hexp : 1 ≤ Real.exp
            (2 * D.beta i * (D.rho i.castSucc) ^ 2) :=
          Real.one_le_exp (by positivity [D.hBeta i, D.hRho i.castSucc])
        have hmul : 2 ≤ 2 * Real.exp
            (2 * D.beta i * (D.rho i.castSucc) ^ 2) := by
          nlinarith [hexp]
        have hfrac : 2 / (N : ℝ) ≤
            2 * Real.exp (2 * D.beta i * (D.rho i.castSucc) ^ 2) /
              (N : ℝ) := by
          rw [div_eq_mul_inv, div_eq_mul_inv]
          exact mul_le_mul_of_nonneg_right hmul
            (inv_nonneg.mpr hNpos.le)
        exact le_trans hfrac (hAlpha i)
      simpa [Real.exp_zero] using hAlphaZero
  have hMajor := causalSmoothMLPNetworkFourPoint_majorized_by_sequence
    hN D.layersNat S T x00 x10 x01 x11 μ abar
    D.RNat D.betaNat D.rhoNat hbar hsmall D.RNat_nonneg D.betaNat_nonneg D.rhoNat_nonneg
    D.layersNat_value_bound D.layersNat_logit_bound hAlphaNat
    D.layersNat_mlp_radius D.rhoNat_step
    (fun k => by simpa [rhoNat, extendFiniteRadius] using hx00 k)
    (fun k => by simpa [rhoNat, extendFiniteRadius] using hx10 k)
    (fun k => by simpa [rhoNat, extendFiniteRadius] using hx01 k)
    (fun k => by simpa [rhoNat, extendFiniteRadius] using hx11 k)
    h10Initial h01Initial h11SInitial h11TInitial hSsize hTsize
    hSlate hTlate hST
  simpa only [FiniteCausalSmoothMLPData.layersNat] using hMajor L

theorem deltaNat_bound {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) N L κ) (hL : 0 < L)
    (Delta : ℝ)
    (hDelta : ∀ i : Fin L,
      2 * D.beta i * (D.rho i.castSucc) ^ 2 ≤ Delta) :
    ∀ n, 2 * D.betaNat n * D.rhoNat n ^ 2 ≤ Delta := by
  have hDelta0 : 0 ≤ Delta := by
    let i : Fin L := ⟨0, hL⟩
    have hterm : 0 ≤ 2 * D.beta i * (D.rho i.castSucc) ^ 2 := by
      positivity [D.hBeta i, D.hRho i.castSucc]
    exact le_trans hterm (hDelta i)
  intro n
  by_cases hn : n < L
  · have hnle : n ≤ L := by omega
    have hi : (⟨n, hn⟩ : Fin L).castSucc = (⟨n, by omega⟩ : Fin (L + 1)) := by
      apply Fin.ext
      rfl
    rw [show D.betaNat n = D.beta ⟨n, hn⟩ by
      simp [betaNat, extendFiniteLayerParameter, hn],
      rhoNat_eq_of_le D n hnle]
    rw [← hi]
    exact hDelta ⟨n, hn⟩
  · have hβzero : D.betaNat n = 0 := by
      simp [betaNat, extendFiniteLayerParameter, hn]
    rw [hβzero, rhoNat_eq_tail D n (by omega)]
    simpa only [mul_zero, zero_mul] using hDelta0

/-- Finite smooth-MLP margin correctness is interpreted through the empty-tail
extension. Its output at depth `L` agrees with the finite network. -/
def SmoothMLPPCFiniteMarginCorrect {n L : ℕ} {κ : Type*}
    [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) (n + 1) L κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (gamma : ℝ) : Prop :=
  SmoothMLPPCMarginCorrect D.layersNat embed readout L gamma

/-- Finite-depth smooth-MLP decoder margin bound. All norm, smoothness,
and radius assumptions are given only for the `L` actual layers; the padding
is handled internally by the canonical identity-residual tail. -/
theorem pcSmoothMLPDecoder_margin_bound_finite
    [CompleteSpace E] {n L : ℕ} (hn : 5 ≤ n) (hL : 0 < L)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) (n + 1) L κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (gamma Delta : ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ i : Fin L,
      2 * D.beta i * (D.rho i.castSucc) ^ 2 ≤ Delta)
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1)
    (hρ₀ : 1 ≤ D.rho ⟨0, by omega⟩)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : D.SmoothMLPPCFiniteMarginCorrect embed readout gamma) :
    gamma ≤ 8 *
      (smoothMLPPaperRecurrence
        (fun ℓ => ((D.layersNat ℓ).attention.heads.card : ℝ))
        (fun ℓ => 4 * D.RNat ℓ * D.betaNat ℓ * D.rhoNat ℓ *
          (1 + 2 * D.betaNat ℓ * D.rhoNat ℓ ^ 2))
        (fun ℓ => 2 * D.RNat ℓ *
          (1 + 2 * D.betaNat ℓ * D.rhoNat ℓ ^ 2))
        (fun ℓ => 2 * D.rhoNat ℓ)
        (fun ℓ => (D.layersNat ℓ).mlp.lipschitz)
        (fun ℓ => (D.layersNat ℓ).mlp.curvature)
        (fun ℓ => D.rhoNat ℓ +
          ((D.layersNat ℓ).attention.heads.card : ℝ) *
            (D.RNat ℓ * D.rhoNat ℓ)) L).2.2 *
      Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
  apply pcSmoothMLPDecoder_margin_bound hn D.layersNat embed readout L gamma Delta
    D.RNat D.betaNat D.rhoNat hLength (D.deltaNat_bound hL Delta hDelta)
    D.RNat_nonneg D.betaNat_nonneg D.rhoNat_nonneg
  · exact D.layersNat_value_bound
  · exact D.layersNat_logit_bound
  · exact D.layersNat_mlp_radius
  · exact D.rhoNat_step
  · exact hEmbed
  · simpa [rhoNat, extendFiniteRadius] using hρ₀
  · exact hReadout
  · exact hSolve


end FiniteCausalSmoothMLPData

end AttentionHead
