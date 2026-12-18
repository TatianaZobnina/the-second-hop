module

public import Math.AttentionHead.PointerChasing

/-!
# Finite-depth decoder interface

Adapters from publication-style finite layer families to the global sequences
used by the decoder margin theorem.
-/

public section

namespace AttentionHead

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Empty layer for finite-depth padding. -/
@[expose]
noncomputable def emptyCausalMaskedLayerConfig {N : ℕ} (κ : Type*) [DecidableEq κ] :
    CausalMaskedLayerConfig E N κ where
  heads := ∅
  logits := fun _ => 0
  values := fun _ => 0

/-- Extend a finite layer family with empty residual-attention layers. -/
@[expose]
noncomputable def extendCausalMaskedLayers {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : Fin L → CausalMaskedLayerConfig E N κ) :
    ℕ → CausalMaskedLayerConfig E N κ := fun n =>
  if hn : n < L then layers ⟨n, hn⟩
  else emptyCausalMaskedLayerConfig (E := E) κ

@[simp] theorem extendCausalMaskedLayers_of_lt {N L : ℕ} {κ : Type*}
    [DecidableEq κ] (layers : Fin L → CausalMaskedLayerConfig E N κ)
    (n : ℕ) (hn : n < L) :
    extendCausalMaskedLayers layers n = layers ⟨n, hn⟩ := by
  simp [extendCausalMaskedLayers, hn]

@[simp] theorem extendCausalMaskedLayers_of_ge {N L : ℕ} {κ : Type*}
    [DecidableEq κ] (layers : Fin L → CausalMaskedLayerConfig E N κ)
    (n : ℕ) (hn : L ≤ n) :
    extendCausalMaskedLayers layers n = emptyCausalMaskedLayerConfig (E := E) κ := by
  simp [extendCausalMaskedLayers, Nat.not_lt.mpr hn]

@[expose]
def extendFiniteLayerParameter {L : ℕ} (a : Fin L → ℝ) : ℕ → ℝ :=
  fun n => if hn : n < L then a ⟨n, hn⟩ else 0

@[expose]
def extendFiniteRadius {L : ℕ} (rho : Fin (L + 1) → ℝ) (n : ℕ) : ℝ :=
  rho ⟨min n L, by omega⟩

/-- Finite layer data together with its norm and radius bounds. The radius is
recorded before every layer and after the last layer. -/
structure FiniteCausalDecoderData (N L : ℕ) (κ : Type*)
    [DecidableEq κ] where
  layers : Fin L → CausalMaskedLayerConfig E N κ
  R : Fin L → ℝ
  beta : Fin L → ℝ
  rho : Fin (L + 1) → ℝ
  hR : ∀ i, 0 ≤ R i
  hBeta : ∀ i, 0 ≤ beta i
  hRho : ∀ i, 0 ≤ rho i
  hV : ∀ i h, h ∈ (layers i).heads → ‖((layers i).values h)‖ ≤ R i
  hB : ∀ i h, h ∈ (layers i).heads → ‖((layers i).logits h)‖ ≤ beta i
  hRadiusStep : ∀ i,
    rho i.succ = rho i.castSucc +
      ((layers i).heads.card : ℝ) * (R i * rho i.castSucc)

namespace FiniteCausalDecoderData

noncomputable def layersNat {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) N L κ) :
    ℕ → CausalMaskedLayerConfig E N κ := extendCausalMaskedLayers D.layers

def RNat {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) N L κ) : ℕ → ℝ :=
  extendFiniteLayerParameter D.R

def betaNat {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) N L κ) : ℕ → ℝ :=
  extendFiniteLayerParameter D.beta

def rhoNat {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) N L κ) : ℕ → ℝ :=
  extendFiniteRadius D.rho

@[simp] theorem rhoNat_eq_of_le {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) N L κ) (n : ℕ) (hn : n ≤ L) :
    D.rhoNat n = D.rho ⟨n, by omega⟩ := by
  simp [rhoNat, extendFiniteRadius, Nat.min_eq_left hn]

@[simp] theorem rhoNat_eq_tail {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) N L κ) (n : ℕ) (hn : L ≤ n) :
    D.rhoNat n = D.rho ⟨L, by omega⟩ := by
  simp [rhoNat, extendFiniteRadius, Nat.min_eq_right hn]

theorem RNat_nonneg {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) N L κ) (n : ℕ) :
    0 ≤ D.RNat n := by
  by_cases hn : n < L
  · simpa [RNat, extendFiniteLayerParameter, hn] using D.hR ⟨n, hn⟩
  · simp [RNat, extendFiniteLayerParameter, hn]

theorem betaNat_nonneg {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) N L κ) (n : ℕ) :
    0 ≤ D.betaNat n := by
  by_cases hn : n < L
  · simpa [betaNat, extendFiniteLayerParameter, hn] using D.hBeta ⟨n, hn⟩
  · simp [betaNat, extendFiniteLayerParameter, hn]

theorem rhoNat_nonneg {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) N L κ) (n : ℕ) :
    0 ≤ D.rhoNat n := D.hRho ⟨min n L, by omega⟩

theorem layersNat_value_bound {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) N L κ) (n : ℕ) (h : κ)
    (hh : h ∈ (D.layersNat n).heads) :
    ‖((D.layersNat n).values h)‖ ≤ D.RNat n := by
  by_cases hn : n < L
  · have hh' : h ∈ (D.layers ⟨n, hn⟩).heads := by
      simpa [layersNat, extendCausalMaskedLayers, hn] using hh
    simpa [layersNat, RNat, extendCausalMaskedLayers,
      extendFiniteLayerParameter, hn] using D.hV ⟨n, hn⟩ h hh'
  · have hfalse : False := by
      simp [layersNat, extendCausalMaskedLayers,
        emptyCausalMaskedLayerConfig, hn] at hh
    exact hfalse.elim

theorem layersNat_logit_bound {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) N L κ) (n : ℕ) (h : κ)
    (hh : h ∈ (D.layersNat n).heads) :
    ‖((D.layersNat n).logits h)‖ ≤ D.betaNat n := by
  by_cases hn : n < L
  · have hh' : h ∈ (D.layers ⟨n, hn⟩).heads := by
      simpa [layersNat, extendCausalMaskedLayers, hn] using hh
    simpa [layersNat, betaNat, extendCausalMaskedLayers,
      extendFiniteLayerParameter, hn] using D.hB ⟨n, hn⟩ h hh'
  · have hfalse : False := by
      simp [layersNat, extendCausalMaskedLayers,
        emptyCausalMaskedLayerConfig, hn] at hh
    exact hfalse.elim

theorem rhoNat_step {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) N L κ) (n : ℕ) :
    D.rhoNat (n + 1) = D.rhoNat n +
      ((D.layersNat n).heads.card : ℝ) * (D.RNat n * D.rhoNat n) := by
  by_cases hn : n < L
  · have hn1 : n + 1 ≤ L := by omega
    rw [rhoNat_eq_of_le D (n + 1) hn1,
      rhoNat_eq_of_le D n (Nat.le_of_lt hn)]
    simpa [layersNat, RNat, extendCausalMaskedLayers,
      extendFiniteLayerParameter, hn] using D.hRadiusStep ⟨n, hn⟩
  · have hL : L ≤ n := by omega
    rw [rhoNat_eq_tail D (n + 1) (by omega), rhoNat_eq_tail D n hL]
    simp [layersNat, RNat, extendCausalMaskedLayers,
      extendFiniteLayerParameter, emptyCausalMaskedLayerConfig, hL]

theorem delta_nonneg {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) N L κ) (hL : 0 < L)
    (Delta : ℝ)
    (hDelta : ∀ i, 2 * D.beta i * (D.rho i.castSucc) ^ 2 ≤ Delta) :
    0 ≤ Delta := by
  let i : Fin L := ⟨0, hL⟩
  have hterm : 0 ≤ 2 * D.beta i * (D.rho i.castSucc) ^ 2 := by
    positivity [D.hBeta i, D.hRho i.castSucc]
  exact le_trans hterm (hDelta i)

theorem deltaNat_bound {N L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) N L κ) (hL : 0 < L)
    (Delta : ℝ)
    (hDelta : ∀ i, 2 * D.beta i * (D.rho i.castSucc) ^ 2 ≤ Delta) :
    ∀ n, 2 * D.betaNat n * D.rhoNat n ^ 2 ≤ Delta := by
  have hDelta0 := D.delta_nonneg hL Delta hDelta
  intro n
  by_cases hn : n < L
  · have hni : n ≤ L := by omega
    have hi : (⟨n, hn⟩ : Fin L).castSucc =
        (⟨n, by omega⟩ : Fin (L + 1)) := by
      apply Fin.ext
      rfl
    rw [show D.betaNat n = D.beta ⟨n, hn⟩ by
      simp [betaNat, extendFiniteLayerParameter, hn],
      show D.rhoNat n = D.rho ⟨n, by omega⟩ by
        exact D.rhoNat_eq_of_le n hni]
    rw [← hi]
    exact hDelta ⟨n, hn⟩
  · simp [betaNat, extendFiniteLayerParameter, hn]
    simpa [betaNat, extendFiniteLayerParameter, hn] using hDelta0

/-- Margin correctness for the finite decoder, interpreted through its
canonical empty-layer extension. The output is unchanged through depth L. -/
def PCFiniteMarginCorrect {n L : ℕ} {κ : Type*} [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) (n + 1) L κ)
    (embed : PCToken n → E)
    (readout : Fin n → E →L[ℝ] ℝ) (gamma : ℝ) : Prop :=
  PCMarginCorrect D.layersNat embed readout L gamma

/-- The decoder margin theorem with genuinely finite layer data. Finite
parameter bounds are extended by zero, and the state radius is held constant
after the last layer, so no assumptions on a fictitious infinite tail are
required from the user. -/
theorem pcDecoder_margin_bound_finite
    [CompleteSpace E]
    {n L : ℕ} (hn : 5 ≤ n) (hL : 0 < L)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) (n + 1) L κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (gamma Delta : ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ i : Fin L,
      2 * D.beta i * (D.rho i.castSucc) ^ 2 ≤ Delta)
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1) (hρ₀ : 1 ≤ D.rho ⟨0, by omega⟩)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : D.PCFiniteMarginCorrect embed readout gamma) :
    gamma ≤ 8 *
      (layerRecurrenceSequence
        (fun ℓ => ((D.layersNat ℓ).heads.card : ℝ))
        (fun ℓ => 4 * D.RNat ℓ * D.betaNat ℓ * D.rhoNat ℓ *
          (1 + 2 * D.betaNat ℓ * D.rhoNat ℓ ^ 2))
        (fun ℓ => 2 * D.RNat ℓ *
          (1 + 2 * D.betaNat ℓ * D.rhoNat ℓ ^ 2))
        (fun ℓ => 2 * D.rhoNat ℓ) L).2.2 *
      Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
  apply pcDecoder_margin_bound hn D.layersNat embed readout L gamma Delta
    D.RNat D.betaNat D.rhoNat hLength
  · exact D.deltaNat_bound hL Delta hDelta
  · exact D.RNat_nonneg
  · exact D.betaNat_nonneg
  · exact D.rhoNat_nonneg
  · exact D.layersNat_value_bound
  · exact D.layersNat_logit_bound
  · exact D.rhoNat_step
  · exact hEmbed
  · simpa [rhoNat, extendFiniteRadius] using hρ₀
  · exact hReadout
  · exact hSolve

end FiniteCausalDecoderData

end AttentionHead
