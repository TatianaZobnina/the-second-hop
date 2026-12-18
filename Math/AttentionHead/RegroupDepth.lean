module

import all Math.AttentionHead.MLPResidual
public import Math.AttentionHead.RegroupRecurrence

/-! # Regrouped bounds along four trajectories at every network depth -/

public section
noncomputable section
namespace AttentionHead.Regroup

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Same network hypotheses and scaling as the original majorization theorem.
The recurrence uses the full paper coefficient 2 K'. -/
theorem network_majorized
    [CompleteSpace E] {N : ℕ} (hN : 0 < N)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (μ : ℕ) (abar : ℝ) (R β ρ : ℕ → ℝ)
    (hbar : 0 ≤ abar) (hsmall : (μ : ℝ) * abar ≤ 1)
    (hR : ∀ n, 0 ≤ R n) (hβ : ∀ n, 0 ≤ β n) (hρ : ∀ n, 0 ≤ ρ n)
    (hV : ∀ n h, h ∈ (layers n).attention.heads →
      ‖(layers n).attention.values h‖ ≤ R n)
    (hB : ∀ n h, h ∈ (layers n).attention.heads →
      ‖(layers n).attention.logits h‖ ≤ β n)
    (hAlpha : ∀ n, 2 * Real.exp (2 * β n * ρ n ^ 2) / (N : ℝ) ≤ abar)
    (hMLPradius : ∀ n, ρ n +
      ((layers n).attention.heads.card : ℝ) * (R n * ρ n) ≤
        (layers n).mlp.radius)
    (hρstep : ∀ n, ρ (n + 1) = (1 + (layers n).mlp.lipschitz) *
      (ρ n + ((layers n).attention.heads.card : ℝ) * (R n * ρ n)))
    (hx00 : ∀ k, ‖x00 k‖ ≤ ρ 0) (hx10 : ∀ k, ‖x10 k‖ ≤ ρ 0)
    (hx01 : ∀ k, ‖x01 k‖ ≤ ρ 0) (hx11 : ∀ k, ‖x11 k‖ ≤ ρ 0)
    (h10Initial : ∀ k ∉ S, x10 k = x00 k)
    (h01Initial : ∀ k ∉ T, x01 k = x00 k)
    (h11SInitial : ∀ k ∉ S, x11 k = x01 k)
    (h11TInitial : ∀ k ∉ T, x11 k = x10 k)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hSlate : ∀ k ∈ S, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hTlate : ∀ k ∈ T, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hST : Disjoint S T) :
    let a := (μ : ℝ) * abar
    let H : ℕ → ℝ := fun n => ((layers n).attention.heads.card : ℝ)
    let K : ℕ → ℝ := fun n =>
      4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2)
    let K' : ℕ → ℝ := fun n => R n * (1 + 2 * β n * ρ n ^ 2)
    let O : ℕ → ℝ := fun n => 2 * ρ n
    let m : ℕ → ℝ := fun n => (layers n).mlp.lipschitz
    let c : ℕ → ℝ := fun n => (layers n).mlp.curvature
    let Omlp : ℕ → ℝ := fun n =>
      ρ n + ((layers n).attention.heads.card : ℝ) * (R n * ρ n)
    ∀ n,
      causalSmoothMLPNetworkFourPointP layers S T x00 x10 x01 x11 n ≤
        a * (recurrence H K (fun n => 2 * K' n) O m c Omlp n).1 ∧
      causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 n ≤
        a ^ 2 * (recurrence H K (fun n => 2 * K' n) O m c Omlp n).2.2 ∧
      causalSmoothMLPNetworkFourPointQ' layers S T x00 x10 x01 x11 n ≤
        a * (recurrence H K (fun n => 2 * K' n) O m c Omlp n).2.1 := by
  intro a H K K' O m c Omlp
  let P : ℕ → ℝ := causalSmoothMLPNetworkFourPointP layers S T x00 x10 x01 x11
  let Q : ℕ → ℝ := causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11
  let Q' : ℕ → ℝ := causalSmoothMLPNetworkFourPointQ' layers S T x00 x10 x01 x11
  have hradius00 := causalSmoothMLPNetworkState_radius_le
    layers R ρ x00 hx00 hR hρ hV hMLPradius hρstep
  have hradius10 := causalSmoothMLPNetworkState_radius_le
    layers R ρ x10 hx10 hR hρ hV hMLPradius hρstep
  have hradius01 := causalSmoothMLPNetworkState_radius_le
    layers R ρ x01 hx01 hR hρ hV hMLPradius hρstep
  have hradius11 := causalSmoothMLPNetworkState_radius_le
    layers R ρ x11 hx11 hR hρ hV hMLPradius hρstep
  have hInitialEarly : ∀ k : Fin N, (k.val : ℝ) + 1 < (N : ℝ) / 2 →
      x10 k = x00 k ∧ x01 k = x00 k ∧ x11 k = x00 k := by
    intro k hk
    have hkS : k ∉ S := by
      intro hmem
      linarith [hSlate k hmem]
    have hkT : k ∉ T := by
      intro hmem
      linarith [hTlate k hmem]
    exact ⟨h10Initial k hkS, h01Initial k hkT,
      (h11SInitial k hkS).trans (h01Initial k hkT)⟩
  have hEarly := causalSmoothMLPNetworkState_fourPoint_early_agreement
    layers x00 x10 x01 x11 hInitialEarly
  have inv (n : ℕ) : Covers a (recurrence H K (fun i => 2 * K' i) O m c Omlp n)
      (P n) (Q n) (Q' n) := by
    induction n with
    | zero =>
      have hz := causalFourPoint_initial_scalars_zero S T hST
        x00 x10 x01 x11 h10Initial h01Initial h11SInitial h11TInitial
      simp only [P, Q, Q', causalSmoothMLPNetworkFourPointP, causalSmoothMLPNetworkFourPointQ,
        causalSmoothMLPNetworkFourPointQ', causalSmoothMLPNetworkState_zero, recurrence,
        hz.1, hz.2.1, hz.2.2]
      exact covers_zero a
    | succ n ih =>
      have next := normalized_layer hN (layers n)
        (causalSmoothMLPNetworkState layers x00 n)
        (causalSmoothMLPNetworkState layers x10 n)
        (causalSmoothMLPNetworkState layers x01 n)
        (causalSmoothMLPNetworkState layers x11 n) S T μ (R n) (β n) (ρ n) abar
        (hR n) (hβ n) (hρ n) hbar hsmall (hV n) (hB n) (hAlpha n)
        hSsize hTsize hSlate hTlate hST (hradius00 n) (hradius10 n)
        (hradius01 n) (hradius11 n) (hEarly n) (hMLPradius n) _ ih
      rw [recurrence]
      have hcoeff : 2 * K' n = 2 * R n * (1 + 2 * β n * ρ n ^ 2) :=
        (mul_assoc _ _ _).symm
      rw [hcoeff]
      exact next
  exact fun n => (inv n).2.2.2

/-- Comparison needs only the coefficients of the first L layers. The first
coordinate agrees exactly even when the other coordinates differ. -/
theorem recurrence_compare (H K K' O m c r : ℕ → ℝ) (L : ℕ)
    (hn : ∀ i < L, 0 ≤ H i ∧ 0 ≤ K i ∧ 0 ≤ K' i ∧ 0 ≤ O i ∧
      0 ≤ m i ∧ 0 ≤ c i ∧ 0 ≤ r i) :
    let t := recurrence H K K' O m c r L
    let old := smoothMLPPaperRecurrence H K K' O m c r L
    0 ≤ t.1 ∧ 0 ≤ t.2.1 ∧ 0 ≤ t.2.2 ∧
      t.1 = old.1 ∧ t.2.1 ≤ old.2.1 ∧ t.2.2 ≤ old.2.2 := by
  induction L with
  | zero => simp [recurrence]
  | succ i ih =>
    obtain ⟨hp, hq, ht, ep, eq, et⟩ := ih (fun j hj => hn j (Nat.lt_succ_of_lt hj))
    obtain ⟨hH, hK, hL, hO, hm, hc, hr⟩ := hn i (Nat.lt_succ_self i)
    obtain ⟨up, uq, ut⟩ := step_compare H K K' O m c r i
      (recurrence H K K' O m c r i) hH hK hO hm hp
    rw [recurrence, smoothMLPPaperRecurrence_succ]
    refine ⟨?_, ?_, ?_, up.trans ?_, uq.trans ?_, ut.trans ?_⟩
    · simp only [step]; positivity
    · simp only [step]; positivity
    · simp only [step]; positivity
    · simp only [smoothMLPPaperStep, ep]
    · simp only [smoothMLPPaperStep, ep]
      gcongr
    · simp only [smoothMLPPaperStep, ep]
      gcongr

end AttentionHead.Regroup
