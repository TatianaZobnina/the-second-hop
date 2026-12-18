/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Math.AttentionHead.Core
public import Math.AttentionHead.FourPoint
public import Math.AttentionHead.HessianBounds
public import Math.AttentionHead.LayerBounds

/-!
# Causal attention over a query-dependent visible set

The original `weight` uses one fixed finite set of keys. These definitions
make the decoder's query-dependent visible prefix explicit.
-/

public section

noncomputable section

namespace AttentionHead

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Causal decoder visibility on `Fin N`: position `j` sees exactly the
positions at or before itself. -/
def causalVisiblePrefix {N : ℕ} (j : Fin N) : Finset (Fin N) := Finset.Iic j

@[simp] theorem mem_causalVisiblePrefix {N : ℕ} (j k : Fin N) :
    k ∈ causalVisiblePrefix j ↔ k ≤ j := by simp [causalVisiblePrefix]

@[simp] theorem self_mem_causalVisiblePrefix {N : ℕ} (j : Fin N) :
    j ∈ causalVisiblePrefix j := by simp [causalVisiblePrefix]

/-- Parameters for one causal masked residual-attention layer. The layer uses
the same finite head family at every query position, with each query attending
only to its causal prefix. -/
structure CausalMaskedLayerConfig (E : Type*)
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (N : ℕ) (κ : Type*) [DecidableEq κ] where
  heads : Finset κ
  logits : κ → BilinearLogit (E := E)
  values : κ → E →L[ℝ] E

instance causalVisiblePrefix_nonempty {N : ℕ} (j : Fin N) :
    Nonempty {k // k ∈ causalVisiblePrefix j} :=
  ⟨⟨j, self_mem_causalVisiblePrefix j⟩⟩

theorem causalVisiblePrefix_card_lower {N : ℕ} (j : Fin N)
    (hmid : (N : ℝ) / 2 ≤ (j.val : ℝ) + 1) :
    (N : ℝ) / 2 ≤ ((causalVisiblePrefix j).card : ℝ) := by
  rw [causalVisiblePrefix, Fin.card_Iic]
  simpa using hmid

/-- Restrict an update group to the subtype of visible positions. When the
original group is contained in `visible`, this restriction is bijective to it. -/
def restrictGroupToVisible (visible : Finset ι) (S : Finset ι) :
    Finset {k // k ∈ visible} :=
  visible.attach.filter (fun k => k.1 ∈ S)

omit [Fintype ι] in
@[simp] theorem mem_restrictGroupToVisible (visible S : Finset ι)
    (k : {i // i ∈ visible}) :
    k ∈ restrictGroupToVisible visible S ↔ k.1 ∈ S := by
  simp [restrictGroupToVisible]

omit [Fintype ι] in
theorem restrictGroupToVisible_card_eq (visible S : Finset ι)
    (hS : ∀ k ∈ S, k ∈ visible) :
    (restrictGroupToVisible visible S).card = S.card := by
  classical
  apply Finset.card_bij (s := restrictGroupToVisible visible S) (t := S)
    (fun k _ => k.1)
  · intro k hk
    exact (mem_restrictGroupToVisible visible S k).1 hk
  · intro k hk l hl h
    exact Subtype.ext h
  · intro k hk
    refine ⟨⟨k, hS k hk⟩, ?_, rfl⟩
    exact (mem_restrictGroupToVisible visible S ⟨k, hS k hk⟩).2 hk

omit [Fintype ι] in
theorem restrictGroupToVisible_card_le (visible S : Finset ι) :
    (restrictGroupToVisible visible S).card ≤ S.card := by
  classical
  apply Finset.card_le_card_of_injOn (fun k : {i // i ∈ visible} => k.1)
  · intro k hk
    exact (mem_restrictGroupToVisible visible S k).1 hk
  · intro k hk l hl h
    exact Subtype.ext h

omit [Fintype ι] in
theorem restrictGroupToVisible_disjoint (visible S T : Finset ι)
    (hST : Disjoint S T) :
    Disjoint (restrictGroupToVisible visible S)
      (restrictGroupToVisible visible T) := by
  rw [Finset.disjoint_left]
  intro k hkS hkT
  exact (Finset.disjoint_left.mp hST)
    ((mem_restrictGroupToVisible visible S k).1 hkS)
    ((mem_restrictGroupToVisible visible T k).1 hkT)

/-- If both update groups lie in the causal prefix, restriction to the visible
subtype preserves their sizes and disjointness. Thus the group-cardinality
coefficients in the envelope estimates remain exactly those of the paper. -/
theorem causalGroups_restrict_properties {N : ℕ} (j : Fin N)
    (S T : Finset (Fin N))
    (hS : ∀ k ∈ S, k ≤ j) (hT : ∀ k ∈ T, k ≤ j)
    (hST : Disjoint S T) :
    Disjoint (restrictGroupToVisible (causalVisiblePrefix j) S)
      (restrictGroupToVisible (causalVisiblePrefix j) T) ∧
    (restrictGroupToVisible (causalVisiblePrefix j) S).card = S.card ∧
    (restrictGroupToVisible (causalVisiblePrefix j) T).card = T.card := by
  refine ⟨restrictGroupToVisible_disjoint _ _ _ hST, ?_, ?_⟩
  · apply restrictGroupToVisible_card_eq
    intro k hk
    exact (mem_causalVisiblePrefix j k).2 (hS k hk)
  · apply restrictGroupToVisible_card_eq
    intro k hk
    exact (mem_causalVisiblePrefix j k).2 (hT k hk)

/-- Softmax denominator restricted to the keys visible at a given query. -/
def maskedPartition (B : BilinearLogit (E := E)) (q : E) (x : ι → E)
    (visible : Finset ι) : ℝ :=
  ∑ k ∈ visible, Real.exp ((B q) (x k))

/-- The masked softmax weight. Invisible keys receive weight zero. -/
def maskedWeight (B : BilinearLogit (E := E)) (q : E) (x : ι → E)
    (visible : Finset ι) (k : ι) : ℝ :=
  if k ∈ visible then
    Real.exp ((B q) (x k)) / maskedPartition B q x visible
  else 0

omit [Fintype ι] [DecidableEq ι] in
theorem maskedPartition_pos (B : BilinearLogit (E := E)) (q : E)
    (x : ι → E) (visible : Finset ι) (hne : visible.Nonempty) :
    0 < maskedPartition B q x visible := by
  classical
  unfold maskedPartition
  apply Finset.sum_pos
  · intro k hk
    exact Real.exp_pos _
  · exact hne

omit [Fintype ι] in
/-- A visible masked-softmax weight is bounded by the exponential logit range
divided by the number of visible keys. -/
theorem maskedWeight_le_exp_two_mul_sq_div_card
    (B : BilinearLogit (E := E)) (q : E) (x : ι → E)
    (visible : Finset ι) (k : ι) (hk : k ∈ visible) (hne : visible.Nonempty)
    (β ρ : ℝ) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hB : ‖B‖ ≤ β) (hq : ‖q‖ ≤ ρ) (hx : ∀ m ∈ visible, ‖x m‖ ≤ ρ) :
    maskedWeight B q x visible k ≤
      Real.exp (2 * β * ρ ^ 2) / (visible.card : ℝ) := by
  classical
  let δ : ℝ := β * ρ ^ 2
  have hδ : 0 ≤ δ := by dsimp [δ]; positivity
  have hcard : 0 < (visible.card : ℝ) := Nat.cast_pos.mpr hne.card_pos
  have hlogit (m : ι) (hm : m ∈ visible) :
      |(B q) (x m)| ≤ δ := by
    have h := logit_norm_le B q (x m) β ρ ρ hβ hρ hρ hB hq (hx m hm)
    rw [Real.norm_eq_abs] at h
    calc
      |(B q) (x m)| ≤ β * ρ * ρ := h
      _ = δ := by dsimp [δ]; ring
  have hlow (m : ι) (hm : m ∈ visible) :
      Real.exp (-δ) ≤ Real.exp ((B q) (x m)) :=
    Real.exp_le_exp.mpr (by have := (abs_le.mp (hlogit m hm)).1; linarith)
  have hhigh : Real.exp ((B q) (x k)) ≤ Real.exp δ :=
    Real.exp_le_exp.mpr (by have := (abs_le.mp (hlogit k hk)).2; linarith)
  have hden : (visible.card : ℝ) * Real.exp (-δ) ≤
      maskedPartition B q x visible := by
    calc
      _ = ∑ m ∈ visible, Real.exp (-δ) := by simp
      _ ≤ ∑ m ∈ visible, Real.exp ((B q) (x m)) := by
        apply Finset.sum_le_sum
        intro m hm
        exact hlow m hm
      _ = maskedPartition B q x visible := rfl
  have hratio : 0 ≤ Real.exp (2 * δ) / (visible.card : ℝ) :=
    div_nonneg (le_of_lt (Real.exp_pos _)) (le_of_lt hcard)
  rw [maskedWeight, ite_eq_left hk]
  apply (div_le_iff₀ (maskedPartition_pos B q x visible hne)).2
  calc
    Real.exp ((B q) (x k)) ≤ Real.exp δ := hhigh
    _ = ((visible.card : ℝ) * Real.exp (-δ)) *
        (Real.exp (2 * δ) / (visible.card : ℝ)) := by
          have hc : (visible.card : ℝ) ≠ 0 := ne_of_gt hcard
          field_simp [hc]
          rw [← Real.exp_add]
          congr 1
          ring
    _ ≤ maskedPartition B q x visible *
        (Real.exp (2 * δ) / (visible.card : ℝ)) :=
          mul_le_mul_of_nonneg_right hden hratio
  simp [δ, mul_assoc, mul_left_comm, mul_comm]

omit [Fintype ι] in
/-- Decoder form when the visible prefix has at least half the total length. -/
theorem maskedWeight_le_two_exp_div_length
    (B : BilinearLogit (E := E)) (q : E) (x : ι → E)
    (visible : Finset ι) (k : ι) (hk : k ∈ visible) (hne : visible.Nonempty)
    (N : ℕ) (hN : 0 < N)
    (hvisible : (N : ℝ) / 2 ≤ (visible.card : ℝ))
    (β ρ : ℝ) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hB : ‖B‖ ≤ β) (hq : ‖q‖ ≤ ρ)
    (hx : ∀ m ∈ visible, ‖x m‖ ≤ ρ) :
    maskedWeight B q x visible k ≤
      2 * Real.exp (2 * β * ρ ^ 2) / (N : ℝ) := by
  have hcard : 0 < (visible.card : ℝ) := Nat.cast_pos.mpr hne.card_pos
  have hNpos : 0 < (N : ℝ) := Nat.cast_pos.mpr hN
  have hNle : (N : ℝ) ≤ 2 * (visible.card : ℝ) := by linarith
  have hbase := maskedWeight_le_exp_two_mul_sq_div_card B q x visible k
    hk hne β ρ hβ hρ hB hq hx
  have hquot : Real.exp (2 * β * ρ ^ 2) / (visible.card : ℝ) ≤
      2 * Real.exp (2 * β * ρ ^ 2) / (N : ℝ) := by
    rw [div_le_div_iff₀ hcard hNpos]
    calc
      Real.exp (2 * β * ρ ^ 2) * (N : ℝ) ≤
          Real.exp (2 * β * ρ ^ 2) * (2 * (visible.card : ℝ)) :=
        mul_le_mul_of_nonneg_left hNle (le_of_lt (Real.exp_pos _))
      _ = (2 * Real.exp (2 * β * ρ ^ 2)) * (visible.card : ℝ) := by ring
  exact hbase.trans hquot

/-- On the latter half of a causal sequence, every visible softmax weight
has the `2 exp(2 β ρ²)/N` bound used in the paper. -/
theorem causalMaskedWeight_le_two_exp_div_length
    {N : ℕ} (hN : 0 < N) (j k : Fin N) (hk : k ∈ causalVisiblePrefix j)
    (hmid : (N : ℝ) / 2 ≤ (j.val : ℝ) + 1)
    (B : BilinearLogit (E := E)) (q : E) (x : Fin N → E)
    (hne : (causalVisiblePrefix j).Nonempty)
    (β ρ : ℝ) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hB : ‖B‖ ≤ β) (hq : ‖q‖ ≤ ρ)
    (hx : ∀ m ∈ causalVisiblePrefix j, ‖x m‖ ≤ ρ) :
    maskedWeight B q x (causalVisiblePrefix j) k ≤
      2 * Real.exp (2 * β * ρ ^ 2) / (N : ℝ) := by
  exact maskedWeight_le_two_exp_div_length B q x (causalVisiblePrefix j)
    k hk hne N hN (causalVisiblePrefix_card_lower j hmid)
    β ρ hβ hρ hB hq hx

/-- Output of one head when only a fixed finite set of keys is visible to the
query. The visible set is fixed while differentiating the state table. -/
def maskedHeadStateOutput (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι) (x : ι → E) : E :=
  ∑ k ∈ visible, maskedWeight B (x j) x visible k • V (x k)

/-- Concrete state map of a causal masked residual-attention layer. -/
def causalMaskedLayerMap {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {N : ℕ} {κ : Type*} [DecidableEq κ]
    (L : CausalMaskedLayerConfig E N κ) (x : Fin N → E) : Fin N → E :=
  fun j => x j + ∑ h ∈ L.heads,
    maskedHeadStateOutput (L.logits h) (L.values h) j
      (causalVisiblePrefix j) x

/-- Run a possibly depth-varying stack of causal masked residual-attention
layers. Index `n` is the state after exactly `n` layers. -/
def causalMaskedNetworkState {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {N : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E N κ)
    (x : Fin N → E) : ℕ → Fin N → E
  | 0 => x
  | n + 1 => causalMaskedLayerMap (layers n)
      (causalMaskedNetworkState layers x n)

@[simp] theorem causalMaskedNetworkState_zero {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {N : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E N κ)
    (x : Fin N → E) : causalMaskedNetworkState layers x 0 = x := by
  simp [causalMaskedNetworkState]

@[simp] theorem causalMaskedNetworkState_succ {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {N : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E N κ) (x : Fin N → E)
    (n : ℕ) :
    causalMaskedNetworkState layers x (n + 1) =
      causalMaskedLayerMap (layers n) (causalMaskedNetworkState layers x n) := by
  simp [causalMaskedNetworkState]

/-- Restriction of a full state table to its visible coordinates. -/
def restrictToVisible (visible : Finset ι) :
    (ι → E) →L[ℝ] ({k // k ∈ visible} → E) :=
  ContinuousLinearMap.pi fun k => ContinuousLinearMap.proj k.1

omit [Fintype ι] [DecidableEq ι] in
@[simp]
theorem restrictToVisible_apply (visible : Finset ι) (x : ι → E)
    (k : {i // i ∈ visible}) : restrictToVisible visible x k = x k.1 := by
  simp [restrictToVisible]

omit [DecidableEq ι] in
theorem restrict_fourPointA (visible : Finset ι)
    (x00 x10 : ι → E) :
    restrictToVisible visible (FourPoint.fourPointA x00 x10) =
      FourPoint.fourPointA (restrictToVisible visible x00)
        (restrictToVisible visible x10) := by
  ext k
  simp [FourPoint.fourPointA]

omit [DecidableEq ι] in
theorem restrict_fourPointB (visible : Finset ι)
    (x00 x01 : ι → E) :
    restrictToVisible visible (FourPoint.fourPointB x00 x01) =
      FourPoint.fourPointB (restrictToVisible visible x00)
        (restrictToVisible visible x01) := by
  ext k
  simp [FourPoint.fourPointB]

omit [DecidableEq ι] in
theorem restrict_fourPointB' (visible : Finset ι)
    (x10 x11 : ι → E) :
    restrictToVisible visible (FourPoint.fourPointB' x10 x11) =
      FourPoint.fourPointB' (restrictToVisible visible x10)
        (restrictToVisible visible x11) := by
  ext k
  simp [FourPoint.fourPointB']

omit [DecidableEq ι] in
theorem restrict_fourPointR (visible : Finset ι)
    (x00 x10 x01 x11 : ι → E) :
    restrictToVisible visible (FourPoint.fourPointR x00 x10 x01 x11) =
      FourPoint.fourPointR (restrictToVisible visible x00)
        (restrictToVisible visible x10) (restrictToVisible visible x01)
        (restrictToVisible visible x11) := by
  ext k
  simp [FourPoint.fourPointR, FourPoint.upperIncrement]

omit [DecidableEq ι] in
theorem restrict_fourPointY (visible : Finset ι)
    (x01 x11 : ι → E) (u : ℝ) :
    restrictToVisible visible (FourPoint.fourPointY x01 x11 u) =
      FourPoint.fourPointY (restrictToVisible visible x01)
        (restrictToVisible visible x11) u := by
  ext k
  simp [FourPoint.fourPointY, FourPoint.upperPath]

omit [DecidableEq ι] in
theorem restrict_fourPointW (visible : Finset ι)
    (x00 x10 x01 x11 : ι → E) (u t : ℝ) :
    restrictToVisible visible (FourPoint.fourPointW x00 x10 x01 x11 u t) =
      FourPoint.fourPointW (restrictToVisible visible x00)
        (restrictToVisible visible x10) (restrictToVisible visible x01)
        (restrictToVisible visible x11) u t := by
  ext k
  simp [FourPoint.fourPointW, FourPoint.betweenPaths,
    FourPoint.lowerPath, FourPoint.upperPath]

/-- Build the four-point envelopes on the causal prefix subtype from bounds on
the full decoder state tables. Groups are intersected with the visible prefix;
their sizes can only decrease, and the small-weight hypothesis is scaled by
the prefix cardinality, which is at least half the sequence length. -/
theorem causal_fourPointGroupEnvelopes_of_corner_bounds
    [CompleteSpace E] {N : ℕ} (hN : 0 < N) (j : Fin N)
    (hmid : (N : ℝ) / 2 ≤ (j.val : ℝ) + 1)
    (B : BilinearLogit (E := E))
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N))
    (ρ P O Q Q' abar β : ℝ)
    (hρ : 0 ≤ ρ) (hβ : 0 ≤ β) (hB : ‖B‖ ≤ β)
    (hAlpha : 2 * Real.exp (2 * β * ρ ^ 2) / (N : ℝ) ≤ abar)
    (hST : Disjoint S T)
    (h00 : ∀ k, ‖x00 k‖ ≤ ρ) (h10 : ∀ k, ‖x10 k‖ ≤ ρ)
    (h01 : ∀ k, ‖x01 k‖ ≤ ρ) (h11 : ∀ k, ‖x11 k‖ ≤ ρ)
    (hrGroup : ∀ k ∈ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q')
    (hrOutside : ∀ k ∉ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q)
    (haGroup : ∀ k ∈ S, ‖FourPoint.fourPointA x00 x10 k‖ ≤ O)
    (haOutside : ∀ k ∉ S, ‖FourPoint.fourPointA x00 x10 k‖ ≤ P)
    (hbGroup : ∀ k ∈ T, ‖FourPoint.fourPointB x00 x01 k‖ ≤ O)
    (hbOutside : ∀ k ∉ T, ‖FourPoint.fourPointB x00 x01 k‖ ≤ P)
    (hb'Group : ∀ k ∈ T, ‖FourPoint.fourPointB' x10 x11 k‖ ≤ O)
    (hb'Outside : ∀ k ∉ T, ‖FourPoint.fourPointB' x10 x11 k‖ ≤ P) :
    FourPointGroupEnvelopes B
      (⟨j, self_mem_causalVisiblePrefix j⟩ :
        {k // k ∈ causalVisiblePrefix j})
      (restrictToVisible (causalVisiblePrefix j) x00)
      (restrictToVisible (causalVisiblePrefix j) x10)
      (restrictToVisible (causalVisiblePrefix j) x01)
      (restrictToVisible (causalVisiblePrefix j) x11)
      (restrictGroupToVisible (causalVisiblePrefix j) S)
      (restrictGroupToVisible (causalVisiblePrefix j) T)
      ρ P O Q Q' abar ∧
    Disjoint (restrictGroupToVisible (causalVisiblePrefix j) S)
      (restrictGroupToVisible (causalVisiblePrefix j) T) ∧
    (restrictGroupToVisible (causalVisiblePrefix j) S).card ≤ S.card ∧
    (restrictGroupToVisible (causalVisiblePrefix j) T).card ≤ T.card := by
  classical
  let visible := causalVisiblePrefix j
  have hcard : (N : ℝ) / 2 ≤ (Fintype.card {k // k ∈ visible} : ℝ) := by
    rw [Fintype.card_coe]
    exact causalVisiblePrefix_card_lower j hmid
  have hNpos : 0 < (N : ℝ) := Nat.cast_pos.mpr hN
  have hcardpos : 0 < (Fintype.card {k // k ∈ visible} : ℝ) := by
    exact lt_of_lt_of_le (by positivity) hcard
  have hAlphaSubtype :
      Real.exp (2 * β * ρ ^ 2) / (Fintype.card {k // k ∈ visible} : ℝ) ≤ abar := by
    calc
      Real.exp (2 * β * ρ ^ 2) / (Fintype.card {k // k ∈ visible} : ℝ) ≤
          2 * Real.exp (2 * β * ρ ^ 2) / (N : ℝ) := by
        rw [div_le_div_iff₀ hcardpos hNpos]
        have hNle : (N : ℝ) ≤ 2 * (Fintype.card {k // k ∈ visible} : ℝ) := by
          linarith
        have hm := mul_le_mul_of_nonneg_left hNle
          (le_of_lt (Real.exp_pos (2 * β * ρ ^ 2)))
        nlinarith [hm]
      _ ≤ abar := hAlpha
  have hdata := fourPointGroupEnvelopes_of_corner_bounds B
    (⟨j, self_mem_causalVisiblePrefix j⟩ : {k // k ∈ visible})
    (restrictToVisible visible x00) (restrictToVisible visible x10)
    (restrictToVisible visible x01) (restrictToVisible visible x11)
    (restrictGroupToVisible visible S) (restrictGroupToVisible visible T)
    ρ P O Q Q' abar β hρ hβ hB hAlphaSubtype
    (fun k => h00 k.1) (fun k => h10 k.1)
    (fun k => h01 k.1) (fun k => h11 k.1)
    (by
      intro k hk
      have hk' : k.1 ∈ S ∪ T := by
        simpa [mem_restrictGroupToVisible] using hk
      have hR := congrArg (fun f => f k) (restrict_fourPointR visible x00 x10 x01 x11)
      rw [← hR]
      simp only [restrictToVisible_apply]
      exact hrGroup k.1 hk')
    (by
      intro k hk
      have hk' : k.1 ∉ S ∪ T := by
        simpa [mem_restrictGroupToVisible] using hk
      have hR := congrArg (fun f => f k) (restrict_fourPointR visible x00 x10 x01 x11)
      rw [← hR]
      simp only [restrictToVisible_apply]
      exact hrOutside k.1 hk')
    (by
      intro k hk
      have hk' : k.1 ∈ S := (mem_restrictGroupToVisible visible S k).1 hk
      have hA := congrArg (fun f => f k) (restrict_fourPointA visible x00 x10)
      rw [← hA]
      simp only [restrictToVisible_apply]
      exact haGroup k.1 hk')
    (by
      intro k hk
      have hk' : k.1 ∉ S := by
        intro hkS
        exact hk ((mem_restrictGroupToVisible visible S k).2 hkS)
      have hA := congrArg (fun f => f k) (restrict_fourPointA visible x00 x10)
      rw [← hA]
      simp only [restrictToVisible_apply]
      exact haOutside k.1 hk')
    (by
      intro k hk
      have hk' : k.1 ∈ T := (mem_restrictGroupToVisible visible T k).1 hk
      have hB' := congrArg (fun f => f k) (restrict_fourPointB visible x00 x01)
      rw [← hB']
      simp only [restrictToVisible_apply]
      exact hbGroup k.1 hk')
    (by
      intro k hk
      have hk' : k.1 ∉ T := by
        intro hkT
        exact hk ((mem_restrictGroupToVisible visible T k).2 hkT)
      have hB' := congrArg (fun f => f k) (restrict_fourPointB visible x00 x01)
      rw [← hB']
      simp only [restrictToVisible_apply]
      exact hbOutside k.1 hk')
    (by
      intro k hk
      have hk' : k.1 ∈ T := (mem_restrictGroupToVisible visible T k).1 hk
      have hB' := congrArg (fun f => f k) (restrict_fourPointB' visible x10 x11)
      rw [← hB']
      simp only [restrictToVisible_apply]
      exact hb'Group k.1 hk')
    (by
      intro k hk
      have hk' : k.1 ∉ T := by
        intro hkT
        exact hk ((mem_restrictGroupToVisible visible T k).2 hkT)
      have hB' := congrArg (fun f => f k) (restrict_fourPointB' visible x10 x11)
      rw [← hB']
      simp only [restrictToVisible_apply]
      exact hb'Outside k.1 hk')
  refine ⟨?_, ?_, ?_, ?_⟩
  · simpa [visible] using hdata
  · exact restrictGroupToVisible_disjoint visible S T hST
  · exact restrictGroupToVisible_card_le visible S
  · exact restrictGroupToVisible_card_le visible T

/-- Produce all per-head envelopes required by a causal layer transition from
uniform corner, directional, mixed-difference, and weight bounds. The groups
are intersected with the query prefix by the underlying constructor. -/
theorem causalMaskedLayer_fourPointEnvelopes_of_bounds
    [CompleteSpace E] {N : ℕ} (hN : 0 < N) (j : Fin N)
    (hmid : (N : ℝ) / 2 ≤ (j.val : ℝ) + 1)
    {κ : Type*} [DecidableEq κ]
    (L : CausalMaskedLayerConfig E N κ)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N))
    (ρ P O Q Q' abar β : ℝ)
    (hρ : 0 ≤ ρ) (hβ : 0 ≤ β)
    (hAlpha : 2 * Real.exp (2 * β * ρ ^ 2) / (N : ℝ) ≤ abar)
    (hST : Disjoint S T)
    (hB : ∀ h ∈ L.heads, ‖L.logits h‖ ≤ β)
    (h00 : ∀ k, ‖x00 k‖ ≤ ρ) (h10 : ∀ k, ‖x10 k‖ ≤ ρ)
    (h01 : ∀ k, ‖x01 k‖ ≤ ρ) (h11 : ∀ k, ‖x11 k‖ ≤ ρ)
    (hrGroup : ∀ k ∈ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q')
    (hrOutside : ∀ k ∉ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q)
    (haGroup : ∀ k ∈ S, ‖FourPoint.fourPointA x00 x10 k‖ ≤ O)
    (haOutside : ∀ k ∉ S, ‖FourPoint.fourPointA x00 x10 k‖ ≤ P)
    (hbGroup : ∀ k ∈ T, ‖FourPoint.fourPointB x00 x01 k‖ ≤ O)
    (hbOutside : ∀ k ∉ T, ‖FourPoint.fourPointB x00 x01 k‖ ≤ P)
    (hb'Group : ∀ k ∈ T, ‖FourPoint.fourPointB' x10 x11 k‖ ≤ O)
    (hb'Outside : ∀ k ∉ T,
      ‖FourPoint.fourPointB' x10 x11 k‖ ≤ P) :
    ∀ h ∈ L.heads,
      FourPointGroupEnvelopes (L.logits h)
        (⟨j, self_mem_causalVisiblePrefix j⟩ :
          {k // k ∈ causalVisiblePrefix j})
        (restrictToVisible (causalVisiblePrefix j) x00)
        (restrictToVisible (causalVisiblePrefix j) x10)
        (restrictToVisible (causalVisiblePrefix j) x01)
        (restrictToVisible (causalVisiblePrefix j) x11)
        (restrictGroupToVisible (causalVisiblePrefix j) S)
        (restrictGroupToVisible (causalVisiblePrefix j) T)
        ρ P O Q Q' abar := by
  intro h hh
  exact (causal_fourPointGroupEnvelopes_of_corner_bounds hN j hmid
    (L.logits h) x00 x10 x01 x11 S T ρ P O Q Q' abar β hρ hβ
    (hB h hh) hAlpha hST h00 h10 h01 h11
    hrGroup hrOutside haGroup haOutside hbGroup hbOutside hb'Group
    hb'Outside).1

/-- The masked head represented as an ordinary head on the subtype of visible
keys. The query coordinate is required to be visible, as in causal self-
attention. This representation lets us reuse the fixed-set derivative API. -/
def maskedHeadStateOutput_restricted (visible : Finset ι)
    [Nonempty {k // k ∈ visible}]
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (j : ι) (hj : j ∈ visible) (x : ι → E) : E :=
  head_state_output B V ⟨j, hj⟩ (restrictToVisible visible x)

omit [Fintype ι] [DecidableEq ι] in
/-- Restricting the ordinary partition to a subtype gives the masked
partition on the corresponding finite set. -/
theorem partition_restrict_eq_maskedPartition
    (B : BilinearLogit (E := E)) (q : E) (x : ι → E)
    (visible : Finset ι) :
    partition B q (fun k : {i // i ∈ visible} => x k) =
      maskedPartition B q x visible := by
  classical
  unfold partition maskedPartition
  symm
  exact Finset.sum_subtype visible (fun _ => Iff.rfl)
    (fun k => Real.exp ((B q) (x k)))

omit [Fintype ι] in
/-- At a visible key, the ordinary subtype weight is exactly the masked
weight on the original index type. -/
theorem weight_restrict_eq_maskedWeight
    (B : BilinearLogit (E := E)) (q : E) (x : ι → E)
    (visible : Finset ι) (k : ι) (hk : k ∈ visible) :
    weight B q (fun m : {i // i ∈ visible} => x m) ⟨k, hk⟩ =
      maskedWeight B q x visible k := by
  rw [weight, partition_restrict_eq_maskedPartition]
  rw [maskedWeight, ite_eq_left hk]

omit [Fintype ι] in
/-- The direct masked sum and the subtype representation define the same
head output whenever the query position itself is visible. -/
theorem maskedHeadStateOutput_eq_restricted
    [CompleteSpace E] (visible : Finset ι) [Nonempty {k // k ∈ visible}]
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (j : ι) (hj : j ∈ visible) (x : ι → E) :
    maskedHeadStateOutput B V j visible x =
      maskedHeadStateOutput_restricted visible B V j hj x := by
  classical
  rw [maskedHeadStateOutput, maskedHeadStateOutput_restricted,
    head_state_output_eq_output, output]
  calc
    _ = ∑ k : {i // i ∈ visible},
        maskedWeight B (x j) x visible k • V (x k) :=
          Finset.sum_subtype visible (fun _ => Iff.rfl)
            (fun k => maskedWeight B (x j) x visible k • V (x k))
    _ = _ := by
      apply Finset.sum_congr rfl
      intro k hk
      have hwt := weight_restrict_eq_maskedWeight B (x j) x visible k.1 k.2
      simpa [restrictToVisible] using
        congrArg (fun w : ℝ => w • V (x k.1)) hwt.symm

omit [Fintype ι] in
/-- A masked head output stays within the value radius, just like an ordinary
softmax average. -/
theorem maskedHeadStateOutput_norm_le
    [CompleteSpace E]
    (visible : Finset ι) [Nonempty {k // k ∈ visible}]
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (j : ι) (hj : j ∈ visible) (x : ι → E) (R ρ : ℝ)
    (hR : 0 ≤ R) (hρ : 0 ≤ ρ) (hV : ‖V‖ ≤ R)
    (hx : ∀ k ∈ visible, ‖x k‖ ≤ ρ) :
    ‖maskedHeadStateOutput B V j visible x‖ ≤ R * ρ := by
  rw [maskedHeadStateOutput_eq_restricted visible B V j hj x]
  unfold maskedHeadStateOutput_restricted
  rw [head_state_output_eq_output]
  exact output_norm_le (E := E) (ι := {k // k ∈ visible}) B V
    (x j) (restrictToVisible visible x)
    R ρ hR hρ hV (by
      intro k
      exact hx k.1 k.2)

/-- One causal residual-attention layer expands a uniform state radius by at
most one `R ρ` contribution per head. -/
theorem causalMaskedLayerMap_norm_le {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {N : ℕ} {κ : Type*} [DecidableEq κ]
    (L : CausalMaskedLayerConfig E N κ) (x : Fin N → E)
    (R ρ : ℝ) (hR : 0 ≤ R) (hρ : 0 ≤ ρ)
    (hV : ∀ h ∈ L.heads, ‖L.values h‖ ≤ R)
    (hx : ∀ k, ‖x k‖ ≤ ρ) (j : Fin N) :
    ‖causalMaskedLayerMap L x j‖ ≤
      ρ + (L.heads.card : ℝ) * (R * ρ) := by
  have hHeads : ∀ h ∈ L.heads,
      ‖maskedHeadStateOutput (L.logits h) (L.values h) j
        (causalVisiblePrefix j) x‖ ≤ R * ρ := by
    intro h hh
    exact maskedHeadStateOutput_norm_le (causalVisiblePrefix j)
      (L.logits h) (L.values h) j (self_mem_causalVisiblePrefix j) x
      R ρ hR hρ (hV h hh) (fun k hk => hx k)
  calc
    ‖causalMaskedLayerMap L x j‖ ≤ ‖x j‖ +
        ‖∑ h ∈ L.heads,
          maskedHeadStateOutput (L.logits h) (L.values h) j
            (causalVisiblePrefix j) x‖ := norm_add_le _ _
    _ ≤ ρ + ∑ h ∈ L.heads,
          ‖maskedHeadStateOutput (L.logits h) (L.values h) j
            (causalVisiblePrefix j) x‖ := by
      exact add_le_add (hx j) (norm_sum_le _ _)
    _ ≤ ρ + (L.heads.card : ℝ) * (R * ρ) := by
      apply add_le_add le_rfl
      calc
        _ ≤ ∑ h ∈ L.heads, R * ρ :=
          Finset.sum_le_sum fun h hh => hHeads h hh
        _ = (L.heads.card : ℝ) * (R * ρ) := by simp

/-- If each layer has value-operator norm at most `R n`, the recursive radius
bound controls every state in the explicitly iterated causal network. -/
theorem causalMaskedNetworkState_radius_bound {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {N : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E N κ)
    (x : Fin N → E) (radius R : ℕ → ℝ)
    (hR : ∀ n, 0 ≤ R n)
    (hV : ∀ n h, h ∈ (layers n).heads →
      ‖(layers n).values h‖ ≤ R n)
    (hradius : ∀ n, radius (n + 1) = radius n +
      ((layers n).heads.card : ℝ) * (R n * radius n))
    (hrho : ∀ n, 0 ≤ radius n)
    (hx : ∀ k, ‖x k‖ ≤ radius 0) :
    ∀ n k, ‖causalMaskedNetworkState layers x n k‖ ≤ radius n := by
  intro n
  induction n with
  | zero =>
      intro k
      simpa [causalMaskedNetworkState] using hx k
  | succ n ih =>
      intro k
      rw [causalMaskedNetworkState_succ]
      calc
        ‖causalMaskedLayerMap (layers n)
            (causalMaskedNetworkState layers x n) k‖ ≤
          radius n + ((layers n).heads.card : ℝ) * (R n * radius n) :=
            causalMaskedLayerMap_norm_le (layers n)
              (causalMaskedNetworkState layers x n) (R n) (radius n)
              (hR n) (hrho n) (hV n) (ih) k
        _ = radius (n + 1) := (hradius n).symm

omit [Fintype ι] in
/-- A fixed-visible masked head depends only on the query and key states in
the visible set. -/
theorem maskedHeadStateOutput_congr_visible
    [CompleteSpace E] (visible : Finset ι) [Nonempty {k // k ∈ visible}]
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (j : ι) (hj : j ∈ visible) (x y : ι → E)
    (hxy : ∀ k ∈ visible, x k = y k) :
    maskedHeadStateOutput B V j visible x =
      maskedHeadStateOutput B V j visible y := by
  rw [maskedHeadStateOutput_eq_restricted visible B V j hj x,
    maskedHeadStateOutput_eq_restricted visible B V j hj y]
  have hrestrict : restrictToVisible visible x = restrictToVisible visible y := by
    ext k
    exact hxy k.1 k.2
  unfold maskedHeadStateOutput_restricted
  rw [hrestrict]

/-- For causal prefix attention, changing only positions strictly after `j`
cannot affect the output at `j`. -/
theorem causalMaskedHeadStateOutput_congr
    [CompleteSpace E] {N : ℕ} (j : Fin N)
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x y : Fin N → E) (hxy : ∀ k ≤ j, x k = y k) :
    maskedHeadStateOutput B V j (causalVisiblePrefix j) x =
      maskedHeadStateOutput B V j (causalVisiblePrefix j) y := by
  apply maskedHeadStateOutput_congr_visible
    (causalVisiblePrefix j) B V j (self_mem_causalVisiblePrefix j) x y
  intro k hk
  exact hxy k (by simpa using hk)

/-- A causal masked residual layer preserves exact agreement on a query's
visible prefix, so its four-point mixed difference vanishes there. -/
theorem causalMaskedLayerMap_fourPoint_eq_zero_of_prefix_eq
    [CompleteSpace E] {N : ℕ} {κ : Type*} [DecidableEq κ]
    (L : CausalMaskedLayerConfig E N κ) (j : Fin N)
    (x00 x10 x01 x11 : Fin N → E)
    (h10 : ∀ k ≤ j, x10 k = x00 k)
    (h01 : ∀ k ≤ j, x01 k = x00 k)
    (h11 : ∀ k ≤ j, x11 k = x00 k) :
    FourPoint.mixedDiff (fun x => causalMaskedLayerMap L x j)
      x00 x10 x01 x11 = 0 := by
  have hF10 : causalMaskedLayerMap L x10 j = causalMaskedLayerMap L x00 j := by
    dsimp [causalMaskedLayerMap]
    rw [h10 j (le_refl j)]
    congr 1
    apply Finset.sum_congr rfl
    intro h hh
    exact causalMaskedHeadStateOutput_congr j (L.logits h) (L.values h)
      x10 x00 h10
  have hF01 : causalMaskedLayerMap L x01 j = causalMaskedLayerMap L x00 j := by
    dsimp [causalMaskedLayerMap]
    rw [h01 j (le_refl j)]
    congr 1
    apply Finset.sum_congr rfl
    intro h hh
    exact causalMaskedHeadStateOutput_congr j (L.logits h) (L.values h)
      x01 x00 h01
  have hF11 : causalMaskedLayerMap L x11 j = causalMaskedLayerMap L x00 j := by
    dsimp [causalMaskedLayerMap]
    rw [h11 j (le_refl j)]
    congr 1
    apply Finset.sum_congr rfl
    intro h hh
    exact causalMaskedHeadStateOutput_congr j (L.logits h) (L.values h)
      x11 x00 h11
  rw [FourPoint.mixedDiff, hF10, hF01, hF11]
  abel

/-- A causal residual layer depends at query `j` only on the input prefix
through `j`. -/
theorem causalMaskedLayerMap_congr_prefix
    [CompleteSpace E] {N : ℕ} {κ : Type*} [DecidableEq κ]
    (L : CausalMaskedLayerConfig E N κ) (j : Fin N)
    (x y : Fin N → E) (hxy : ∀ k ≤ j, x k = y k) :
    causalMaskedLayerMap L x j = causalMaskedLayerMap L y j := by
  dsimp [causalMaskedLayerMap]
  rw [hxy j (le_refl j)]
  congr 1
  apply Finset.sum_congr rfl
  intro h hh
  exact causalMaskedHeadStateOutput_congr j (L.logits h) (L.values h)
    x y hxy

/-- Prefix equality is preserved through every layer of an iterated causal
network. -/
theorem causalMaskedNetworkState_congr_prefix
    [CompleteSpace E] {N : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E N κ)
    (x y : Fin N → E) (j : Fin N)
    (hxy : ∀ k ≤ j, x k = y k) (n : ℕ) :
    ∀ k ≤ j,
      causalMaskedNetworkState layers x n k =
        causalMaskedNetworkState layers y n k := by
  induction n with
  | zero =>
      simpa [causalMaskedNetworkState] using hxy
  | succ n ih =>
      intro k hkj
      rw [causalMaskedNetworkState_succ, causalMaskedNetworkState_succ]
      apply causalMaskedLayerMap_congr_prefix
      intro m hmk
      exact ih m (le_trans hmk hkj)

/-- If the four initial inputs agree before the latter half of the sequence,
their network trajectories retain the exact early-prefix agreement needed by
the scalar layer transition. -/
theorem causalMaskedNetworkState_fourPoint_early_agreement
    [CompleteSpace E] {N : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E N κ)
    (x00 x10 x01 x11 : Fin N → E)
    (hInitial : ∀ k : Fin N, (k.val : ℝ) + 1 < (N : ℝ) / 2 →
      x10 k = x00 k ∧ x01 k = x00 k ∧ x11 k = x00 k)
    (n : ℕ) :
    ∀ j : Fin N, (j.val : ℝ) + 1 < (N : ℝ) / 2 →
      (∀ k ≤ j,
        causalMaskedNetworkState layers x10 n k =
          causalMaskedNetworkState layers x00 n k) ∧
      (∀ k ≤ j,
        causalMaskedNetworkState layers x01 n k =
          causalMaskedNetworkState layers x00 n k) ∧
      (∀ k ≤ j,
        causalMaskedNetworkState layers x11 n k =
          causalMaskedNetworkState layers x00 n k) := by
  intro j hj
  have hInitialPrefix : ∀ m ≤ j,
      x10 m = x00 m ∧ x01 m = x00 m ∧ x11 m = x00 m := by
    intro m hm
    have hmNat : m.val ≤ j.val := by omega
    have hmReal : (m.val : ℝ) + 1 ≤ (j.val : ℝ) + 1 := by
      exact_mod_cast Nat.succ_le_succ hmNat
    exact hInitial m (lt_of_le_of_lt hmReal hj)
  refine ⟨?_, ?_, ?_⟩
  · intro k hkj
    exact (causalMaskedNetworkState_congr_prefix layers x10 x00 j
      (fun m hm => (hInitialPrefix m hm).1) n k hkj)
  · intro k hkj
    exact causalMaskedNetworkState_congr_prefix layers x01 x00 j
      (fun m hm => (hInitialPrefix m hm).2.1) n k hkj
  · intro k hkj
    exact causalMaskedNetworkState_congr_prefix layers x11 x00 j
      (fun m hm => (hInitialPrefix m hm).2.2) n k hkj

/-- Finite positional envelope over the positions satisfying `p`. Positions
outside the selected set contribute zero, so the definition also covers an
empty selected set without an artificial nonemptiness assumption. -/
@[expose] noncomputable def causalPositionEnvelope {E : Type*}
    [NormedAddCommGroup E] {N : ℕ}
    (p : Fin N → Prop) [DecidablePred p] (f : Fin N → E) : ℝ :=
  Finset.univ.fold max 0 (fun j => if p j then ‖f j‖ else 0)

/-- Every selected position is bounded by its finite positional envelope. -/
theorem le_causalPositionEnvelope {E : Type*}
    [NormedAddCommGroup E] {N : ℕ}
    (p : Fin N → Prop) [DecidablePred p] (f : Fin N → E)
    (j : Fin N) (hj : p j) :
    ‖f j‖ ≤ causalPositionEnvelope p f := by
  classical
  unfold causalPositionEnvelope
  rw [Finset.le_fold_max]
  right
  exact ⟨j, by simp, by simp [hj]⟩

/-- A pointwise estimate on the selected positions bounds the corresponding
finite positional envelope. -/
theorem causalPositionEnvelope_le {E : Type*}
    [NormedAddCommGroup E] {N : ℕ}
    (p : Fin N → Prop) [DecidablePred p] (f : Fin N → E)
    (C : ℝ) (hC : 0 ≤ C)
    (hf : ∀ j, p j → ‖f j‖ ≤ C) :
    causalPositionEnvelope p f ≤ C := by
  classical
  unfold causalPositionEnvelope
  rw [Finset.fold_max_le]
  refine ⟨hC, ?_⟩
  intro j hj
  by_cases hp : p j
  · simpa [hp] using hf j hp
  · simpa [hp] using hC

theorem causalPositionEnvelope_nonneg {E : Type*}
    [NormedAddCommGroup E] {N : ℕ}
    (p : Fin N → Prop) [DecidablePred p] (f : Fin N → E) :
    0 ≤ causalPositionEnvelope p f := by
  classical
  unfold causalPositionEnvelope
  rw [Finset.le_fold_max]
  exact Or.inl le_rfl

/-- Actual first-difference envelope at depth `n`: the maximum over the four
directional differences, with positions in the corresponding update group
zeroed out. -/
@[expose] noncomputable def causalFourPointP {E : Type*}
    [NormedAddCommGroup E] {N : ℕ}
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E) : ℝ :=
  max
    (max
      (causalPositionEnvelope (fun j => j ∉ S)
        (FourPoint.fourPointA x00 x10))
      (causalPositionEnvelope (fun j => j ∉ S)
        (FourPoint.fourPointA x01 x11)))
    (max
      (causalPositionEnvelope (fun j => j ∉ T)
        (FourPoint.fourPointB x00 x01))
      (causalPositionEnvelope (fun j => j ∉ T)
        (FourPoint.fourPointB' x10 x11)))

/-- Actual mixed-difference envelope outside the union of update groups. -/
@[expose] noncomputable def causalFourPointQ {E : Type*}
    [NormedAddCommGroup E] {N : ℕ}
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E) : ℝ :=
  causalPositionEnvelope (fun j => j ∉ S ∪ T)
    (FourPoint.fourPointR x00 x10 x01 x11)

/-- Actual mixed-difference envelope on the union of update groups. -/
@[expose] noncomputable def causalFourPointQ' {E : Type*}
    [NormedAddCommGroup E] {N : ℕ}
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E) : ℝ :=
  causalPositionEnvelope (fun j => j ∈ S ∪ T)
    (FourPoint.fourPointR x00 x10 x01 x11)

/-- All scalar envelopes are nonnegative by construction. -/
theorem causalFourPointScalars_nonneg {E : Type*}
    [NormedAddCommGroup E] {N : ℕ}
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E) :
    0 ≤ causalFourPointP S T x00 x10 x01 x11 ∧
    0 ≤ causalFourPointQ S T x00 x10 x01 x11 ∧
    0 ≤ causalFourPointQ' S T x00 x10 x01 x11 := by
  unfold causalFourPointP causalFourPointQ causalFourPointQ'
  refine ⟨le_max_of_le_left ?_, ?_, ?_⟩
  · exact le_max_of_le_left
      (causalPositionEnvelope_nonneg _ _)
  · exact causalPositionEnvelope_nonneg _ _
  · exact causalPositionEnvelope_nonneg _ _

/-- The finite scalar envelopes dominate exactly the positional quantities
tracked in the propagation argument. -/
theorem causalFourPointScalars_bound_positions {E : Type*}
    [NormedAddCommGroup E] {N : ℕ}
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E) :
    (∀ j, j ∉ S →
      ‖FourPoint.fourPointA x00 x10 j‖ ≤
        causalFourPointP S T x00 x10 x01 x11) ∧
    (∀ j, j ∉ S →
      ‖FourPoint.fourPointA x01 x11 j‖ ≤
        causalFourPointP S T x00 x10 x01 x11) ∧
    (∀ j, j ∉ T →
      ‖FourPoint.fourPointB x00 x01 j‖ ≤
        causalFourPointP S T x00 x10 x01 x11) ∧
    (∀ j, j ∉ T →
      ‖FourPoint.fourPointB' x10 x11 j‖ ≤
        causalFourPointP S T x00 x10 x01 x11) ∧
    (∀ j, j ∉ S ∪ T →
      ‖FourPoint.fourPointR x00 x10 x01 x11 j‖ ≤
        causalFourPointQ S T x00 x10 x01 x11) ∧
    (∀ j, j ∈ S ∪ T →
      ‖FourPoint.fourPointR x00 x10 x01 x11 j‖ ≤
        causalFourPointQ' S T x00 x10 x01 x11) := by
  classical
  unfold causalFourPointP causalFourPointQ causalFourPointQ'
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro j hj
    exact (le_causalPositionEnvelope _ _ j hj).trans
      (le_max_of_le_left (le_max_of_le_left le_rfl))
  · intro j hj
    exact (le_causalPositionEnvelope _ _ j hj).trans
      (le_max_of_le_left (le_max_of_le_right le_rfl))
  · intro j hj
    exact (le_causalPositionEnvelope _ _ j hj).trans
      (le_max_of_le_right (le_max_of_le_left le_rfl))
  · intro j hj
    exact (le_causalPositionEnvelope _ _ j hj).trans
      (le_max_of_le_right (le_max_of_le_right le_rfl))
  · exact fun j hj => le_causalPositionEnvelope _ _ j hj
  · exact fun j hj => le_causalPositionEnvelope _ _ j hj

/-- A radius bound on the four corners gives the paper's `O = 2ρ` bound on
each first-difference direction, including the directions inside the update
groups. -/
theorem causalFourPoint_directions_le_two_radius {E : Type*}
    [NormedAddCommGroup E] {N : ℕ} (ρ : ℝ)
    (x00 x10 x01 x11 : Fin N → E)
    (h00 : ∀ j, ‖x00 j‖ ≤ ρ) (h10 : ∀ j, ‖x10 j‖ ≤ ρ)
    (h01 : ∀ j, ‖x01 j‖ ≤ ρ) (h11 : ∀ j, ‖x11 j‖ ≤ ρ) :
    (∀ j, ‖FourPoint.fourPointA x00 x10 j‖ ≤ 2 * ρ) ∧
    (∀ j, ‖FourPoint.fourPointA x01 x11 j‖ ≤ 2 * ρ) ∧
    (∀ j, ‖FourPoint.fourPointB x00 x01 j‖ ≤ 2 * ρ) ∧
    (∀ j, ‖FourPoint.fourPointB' x10 x11 j‖ ≤ 2 * ρ) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro j
    calc
      ‖FourPoint.fourPointA x00 x10 j‖ = ‖x10 j - x00 j‖ := by
        simp [FourPoint.fourPointA]
      _ ≤ ‖x10 j‖ + ‖x00 j‖ := norm_sub_le _ _
      _ ≤ ρ + ρ := add_le_add (h10 j) (h00 j)
      _ = 2 * ρ := by ring
  · intro j
    calc
      ‖FourPoint.fourPointA x01 x11 j‖ = ‖x11 j - x01 j‖ := by
        simp [FourPoint.fourPointA]
      _ ≤ ‖x11 j‖ + ‖x01 j‖ := norm_sub_le _ _
      _ ≤ ρ + ρ := add_le_add (h11 j) (h01 j)
      _ = 2 * ρ := by ring
  · intro j
    calc
      ‖FourPoint.fourPointB x00 x01 j‖ = ‖x01 j - x00 j‖ := by
        simp [FourPoint.fourPointB]
      _ ≤ ‖x01 j‖ + ‖x00 j‖ := norm_sub_le _ _
      _ ≤ ρ + ρ := add_le_add (h01 j) (h00 j)
      _ = 2 * ρ := by ring
  · intro j
    calc
      ‖FourPoint.fourPointB' x10 x11 j‖ = ‖x11 j - x10 j‖ := by
        simp [FourPoint.fourPointB']
      _ ≤ ‖x11 j‖ + ‖x10 j‖ := norm_sub_le _ _
      _ ≤ ρ + ρ := add_le_add (h11 j) (h10 j)
      _ = 2 * ρ := by ring

/-- Consequently the tracked outside-group first-difference scalar satisfies
`P ≤ O` with the paper's choice `O = 2ρ`. -/
theorem causalFourPointP_le_two_radius {E : Type*}
    [NormedAddCommGroup E] {N : ℕ} (hN : 0 < N) (ρ : ℝ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (h00 : ∀ j, ‖x00 j‖ ≤ ρ) (h10 : ∀ j, ‖x10 j‖ ≤ ρ)
    (h01 : ∀ j, ‖x01 j‖ ≤ ρ) (h11 : ∀ j, ‖x11 j‖ ≤ ρ) :
    causalFourPointP S T x00 x10 x01 x11 ≤ 2 * ρ := by
  classical
  have hd := causalFourPoint_directions_le_two_radius ρ
    x00 x10 x01 x11 h00 h10 h01 h11
  have hρ : 0 ≤ ρ := le_trans (norm_nonneg _) (h00 ⟨0, hN⟩)
  unfold causalFourPointP
  apply max_le
  · apply max_le
    · exact causalPositionEnvelope_le _ _ (2 * ρ) (by positivity) (by
        rcases hd with ⟨hA, hA', hB, hB'⟩
        exact fun j _ => hA j)
    · exact causalPositionEnvelope_le _ _ (2 * ρ) (by positivity) (by
        rcases hd with ⟨hA, hA', hB, hB'⟩
        exact fun j _ => hA' j)
  · apply max_le
    · exact causalPositionEnvelope_le _ _ (2 * ρ) (by positivity) (by
        rcases hd with ⟨hA, hA', hB, hB'⟩
        exact fun j _ => hB j)
    · exact causalPositionEnvelope_le _ _ (2 * ρ) (by positivity) (by
        rcases hd with ⟨hA, hA', hB, hB'⟩
        exact fun j _ => hB' j)

/-- Factorized four-corner input data have zero initial tracked envelopes.
The first input changes only on `S`, the second only on `T`, and the fourth
corner agrees with the corresponding single-change corner off each group. -/
theorem causalFourPoint_initial_scalars_zero {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E] {N : ℕ}
    (S T : Finset (Fin N)) (hST : Disjoint S T)
    (x00 x10 x01 x11 : Fin N → E)
    (h10 : ∀ j ∉ S, x10 j = x00 j)
    (h01 : ∀ j ∉ T, x01 j = x00 j)
    (h11S : ∀ j ∉ S, x11 j = x01 j)
    (h11T : ∀ j ∉ T, x11 j = x10 j) :
    causalFourPointP S T x00 x10 x01 x11 = 0 ∧
    causalFourPointQ S T x00 x10 x01 x11 = 0 ∧
    causalFourPointQ' S T x00 x10 x01 x11 = 0 := by
  classical
  have hA : causalPositionEnvelope (fun j => j ∉ S)
      (FourPoint.fourPointA x00 x10) = 0 := by
    apply le_antisymm
    · apply causalPositionEnvelope_le _ _ 0 le_rfl
      intro j hj
      simp [FourPoint.fourPointA, h10 j hj]
    · exact causalPositionEnvelope_nonneg _ _
  have hA' : causalPositionEnvelope (fun j => j ∉ S)
      (FourPoint.fourPointA x01 x11) = 0 := by
    apply le_antisymm
    · apply causalPositionEnvelope_le _ _ 0 le_rfl
      intro j hj
      simp [FourPoint.fourPointA, h11S j hj]
    · exact causalPositionEnvelope_nonneg _ _
  have hB : causalPositionEnvelope (fun j => j ∉ T)
      (FourPoint.fourPointB x00 x01) = 0 := by
    apply le_antisymm
    · apply causalPositionEnvelope_le _ _ 0 le_rfl
      intro j hj
      simp [FourPoint.fourPointB, h01 j hj]
    · exact causalPositionEnvelope_nonneg _ _
  have hB' : causalPositionEnvelope (fun j => j ∉ T)
      (FourPoint.fourPointB' x10 x11) = 0 := by
    apply le_antisymm
    · apply causalPositionEnvelope_le _ _ 0 le_rfl
      intro j hj
      simp [FourPoint.fourPointB', h11T j hj]
    · exact causalPositionEnvelope_nonneg _ _
  have hR : ∀ j, FourPoint.fourPointR x00 x10 x01 x11 j = 0 := by
    intro j
    rw [FourPoint.fourPointR_eq]
    by_cases hjS : j ∈ S
    · have hjT : j ∉ T := (Finset.disjoint_left.mp hST) hjS
      simp [FourPoint.fourPointB, FourPoint.fourPointB', h01 j hjT,
        h11T j hjT]
    · by_cases hjT : j ∈ T
      · simp [FourPoint.fourPointB, FourPoint.fourPointB', h10 j hjS,
          h11S j hjS]
      · simp [FourPoint.fourPointB, FourPoint.fourPointB', h10 j hjS,
          h01 j hjT, h11S j hjS]
  have hQ : causalPositionEnvelope (fun j => j ∉ S ∪ T)
      (FourPoint.fourPointR x00 x10 x01 x11) = 0 := by
    apply le_antisymm
    · apply causalPositionEnvelope_le _ _ 0 le_rfl
      intro j hj
      simp [hR j]
    · exact causalPositionEnvelope_nonneg _ _
  have hQ' : causalPositionEnvelope (fun j => j ∈ S ∪ T)
      (FourPoint.fourPointR x00 x10 x01 x11) = 0 := by
    apply le_antisymm
    · apply causalPositionEnvelope_le _ _ 0 le_rfl
      intro j hj
      simp [hR j]
    · exact causalPositionEnvelope_nonneg _ _
  unfold causalFourPointP causalFourPointQ causalFourPointQ'
  simp only [hA, hA', hB, hB', hQ, hQ']
  simp

/-- If all four corners agree on the causal prefix, their mixed difference
at this position is zero. This is the local causal-vanishing statement used
before the first changed position. -/
theorem causalMaskedHeadStateOutput_fourPoint_eq_zero_of_prefix_eq
    [CompleteSpace E] {N : ℕ} (j : Fin N)
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x00 x10 x01 x11 : Fin N → E)
    (h10 : ∀ k ≤ j, x10 k = x00 k)
    (h01 : ∀ k ≤ j, x01 k = x00 k)
    (h11 : ∀ k ≤ j, x11 k = x00 k) :
    FourPoint.mixedDiff
      (maskedHeadStateOutput B V j (causalVisiblePrefix j))
      x00 x10 x01 x11 = 0 := by
  have h10' := causalMaskedHeadStateOutput_congr j B V x10 x00 h10
  have h01' := causalMaskedHeadStateOutput_congr j B V x01 x00 h01
  have h11' := causalMaskedHeadStateOutput_congr j B V x11 x00 h11
  simp [FourPoint.mixedDiff, h10', h01', h11']

/-- A masked weight with a fixed visible set is smooth as a function of the
state table, provided that set is nonempty. -/
theorem masked_head_state_weight_contDiff
    [CompleteSpace E] (B : BilinearLogit (E := E)) (j k : ι)
    (visible : Finset ι) (hne : visible.Nonempty) (hk : k ∈ visible) :
    ContDiff ℝ ⊤ (fun x : ι → E => maskedWeight B (x j) x visible k) := by
  classical
  have hnum : ContDiff ℝ ⊤
      (fun x : ι → E => Real.exp ((B (x j)) (x k))) := by fun_prop
  have hden : ContDiff ℝ ⊤
      (fun x : ι → E => maskedPartition B (x j) x visible) := by
    unfold maskedPartition
    fun_prop
  change ContDiff ℝ ⊤ (fun x : ι → E =>
    if k ∈ visible then
      Real.exp ((B (x j)) (x k)) / maskedPartition B (x j) x visible else 0)
  simp only [ite_eq_left hk]
  exact hnum.div hden (fun x => ne_of_gt (maskedPartition_pos B (x j) x visible hne))

/-- A masked attention head is smooth in all states for each fixed nonempty
visible set. -/
theorem masked_head_state_output_contDiff
    [CompleteSpace E] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι)
    (hne : visible.Nonempty) :
    ContDiff ℝ ⊤ (maskedHeadStateOutput B V j visible) := by
  classical
  unfold maskedHeadStateOutput
  have hw : ∀ k ∈ visible,
      ContDiff ℝ ⊤ (fun x : ι → E => maskedWeight B (x j) x visible k) := by
    intro k hk
    exact masked_head_state_weight_contDiff B j k visible hne hk
  fun_prop

omit [DecidableEq ι] in
/-- The subtype representation of a masked head is smooth, by composing the
ordinary smooth head with coordinate restriction. -/
theorem masked_head_state_output_restricted_contDiff
    [CompleteSpace E] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι)
    (hj : j ∈ visible) [Nonempty {k // k ∈ visible}] :
    ContDiff ℝ ⊤ (maskedHeadStateOutput_restricted visible B V j hj) := by
  unfold maskedHeadStateOutput_restricted
  exact (head_state_output_contDiff (E := E)
    (ι := {k // k ∈ visible}) B V ⟨j, hj⟩).comp_continuousLinearMap
      (g := restrictToVisible visible)

-- The proof needs a local Fintype for the Pi normed space, derived from
-- mathematical finiteness of the index type.
omit [Fintype ι] [DecidableEq ι] in
set_option linter.style.haveILetI false in
/-- Directional derivative of the restricted masked head is the usual full
head gradient action on the visible subtype, applied to the restricted
direction. This is the first derivative transfer needed for masked (G). -/
theorem masked_head_state_output_restricted_fderiv
    [CompleteSpace E] [Finite ι] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι)
    (hj : j ∈ visible) [Nonempty {k // k ∈ visible}]
    (x a : ι → E) [DecidableEq {k // k ∈ visible}] :
    fderiv ℝ (maskedHeadStateOutput_restricted visible B V j hj) x a =
      head_gradient_action B V (restrictToVisible visible x)
        (restrictToVisible visible a) ⟨j, hj⟩ := by
  classical
  letI : Fintype ι := Fintype.ofFinite ι
  let L : (ι → E) →L[ℝ] ({k // k ∈ visible} → E) :=
    restrictToVisible visible
  let G := head_state_output B V (⟨j, hj⟩ : {k // k ∈ visible})
  have hGcont : ContDiff ℝ ⊤ G :=
    head_state_output_contDiff (E := E) (ι := {k // k ∈ visible})
      B V ⟨j, hj⟩
  have hG : DifferentiableAt ℝ G (L x) :=
    (hGcont.contDiffAt (x := L x)).differentiableAt (by simp)
  have hL : DifferentiableAt ℝ (fun z => L z) x := L.differentiableAt
  have hLder : fderiv ℝ (fun z => L z) x = L := L.hasFDerivAt.fderiv
  change fderiv ℝ (G ∘ fun z => L z) x a = _
  rw [fderiv_comp x hG hL, hLder]
  change fderiv ℝ (head_state_output B V ⟨j, hj⟩)
    (L x) (L a) = _
  exact head_state_output_fderiv_apply_eq_gradient_action
    B V (L x) (L a) ⟨j, hj⟩

omit [DecidableEq ι] in
/-- First-difference estimate for one ordinary head under a group envelope.
It is the first-order counterpart of the mixed-difference bounds: if the query
is outside `S`, the large state changes are confined to `S`, and the weights
on `S` are at most `abar` along the segment, the output change is bounded by
`K' (P + μ abar O)`. -/
theorem head_state_output_first_difference_group_bound
    [CompleteSpace E] [Nonempty ι] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (x0 x1 : ι → E) (S : Finset ι) (μ : ℕ)
    (R β ρ P O abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hbar : 0 ≤ abar)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hSsize : S.card ≤ μ) (hj : j ∉ S)
    (hx0 : ∀ k, ‖x0 k‖ ≤ ρ) (hx1 : ∀ k, ‖x1 k‖ ≤ ρ)
    (hgroup : ∀ k ∈ S, ‖x1 k - x0 k‖ ≤ O)
    (houtside : ∀ k ∉ S, ‖x1 k - x0 k‖ ≤ P)
    (hweight : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ k ∈ S,
      weight B (FourPoint.lowerPath x0 x1 u j)
        (FourPoint.lowerPath x0 x1 u) k ≤ abar) :
    ‖head_state_output B V j x1 - head_state_output B V j x0‖ ≤
      2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O) := by
  classical
  let d : ι → E := fun k => x1 k - x0 k
  let c : ℝ := 1 + 2 * β * ρ ^ 2
  let Ebound : ℝ := P + (μ : ℝ) * abar * O
  have hcard : (S.card : ℝ) ≤ (μ : ℝ) := by exact_mod_cast hSsize
  have hweightedsum (u : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) :
      (∑ k : ι, weight B (FourPoint.lowerPath x0 x1 u j)
        (FourPoint.lowerPath x0 x1 u) k * ‖d k‖) ≤ Ebound := by
    have hbase := weighted_norm_sum_le_group
      (fun k => weight B (FourPoint.lowerPath x0 x1 u j)
        (FourPoint.lowerPath x0 x1 u) k) d S P O abar hP hbar
      (sum_weight_eq_one B (FourPoint.lowerPath x0 x1 u j)
        (FourPoint.lowerPath x0 x1 u))
      (fun k => le_of_lt (weight_pos B
        (FourPoint.lowerPath x0 x1 u j)
        (FourPoint.lowerPath x0 x1 u) k))
      (fun k hk => hweight u hu k hk)
      (fun k hk => hgroup k hk)
      (fun k hk => houtside k hk)
    have hcardterm : (S.card : ℝ) * abar * O ≤ (μ : ℝ) * abar * O := by
      exact mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_right hcard hbar) hO
    dsimp [Ebound]
    linarith
  have hstate (u : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) (k : ι) :
      ‖FourPoint.lowerPath x0 x1 u k‖ ≤ ρ := by
    simpa [FourPoint.lowerPath] using
      norm_segment_mix_le (x0 k) (x1 k) u ρ hu hρ (hx0 k) (hx1 k)
  have hpoint (u : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) :
      ‖fderiv ℝ (head_state_output B V j)
        (FourPoint.lowerPath x0 x1 u) d‖ ≤
        2 * R * c * Ebound := by
    rw [head_state_output_fderiv_apply_eq_gradient_action]
    have hgrad := head_gradient_action_norm_le B V
      (FourPoint.lowerPath x0 x1 u) d j
      R β ρ hR hβ hρ hV hB (hstate u hu)
    have hquery : ‖d j‖ ≤ P := by
      simpa [d] using houtside j hj
    have hsum := hweightedsum u hu
    have hRc : 0 ≤ R * c := by dsimp [c]; positivity
    have hcoeff : 2 * R * β * ρ ^ 2 ≤ R * c := by
      dsimp [c]
      nlinarith [hR]
    have hqueryTerm : 2 * R * β * ρ ^ 2 * ‖d j‖ ≤ R * c * Ebound := by
      have hE : P ≤ Ebound := by
        dsimp [Ebound]
        exact le_add_of_nonneg_right (by positivity)
      have hmul := mul_le_mul hcoeff hquery (by positivity) (by positivity)
      calc
        2 * R * β * ρ ^ 2 * ‖d j‖ ≤ R * c * P := by
          simpa [mul_assoc] using hmul
        _ ≤ R * c * Ebound := mul_le_mul_of_nonneg_left hE hRc
    have hsumTerm :
        R * c * (∑ k : ι,
          weight B (FourPoint.lowerPath x0 x1 u j)
            (FourPoint.lowerPath x0 x1 u) k * ‖d k‖) ≤ R * c * Ebound :=
      mul_le_mul_of_nonneg_left hsum hRc
    calc
      _ ≤ 2 * R * β * ρ ^ 2 * ‖d j‖ +
          R * c *
            (∑ k : ι, weight B (FourPoint.lowerPath x0 x1 u j)
              (FourPoint.lowerPath x0 x1 u) k * ‖d k‖) := hgrad
      _ ≤ R * c * Ebound + R * c * Ebound :=
        add_le_add hqueryTerm hsumTerm
      _ = 2 * R * c * Ebound := by ring
  let G := head_state_output B V j
  have hGcont : ContDiff ℝ ⊤ G := by
    dsimp [G]
    exact head_state_output_contDiff B V j
  have hInterp (u : ℝ) :
      x0 + u • d = FourPoint.lowerPath x0 x1 u := by
    ext k
    simp [d, FourPoint.lowerPath]
    module
  have hEnd : x0 + d = x1 := by
    ext k
    simp [d]
  have hFTC := FourPoint.lineIntegral_eq_sub (G := G) (x := x0) (y := d) (by
    intro u hu
    rw [hInterp u]
    exact (hGcont.contDiffAt (x := FourPoint.lowerPath x0 x1 u)).of_le
      (by norm_num))
  have hFTC' :
      head_state_output B V j x1 - head_state_output B V j x0 =
        ∫ u in (0 : ℝ)..1,
          fderiv ℝ (head_state_output B V j)
            (FourPoint.lowerPath x0 x1 u) d := by
    simpa [G, hEnd, hInterp] using hFTC
  have hInt := intervalIntegral.norm_integral_le_of_norm_le_const
    (a := (0 : ℝ)) (b := 1)
    (C := 2 * R * (1 + 2 * β * ρ ^ 2) *
      (P + (μ : ℝ) * abar * O))
    (f := fun u => fderiv ℝ (head_state_output B V j)
      (FourPoint.lowerPath x0 x1 u) d)
    (by
      intro u hu
      have huIoc : u ∈ Set.Ioc (0 : ℝ) 1 :=
        by simpa only [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] using hu
      exact hpoint u (Set.Ioc_subset_Icc_self huIoc))
  rw [hFTC']
  simpa [c, Ebound] using hInt

/-- Causal specialization of the first-difference estimate. The prefix
cardinality gives the `abar` weight bound, and restriction preserves the
group size and direction envelopes. -/
theorem causal_masked_head_first_difference_group_bound
    [CompleteSpace E] {N : ℕ} (hN : 0 < N) (j : Fin N)
    (hmid : (N : ℝ) / 2 ≤ (j.val : ℝ) + 1)
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x0 x1 : Fin N → E) (S : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hbar : 0 ≤ abar)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hAlpha : 2 * Real.exp (2 * β * ρ ^ 2) / (N : ℝ) ≤ abar)
    (hSsize : S.card ≤ μ) (hj : j ∉ S)
    (hx0 : ∀ k, ‖x0 k‖ ≤ ρ) (hx1 : ∀ k, ‖x1 k‖ ≤ ρ)
    (hgroup : ∀ k ∈ S, ‖x1 k - x0 k‖ ≤ O)
    (houtside : ∀ k ∉ S, ‖x1 k - x0 k‖ ≤ P) :
    ‖maskedHeadStateOutput B V j (causalVisiblePrefix j) x1 -
      maskedHeadStateOutput B V j (causalVisiblePrefix j) x0‖ ≤
      2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O) := by
  classical
  let visible := causalVisiblePrefix j
  let S' := restrictGroupToVisible visible S
  let j' : {k // k ∈ visible} := ⟨j, self_mem_causalVisiblePrefix j⟩
  let x0' := restrictToVisible visible x0
  let x1' := restrictToVisible visible x1
  have hSsize' : S'.card ≤ μ := by
    exact (restrictGroupToVisible_card_le visible S).trans hSsize
  have hj' : j' ∉ S' := by
    intro hjmem
    exact hj ((mem_restrictGroupToVisible visible S j').1 hjmem)
  have hx0' : ∀ k : {i // i ∈ visible}, ‖x0' k‖ ≤ ρ := by
    intro k
    simpa [x0'] using hx0 k.1
  have hx1' : ∀ k : {i // i ∈ visible}, ‖x1' k‖ ≤ ρ := by
    intro k
    simpa [x1'] using hx1 k.1
  have hgroup' : ∀ k ∈ S', ‖x1' k - x0' k‖ ≤ O := by
    intro k hk
    have hkS : k.1 ∈ S := (mem_restrictGroupToVisible visible S k).1 hk
    simpa [x0', x1'] using hgroup k.1 hkS
  have houtside' : ∀ k ∉ S', ‖x1' k - x0' k‖ ≤ P := by
    intro k hk
    have hkS : k.1 ∉ S := by
      intro hkS
      exact hk ((mem_restrictGroupToVisible visible S k).2 hkS)
    simpa [x0', x1'] using houtside k.1 hkS
  have hweight' : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ k ∈ S',
      weight B (FourPoint.lowerPath x0' x1' u j')
        (FourPoint.lowerPath x0' x1' u) k ≤ abar := by
    intro u hu k hk
    have hpath : restrictToVisible visible (FourPoint.lowerPath x0 x1 u) =
        FourPoint.lowerPath x0' x1' u := by
      ext m
      simp [x0', x1', FourPoint.lowerPath]
    have hstate0 (m : Fin N) :
        ‖FourPoint.lowerPath x0 x1 u m‖ ≤ ρ := by
      simpa [FourPoint.lowerPath] using
        norm_segment_mix_le (x0 m) (x1 m) u ρ hu hρ (hx0 m) (hx1 m)
    have hkvisible : k.1 ∈ visible := k.2
    have hwt := causalMaskedWeight_le_two_exp_div_length hN j k.1
      hkvisible hmid B (FourPoint.lowerPath x0 x1 u j)
      (FourPoint.lowerPath x0 x1 u)
      ⟨j, self_mem_causalVisiblePrefix j⟩
      β ρ hβ hρ hB (hstate0 j) (fun m hm => hstate0 m)
    have hqPath : FourPoint.lowerPath x0' x1' u j' =
        FourPoint.lowerPath x0 x1 u j := by
      have h := congrFun hpath j'
      simpa [j', restrictToVisible_apply] using h.symm
    have hxPath : FourPoint.lowerPath x0' x1' u =
        (fun m : {i // i ∈ visible} => FourPoint.lowerPath x0 x1 u m.1) := by
      funext m
      have h := congrFun hpath m
      simpa [restrictToVisible_apply] using h.symm
    have hEq := weight_restrict_eq_maskedWeight B
      (FourPoint.lowerPath x0 x1 u j)
      (FourPoint.lowerPath x0 x1 u) visible k.1 k.2
    rw [hqPath, hxPath, hEq]
    exact hwt.trans hAlpha
  have hrestricted := head_state_output_first_difference_group_bound
    B V j' x0' x1' S' μ R β ρ P O abar hR hβ hρ hP hO hbar
    hV hB hSsize' hj' hx0' hx1' hgroup' houtside' hweight'
  have hjmem : j ∈ visible := self_mem_causalVisiblePrefix j
  have hdirect0 := maskedHeadStateOutput_eq_restricted visible B V j hjmem x0
  have hdirect1 := maskedHeadStateOutput_eq_restricted visible B V j hjmem x1
  rw [hdirect1, hdirect0]
  simpa [maskedHeadStateOutput_restricted, x0', x1', S', visible, j'] using
    hrestricted

/-- First-difference estimate on the visible subtype, assuming the small-weight
bound only for the visible part of the update group. -/
theorem causal_masked_head_first_difference_group_bound_of_visible_weight
    [CompleteSpace E] {N : ℕ} (j : Fin N)
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x0 x1 : Fin N → E) (S : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hbar : 0 ≤ abar)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hSsize : S.card ≤ μ) (hj : j ∉ S)
    (hx0 : ∀ k, ‖x0 k‖ ≤ ρ) (hx1 : ∀ k, ‖x1 k‖ ≤ ρ)
    (hgroup : ∀ k ∈ S, ‖x1 k - x0 k‖ ≤ O)
    (houtside : ∀ k ∉ S, ‖x1 k - x0 k‖ ≤ P)
    (hweight : ∀ u ∈ Set.Icc (0 : ℝ) 1,
      ∀ k ∈ restrictGroupToVisible (causalVisiblePrefix j) S,
        weight B
          (FourPoint.lowerPath
            (restrictToVisible (causalVisiblePrefix j) x0)
            (restrictToVisible (causalVisiblePrefix j) x1) u
            ⟨j, self_mem_causalVisiblePrefix j⟩)
          (FourPoint.lowerPath
            (restrictToVisible (causalVisiblePrefix j) x0)
            (restrictToVisible (causalVisiblePrefix j) x1) u) k ≤ abar) :
    ‖maskedHeadStateOutput B V j (causalVisiblePrefix j) x1 -
      maskedHeadStateOutput B V j (causalVisiblePrefix j) x0‖ ≤
      2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O) := by
  classical
  let visible := causalVisiblePrefix j
  let S' := restrictGroupToVisible visible S
  let j' : {k // k ∈ visible} := ⟨j, self_mem_causalVisiblePrefix j⟩
  let x0' := restrictToVisible visible x0
  let x1' := restrictToVisible visible x1
  have hSsize' : S'.card ≤ μ :=
    (restrictGroupToVisible_card_le visible S).trans hSsize
  have hj' : j' ∉ S' := by
    intro hjmem
    exact hj ((mem_restrictGroupToVisible visible S j').1 hjmem)
  have hx0' : ∀ k : {i // i ∈ visible}, ‖x0' k‖ ≤ ρ := by
    intro k
    simpa [x0'] using hx0 k.1
  have hx1' : ∀ k : {i // i ∈ visible}, ‖x1' k‖ ≤ ρ := by
    intro k
    simpa [x1'] using hx1 k.1
  have hgroup' : ∀ k ∈ S', ‖x1' k - x0' k‖ ≤ O := by
    intro k hk
    exact hgroup k.1 ((mem_restrictGroupToVisible visible S k).1 hk)
  have houtside' : ∀ k ∉ S', ‖x1' k - x0' k‖ ≤ P := by
    intro k hk
    have hkS : k.1 ∉ S := by
      intro hkS
      exact hk ((mem_restrictGroupToVisible visible S k).2 hkS)
    exact houtside k.1 hkS
  have hrestricted := head_state_output_first_difference_group_bound
    B V j' x0' x1' S' μ R β ρ P O abar hR hβ hρ hP hO hbar
    hV hB hSsize' hj' hx0' hx1' hgroup' houtside' hweight
  rw [maskedHeadStateOutput_eq_restricted visible B V j
    (self_mem_causalVisiblePrefix j) x1,
    maskedHeadStateOutput_eq_restricted visible B V j
    (self_mem_causalVisiblePrefix j) x0]
  simpa [maskedHeadStateOutput_restricted, x0', x1', S', visible, j'] using
    hrestricted

/-- For groups contained in the latter half, every visible changed key at a
query has the causal `abar` weight bound. This removes the artificial
assumption that the whole group lies before the query. -/
theorem causal_masked_head_first_difference_group_bound_late
    [CompleteSpace E] {N : ℕ} (hN : 0 < N) (j : Fin N)
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x0 x1 : Fin N → E) (S : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hbar : 0 ≤ abar)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hAlpha : 2 * Real.exp (2 * β * ρ ^ 2) / (N : ℝ) ≤ abar)
    (hSsize : S.card ≤ μ) (hSlate : ∀ k ∈ S,
      (N : ℝ) / 2 ≤ (k.val : ℝ) + 1) (hj : j ∉ S)
    (hx0 : ∀ k, ‖x0 k‖ ≤ ρ) (hx1 : ∀ k, ‖x1 k‖ ≤ ρ)
    (hgroup : ∀ k ∈ S, ‖x1 k - x0 k‖ ≤ O)
    (houtside : ∀ k ∉ S, ‖x1 k - x0 k‖ ≤ P) :
    ‖maskedHeadStateOutput B V j (causalVisiblePrefix j) x1 -
      maskedHeadStateOutput B V j (causalVisiblePrefix j) x0‖ ≤
      2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O) := by
  classical
  let visible := causalVisiblePrefix j
  let S' := restrictGroupToVisible visible S
  let j' : {k // k ∈ visible} := ⟨j, self_mem_causalVisiblePrefix j⟩
  have hweight : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ k ∈ S',
      weight B (FourPoint.lowerPath
        (restrictToVisible visible x0) (restrictToVisible visible x1) u j')
        (FourPoint.lowerPath
          (restrictToVisible visible x0) (restrictToVisible visible x1) u) k
        ≤ abar := by
    intro u hu k hk
    have hkS : k.1 ∈ S := (mem_restrictGroupToVisible visible S k).1 hk
    have hmid : (N : ℝ) / 2 ≤ (j.val : ℝ) + 1 := by
      calc
        (N : ℝ) / 2 ≤ (k.1.val : ℝ) + 1 := hSlate k.1 hkS
        _ ≤ (j.val : ℝ) + 1 := by
          have hkj : k.1 ≤ j := (mem_causalVisiblePrefix j k.1).1 k.2
          have hreal : (k.1.val : ℝ) ≤ (j.val : ℝ) := by exact_mod_cast hkj
          linarith
    have hstate (m : Fin N) :
        ‖FourPoint.lowerPath x0 x1 u m‖ ≤ ρ := by
      simpa [FourPoint.lowerPath] using
        norm_segment_mix_le (x0 m) (x1 m) u ρ hu hρ (hx0 m) (hx1 m)
    have hwt := causalMaskedWeight_le_two_exp_div_length hN j k.1 k.2
      hmid B (FourPoint.lowerPath x0 x1 u j)
      (FourPoint.lowerPath x0 x1 u)
      ⟨j, self_mem_causalVisiblePrefix j⟩ β ρ hβ hρ hB
      (hstate j) (fun m hm => hstate m)
    have hpath : restrictToVisible visible (FourPoint.lowerPath x0 x1 u) =
        FourPoint.lowerPath (restrictToVisible visible x0)
          (restrictToVisible visible x1) u := by
      ext m
      simp [FourPoint.lowerPath]
    have hqpath : FourPoint.lowerPath (restrictToVisible visible x0)
        (restrictToVisible visible x1) u j' =
          FourPoint.lowerPath x0 x1 u j := by
      have h := congrFun hpath j'
      simpa [j', restrictToVisible_apply] using h.symm
    have hxpath : FourPoint.lowerPath (restrictToVisible visible x0)
        (restrictToVisible visible x1) u =
          fun m : {i // i ∈ visible} => FourPoint.lowerPath x0 x1 u m.1 := by
      funext m
      have h := congrFun hpath m
      simpa [restrictToVisible_apply] using h.symm
    rw [hqpath, hxpath, weight_restrict_eq_maskedWeight B
      (FourPoint.lowerPath x0 x1 u j) (FourPoint.lowerPath x0 x1 u)
      visible k.1 k.2]
    exact hwt.trans hAlpha
  exact causal_masked_head_first_difference_group_bound_of_visible_weight
    j B V x0 x1 S μ R β ρ P O abar
    hR hβ hρ hP hO hbar hV hB hSsize hj hx0 hx1 hgroup houtside hweight

-- The proof needs the Pi normed structure, so recover Fintype from Finite.
omit [Fintype ι] [DecidableEq ι] in
set_option linter.style.haveILetI false in
/-- Second derivative integrand of the restricted masked head is the ordinary
Hessian action on the visible subtype. This is the chain-rule transfer of
(H); no invisible coordinate enters either direction. -/
theorem masked_head_state_output_restricted_hessian_integrand
    [CompleteSpace E] [Finite ι] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι)
    (hj : j ∈ visible) [Nonempty {k // k ∈ visible}]
    (x a b : ι → E) [DecidableEq {k // k ∈ visible}] :
    fderiv ℝ (fun z =>
      fderiv ℝ (maskedHeadStateOutput_restricted visible B V j hj) z a) x b =
      head_hessian_action B V (restrictToVisible visible x)
        (restrictToVisible visible a) (restrictToVisible visible b) ⟨j, hj⟩ := by
  classical
  letI : Fintype ι := Fintype.ofFinite ι
  let L : (ι → E) →L[ℝ] ({k // k ∈ visible} → E) :=
    restrictToVisible visible
  let G := head_state_output B V (⟨j, hj⟩ : {k // k ∈ visible})
  let H := fun y => fderiv ℝ G y (L a)
  have hG2 : ContDiff ℝ 2 G :=
    (head_state_output_contDiff (E := E) (ι := {k // k ∈ visible})
      B V ⟨j, hj⟩).of_le (by norm_num)
  have hFderiv : ContDiff ℝ 1 (fun y => fderiv ℝ G y) :=
    hG2.fderiv_right (by norm_num)
  have hH : ContDiff ℝ 1 H := by
    dsimp [H]
    exact hFderiv.clm_apply contDiff_const
  have hHdiff : DifferentiableAt ℝ H (L x) :=
    (hH.contDiffAt (x := L x)).differentiableAt (by norm_num)
  have hLdiff : DifferentiableAt ℝ (fun y => L y) x := L.differentiableAt
  have hLder : fderiv ℝ (fun y => L y) x = L := L.hasFDerivAt.fderiv
  have hpoint :
      (fun z => fderiv ℝ (maskedHeadStateOutput_restricted visible B V j hj) z a) =
        H ∘ fun z => L z := by
    funext z
    dsimp [H, G]
    calc
      fderiv ℝ (maskedHeadStateOutput_restricted visible B V j hj) z a =
          head_gradient_action B V (L z) (L a) ⟨j, hj⟩ :=
        masked_head_state_output_restricted_fderiv B V j visible hj z a
      _ = fderiv ℝ (head_state_output B V ⟨j, hj⟩) (L z) (L a) :=
        (head_state_output_fderiv_apply_eq_gradient_action
          B V (L z) (L a) ⟨j, hj⟩).symm
  rw [hpoint, fderiv_comp x hHdiff hLdiff]
  rw [hLder]
  change fderiv ℝ H (L x) (L b) = _
  simpa [H, G] using head_state_output_hessian_integrand_eq_hessian_action
    B V (L x) (L a) (L b) ⟨j, hj⟩

-- The proof needs the Pi normed structure, so recover Fintype from Finite.
omit [Fintype ι] [DecidableEq ι] in
set_option linter.style.haveILetI false in
/-- Norm estimate (H) for the masked head, inherited from the ordinary Hessian
bound on the finite subtype of visible keys. -/
theorem masked_head_state_output_restricted_hessian_norm_le
    [CompleteSpace E] [Finite ι] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι)
    (hj : j ∈ visible) [Nonempty {k // k ∈ visible}]
    (x a b : ι → E) [DecidableEq {k // k ∈ visible}]
    (R β ρ : ℝ) (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hx : ∀ k ∈ visible, ‖x k‖ ≤ ρ) :
    ‖fderiv ℝ (fun z =>
      fderiv ℝ (maskedHeadStateOutput_restricted visible B V j hj) z a) x b‖ ≤
      (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        (4 * ‖(restrictToVisible visible a) ⟨j, hj⟩‖ *
            ‖(restrictToVisible visible b) ⟨j, hj⟩‖ +
          2 * ‖(restrictToVisible visible a) ⟨j, hj⟩‖ *
            head_sigma B ((restrictToVisible visible x) ⟨j, hj⟩)
              (restrictToVisible visible x) (restrictToVisible visible b) ⟨j, hj⟩ +
          2 * ‖(restrictToVisible visible b) ⟨j, hj⟩‖ *
            head_sigma B ((restrictToVisible visible x) ⟨j, hj⟩)
              (restrictToVisible visible x) (restrictToVisible visible a) ⟨j, hj⟩ +
          (∑ k : {i // i ∈ visible}, if k = ⟨j, hj⟩ then 0 else
            weight B ((restrictToVisible visible x) ⟨j, hj⟩)
              (restrictToVisible visible x) k *
              ‖(restrictToVisible visible a) k‖ *
              ‖(restrictToVisible visible b) k‖) +
          head_sigma B ((restrictToVisible visible x) ⟨j, hj⟩)
            (restrictToVisible visible x) (restrictToVisible visible a) ⟨j, hj⟩ *
          head_sigma B ((restrictToVisible visible x) ⟨j, hj⟩)
            (restrictToVisible visible x) (restrictToVisible visible b) ⟨j, hj⟩) := by
  classical
  letI : Fintype ι := Fintype.ofFinite ι
  rw [masked_head_state_output_restricted_hessian_integrand]
  apply head_hessian_action_norm_le
  · exact hR
  · exact hβ
  · exact hρ
  · exact hV
  · exact hB
  · intro k
    exact hx k.1 k.2

omit [DecidableEq ι] in
/-- Four-point integral identity for a masked head with a fixed visible set.
Smoothness is inherited from its ordinary-head representation on the subtype. -/
theorem masked_head_state_output_restricted_fourPoint_identity
    [CompleteSpace E] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι)
    (hj : j ∈ visible) [Nonempty {k // k ∈ visible}]
    (x00 x10 x01 x11 : ι → E) :
    FourPoint.mixedDiff (maskedHeadStateOutput_restricted visible B V j hj)
        x00 x10 x01 x11 =
      (∫ u in (0 : ℝ)..1,
        fderiv ℝ (maskedHeadStateOutput_restricted visible B V j hj)
          (FourPoint.fourPointY x01 x11 u)
          (FourPoint.fourPointR x00 x10 x01 x11)) +
      (∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
        fderiv ℝ (fun z =>
          fderiv ℝ (maskedHeadStateOutput_restricted visible B V j hj) z
            (FourPoint.fourPointA x00 x10))
          (FourPoint.fourPointW x00 x10 x01 x11 u t)
          ((1 - u) • FourPoint.fourPointB x00 x01 +
            u • FourPoint.fourPointB' x10 x11)) := by
  apply FourPoint.fourPoint_identity_paper_notation
  intro u hu t ht
  exact ((masked_head_state_output_restricted_contDiff B V j visible hj).contDiffAt
    (x := FourPoint.fourPointW x00 x10 x01 x11 u t)).of_le (by norm_num)

omit [DecidableEq ι] in
/-- Rewrite the masked four-point integral into the gradient and Hessian
actions on the visible subtype. This is the form to which the transferred
(G) and (H) bounds apply. -/
theorem masked_head_state_output_restricted_fourPoint_actions
    [CompleteSpace E] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι)
    (hj : j ∈ visible) [Nonempty {k // k ∈ visible}]
    (x00 x10 x01 x11 : ι → E) [DecidableEq {k // k ∈ visible}] :
    FourPoint.mixedDiff (maskedHeadStateOutput_restricted visible B V j hj)
        x00 x10 x01 x11 =
      (∫ u in (0 : ℝ)..1,
        head_gradient_action B V
          (restrictToVisible visible (FourPoint.fourPointY x01 x11 u))
          (restrictToVisible visible (FourPoint.fourPointR x00 x10 x01 x11))
          ⟨j, hj⟩) +
      (∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
        head_hessian_action B V
          (restrictToVisible visible
            (FourPoint.fourPointW x00 x10 x01 x11 u t))
          (restrictToVisible visible (FourPoint.fourPointA x00 x10))
          (restrictToVisible visible
            ((1 - u) • FourPoint.fourPointB x00 x01 +
              u • FourPoint.fourPointB' x10 x11))
          ⟨j, hj⟩) := by
  have hFirst :
      (∫ u in (0 : ℝ)..1,
        fderiv ℝ (maskedHeadStateOutput_restricted visible B V j hj)
          (FourPoint.fourPointY x01 x11 u)
          (FourPoint.fourPointR x00 x10 x01 x11)) =
      (∫ u in (0 : ℝ)..1,
        head_gradient_action B V
          (restrictToVisible visible (FourPoint.fourPointY x01 x11 u))
          (restrictToVisible visible (FourPoint.fourPointR x00 x10 x01 x11))
          ⟨j, hj⟩) := by
    apply intervalIntegral.integral_congr
    intro u hu
    exact masked_head_state_output_restricted_fderiv B V j visible hj
      (FourPoint.fourPointY x01 x11 u) (FourPoint.fourPointR x00 x10 x01 x11)
  have hSecond :
      (∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
        fderiv ℝ (fun z =>
          fderiv ℝ (maskedHeadStateOutput_restricted visible B V j hj) z
            (FourPoint.fourPointA x00 x10))
          (FourPoint.fourPointW x00 x10 x01 x11 u t)
          ((1 - u) • FourPoint.fourPointB x00 x01 +
            u • FourPoint.fourPointB' x10 x11)) =
      (∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
        head_hessian_action B V
          (restrictToVisible visible
            (FourPoint.fourPointW x00 x10 x01 x11 u t))
          (restrictToVisible visible (FourPoint.fourPointA x00 x10))
          (restrictToVisible visible
            ((1 - u) • FourPoint.fourPointB x00 x01 +
              u • FourPoint.fourPointB' x10 x11))
          ⟨j, hj⟩) := by
    apply intervalIntegral.integral_congr
    intro u hu
    apply intervalIntegral.integral_congr
    intro t ht
    exact masked_head_state_output_restricted_hessian_integrand B V j visible hj
      (FourPoint.fourPointW x00 x10 x01 x11 u t)
      (FourPoint.fourPointA x00 x10)
      ((1 - u) • FourPoint.fourPointB x00 x01 +
        u • FourPoint.fourPointB' x10 x11)
  rw [masked_head_state_output_restricted_fourPoint_identity,
    hFirst, hSecond]

/-- Gradient integrand in the masked four-point formula, expressed on the
visible subtype. -/
def maskedFourPointGradientIntegrand
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E) (j : ι)
    (visible : Finset ι) (hj : j ∈ visible)
    (x00 x10 x01 x11 : ι → E) [DecidableEq {k // k ∈ visible}]
    (u : ℝ) : E :=
  head_gradient_action B V
    (restrictToVisible visible (FourPoint.fourPointY x01 x11 u))
    (restrictToVisible visible (FourPoint.fourPointR x00 x10 x01 x11))
    ⟨j, hj⟩

/-- Hessian integrand in the masked four-point formula, expressed on the
visible subtype. -/
def maskedFourPointHessianIntegrand
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E) (j : ι)
    (visible : Finset ι) (hj : j ∈ visible)
    (x00 x10 x01 x11 : ι → E) [DecidableEq {k // k ∈ visible}]
    (u t : ℝ) : E :=
  head_hessian_action B V
    (restrictToVisible visible (FourPoint.fourPointW x00 x10 x01 x11 u t))
    (restrictToVisible visible (FourPoint.fourPointA x00 x10))
    (restrictToVisible visible
      ((1 - u) • FourPoint.fourPointB x00 x01 +
        u • FourPoint.fourPointB' x10 x11))
    ⟨j, hj⟩

omit [DecidableEq ι] in
/-- Derive the pointwise masked gradient-integrand bound (G) from the
groupwise envelope on the visible subtype. -/
theorem maskedFourPointGradientIntegrand_group_bound
    [CompleteSpace E] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι)
    (hj : j ∈ visible) [Nonempty {k // k ∈ visible}]
    (x00 x10 x01 x11 : ι → E) [DecidableEq {k // k ∈ visible}]
    (S T : Finset {k // k ∈ visible})
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hQ : 0 ≤ Q) (hbar : 0 ≤ abar)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hdata : FourPointGroupEnvelopes B ⟨j, hj⟩
      (restrictToVisible visible x00) (restrictToVisible visible x10)
      (restrictToVisible visible x01) (restrictToVisible visible x11)
      S T ρ P O Q Q' abar)
    (u : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) :
    ‖maskedFourPointGradientIntegrand B V j visible hj x00 x10 x01 x11 u‖ ≤
      2 * R * β * ρ ^ 2 * (if (⟨j, hj⟩ : {k // k ∈ visible}) ∈ S ∪ T then Q' else Q) +
        R * (1 + 2 * β * ρ ^ 2) *
          (Q + ((S ∪ T).card : ℝ) * abar * Q') := by
  classical
  let jv : {k // k ∈ visible} := ⟨j, hj⟩
  let x00v := restrictToVisible visible x00
  let x10v := restrictToVisible visible x10
  let x01v := restrictToVisible visible x01
  let x11v := restrictToVisible visible x11
  let yv := FourPoint.fourPointY x01v x11v u
  let rv := FourPoint.fourPointR x00v x10v x01v x11v
  have hrj : ‖rv jv‖ ≤ if jv ∈ S ∪ T then Q' else Q := by
    by_cases hjst : jv ∈ S ∪ T
    · simpa [rv, jv, hjst] using hdata.rGroup jv hjst
    · simpa [rv, jv, hjst] using hdata.rOutside jv hjst
  have hrw : (∑ k : {k // k ∈ visible}, weight B (yv jv) yv k * ‖rv k‖) ≤
      Q + ((S ∪ T).card : ℝ) * abar * Q' :=
    fourPoint_remainder_weighted_bound B jv x00v x10v x01v x11v
      S T ρ P O Q Q' abar hdata hQ hbar u hu
  have hbase := head_gradient_action_norm_le B V yv rv jv
    R β ρ hR hβ hρ hV hB (hdata.stateY u hu)
  have hcommY := restrict_fourPointY visible x01 x11 u
  have hcommR := restrict_fourPointR visible x00 x10 x01 x11
  rw [maskedFourPointGradientIntegrand, hcommY, hcommR]
  calc
    _ ≤ 2 * R * β * ρ ^ 2 * ‖rv jv‖ +
        R * (1 + 2 * β * ρ ^ 2) *
          ∑ k : {k // k ∈ visible}, weight B (yv jv) yv k * ‖rv k‖ := hbase
    _ ≤ _ := by
      apply add_le_add
      · exact mul_le_mul_of_nonneg_left hrj (by positivity)
      · exact mul_le_mul_of_nonneg_left hrw (by positivity)

private theorem masked_head_sigma_nonneg
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (B : BilinearLogit (E := E)) (q : E) (x a : ι → E) (j : ι) :
    0 ≤ head_sigma B q x a j := by
  classical
  unfold head_sigma
  apply Finset.sum_nonneg
  intro k hk
  by_cases hkj : k = j
  · simp [hkj]
  · simpa [hkj] using
      (mul_nonneg (le_of_lt (weight_pos B q x k)) (norm_nonneg _))

omit [DecidableEq ι] in
/-- Derive the pointwise masked Hessian-integrand bound (H) from the
two-group envelope on the visible subtype. -/
theorem maskedFourPointHessianIntegrand_group_bound
    [CompleteSpace E] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι)
    (hj : j ∈ visible) [Nonempty {k // k ∈ visible}]
    (x00 x10 x01 x11 : ι → E) [DecidableEq {k // k ∈ visible}]
    (S T : Finset {k // k ∈ visible})
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O)
    (hbar : 0 ≤ abar) (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hdisj : Disjoint S T)
    (hdata : FourPointGroupEnvelopes B ⟨j, hj⟩
      (restrictToVisible visible x00) (restrictToVisible visible x10)
      (restrictToVisible visible x01) (restrictToVisible visible x11)
      S T ρ P O Q Q' abar)
    (u t : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
    ‖maskedFourPointHessianIntegrand B V j visible hj x00 x10 x01 x11 u t‖ ≤
      (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        (4 * (if (⟨j, hj⟩ : {k // k ∈ visible}) ∈ S then O else P) *
            (if (⟨j, hj⟩ : {k // k ∈ visible}) ∈ T then O else P) +
          2 * (if (⟨j, hj⟩ : {k // k ∈ visible}) ∈ S then O else P) *
            (P + (T.card : ℝ) * abar * O) +
          2 * (if (⟨j, hj⟩ : {k // k ∈ visible}) ∈ T then O else P) *
            (P + (S.card : ℝ) * abar * O) +
          (P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P) +
          (P + (S.card : ℝ) * abar * O) * (P + (T.card : ℝ) * abar * O)) := by
  classical
  let jv : {k // k ∈ visible} := ⟨j, hj⟩
  let x00v := restrictToVisible visible x00
  let x10v := restrictToVisible visible x10
  let x01v := restrictToVisible visible x01
  let x11v := restrictToVisible visible x11
  let wv := FourPoint.fourPointW x00v x10v x01v x11v u t
  let av := FourPoint.fourPointA x00v x10v
  let cv := fun k => (1 - u) • FourPoint.fourPointB x00v x01v k +
    u • FourPoint.fourPointB' x10v x11v k
  let aj := if jv ∈ S then O else P
  let bj := if jv ∈ T then O else P
  let sa := P + (S.card : ℝ) * abar * O
  let sb := P + (T.card : ℝ) * abar * O
  let cab := P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P
  have hAcomm := restrict_fourPointA visible x00 x10
  have hWcomm := restrict_fourPointW visible x00 x10 x01 x11 u t
  have hCcomm :
      restrictToVisible visible
          ((1 - u) • FourPoint.fourPointB x00 x01 +
            u • FourPoint.fourPointB' x10 x11) = cv := by
    ext k
    rw [map_add, map_smul, map_smul, restrict_fourPointB,
      restrict_fourPointB']
    rfl
  have hAj : ‖av jv‖ ≤ aj := by
    by_cases hjS : jv ∈ S
    · simpa [av, aj, jv, hjS] using hdata.aGroup jv hjS
    · simpa [av, aj, jv, hjS] using hdata.aOutside jv hjS
  have hBj : ‖cv jv‖ ≤ bj := by
    by_cases hjT : jv ∈ T
    · simpa [cv, bj, jv, hjT] using norm_segment_mix_le
        (FourPoint.fourPointB x00v x01v jv)
        (FourPoint.fourPointB' x10v x11v jv) u O hu hO
        (hdata.bGroup jv hjT) (hdata.b'Group jv hjT)
    · simpa [cv, bj, jv, hjT] using norm_segment_mix_le
        (FourPoint.fourPointB x00v x01v jv)
        (FourPoint.fourPointB' x10v x11v jv) u P hu hP
        (hdata.bOutside jv hjT) (hdata.b'Outside jv hjT)
  have hsa : head_sigma B (wv jv) wv av jv ≤ sa := by
    simpa [wv, av, sa, jv, x00v, x10v, x01v, x11v] using
      fourPoint_sigma_A_bound B jv x00v x10v x01v x11v S T
        ρ P O Q Q' abar hdata hP hbar u t hu ht
  have hsb : head_sigma B (wv jv) wv cv jv ≤ sb := by
    simpa [wv, cv, sb, jv, x00v, x10v, x01v, x11v] using
      fourPoint_sigma_C_bound B jv x00v x10v x01v x11v S T
        ρ P O Q Q' abar hdata hP hO hbar u t hu ht
  have hcab : (∑ k : {k // k ∈ visible}, if k = jv then 0 else
      weight B (wv jv) wv k * ‖av k‖ * ‖cv k‖) ≤ cab := by
    simpa [wv, av, cv, cab, jv, x00v, x10v, x01v, x11v] using
      fourPoint_cab_bound B jv x00v x10v x01v x11v S T
        ρ P O Q Q' abar hdata hP hO hbar hdisj u t hu ht
  have hbase := head_hessian_action_norm_le B V wv av cv jv
    R β ρ hR hβ hρ hV hB (hdata.stateW u hu t ht)
  have hK : 0 ≤ 4 * R * β * ρ * (1 + 2 * β * ρ ^ 2) := by positivity
  have hAj0 : 0 ≤ aj := by dsimp [aj]; split <;> assumption
  have hBj0 : 0 ≤ bj := by dsimp [bj]; split <;> assumption
  have hsa0 : 0 ≤ sa := by dsimp [sa]; positivity
  have hsb0 : 0 ≤ sb := by dsimp [sb]; positivity
  rw [maskedFourPointHessianIntegrand, hWcomm, hAcomm, hCcomm]
  calc
    _ ≤ (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        (4 * ‖av jv‖ * ‖cv jv‖ +
          2 * ‖av jv‖ * head_sigma B (wv jv) wv cv jv +
          2 * ‖cv jv‖ * head_sigma B (wv jv) wv av jv +
          (∑ k : {k // k ∈ visible}, if k = jv then 0 else
            weight B (wv jv) wv k * ‖av k‖ * ‖cv k‖) +
          head_sigma B (wv jv) wv av jv * head_sigma B (wv jv) wv cv jv) := hbase
    _ ≤ _ := by
      apply mul_le_mul_of_nonneg_left _ hK
      have hprodAB : ‖av jv‖ * ‖cv jv‖ ≤ aj * bj :=
        mul_le_mul hAj hBj (norm_nonneg _) hAj0
      have hprodAS : ‖av jv‖ * head_sigma B (wv jv) wv cv jv ≤ aj * sb :=
        mul_le_mul hAj hsb (masked_head_sigma_nonneg B (wv jv) wv cv jv) hAj0
      have hprodBS : ‖cv jv‖ * head_sigma B (wv jv) wv av jv ≤ bj * sa :=
        mul_le_mul hBj hsa (masked_head_sigma_nonneg B (wv jv) wv av jv) hBj0
      have hprodSig : head_sigma B (wv jv) wv av jv *
          head_sigma B (wv jv) wv cv jv ≤ sa * sb :=
        mul_le_mul hsa hsb (masked_head_sigma_nonneg B (wv jv) wv cv jv) hsa0
      nlinarith [hprodAB, hprodAS, hprodBS, hcab, hprodSig]

omit [DecidableEq ι] in
/-- Pointwise bounds on the two masked four-point integrands imply the mixed
difference bound. The interval-integral norm inequality needs no extra
integrability hypotheses for these finite-interval integrals. -/
theorem masked_head_state_output_restricted_fourPoint_norm_le
    [CompleteSpace E] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι)
    (hj : j ∈ visible) [Nonempty {k // k ∈ visible}]
    (x00 x10 x01 x11 : ι → E) [DecidableEq {k // k ∈ visible}]
    (G H : ℝ)
    (hGPoint : ∀ u ∈ Set.Icc (0 : ℝ) 1,
      ‖maskedFourPointGradientIntegrand B V j visible hj x00 x10 x01 x11 u‖ ≤ G)
    (hHPoint : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      ‖maskedFourPointHessianIntegrand B V j visible hj x00 x10 x01 x11 u t‖ ≤ H) :
    ‖FourPoint.mixedDiff (maskedHeadStateOutput_restricted visible B V j hj)
      x00 x10 x01 x11‖ ≤ G + H := by
  have hIdentity := masked_head_state_output_restricted_fourPoint_actions
    B V j visible hj x00 x10 x01 x11
  have hFirstNorm :
      ‖∫ u in (0 : ℝ)..1,
        maskedFourPointGradientIntegrand B V j visible hj x00 x10 x01 x11 u‖ ≤ G := by
    have h := intervalIntegral.norm_integral_le_of_norm_le_const
      (a := (0 : ℝ)) (b := 1) (C := G)
      (f := maskedFourPointGradientIntegrand B V j visible hj x00 x10 x01 x11)
      (by
        intro u hu
        have huIoc : u ∈ Set.Ioc (0 : ℝ) 1 :=
          by simpa only [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] using hu
        exact hGPoint u (Set.Ioc_subset_Icc_self huIoc))
    simpa using h
  have hInnerNorm (u : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) :
      ‖∫ t in (0 : ℝ)..1,
        maskedFourPointHessianIntegrand B V j visible hj x00 x10 x01 x11 u t‖ ≤ H := by
    have h := intervalIntegral.norm_integral_le_of_norm_le_const
      (a := (0 : ℝ)) (b := 1) (C := H)
      (f := maskedFourPointHessianIntegrand B V j visible hj x00 x10 x01 x11 u)
      (by
        intro t ht
        have htIoc : t ∈ Set.Ioc (0 : ℝ) 1 :=
          by simpa only [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] using ht
        exact hHPoint u hu t (Set.Ioc_subset_Icc_self htIoc))
    simpa using h
  have hSecondNorm :
      ‖∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
        maskedFourPointHessianIntegrand B V j visible hj x00 x10 x01 x11 u t‖ ≤ H := by
    have h := intervalIntegral.norm_integral_le_of_norm_le_const
      (a := (0 : ℝ)) (b := 1) (C := H)
      (f := fun u => ∫ t in (0 : ℝ)..1,
        maskedFourPointHessianIntegrand B V j visible hj x00 x10 x01 x11 u t)
      (by
        intro u hu
        have huIoc : u ∈ Set.Ioc (0 : ℝ) 1 :=
          by simpa only [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] using hu
        exact hInnerNorm u (Set.Ioc_subset_Icc_self huIoc))
    simpa using h
  rw [hIdentity]
  calc
    _ ≤ ‖∫ u in (0 : ℝ)..1,
          maskedFourPointGradientIntegrand B V j visible hj x00 x10 x01 x11 u‖ +
        ‖∫ u in (0 : ℝ)..1, ∫ t in (0 : ℝ)..1,
          maskedFourPointHessianIntegrand B V j visible hj x00 x10 x01 x11 u t‖ :=
      norm_add_le _ _
    _ ≤ G + H := add_le_add hFirstNorm hSecondNorm


-- The proof needs the Pi normed structure, so recover Fintype from Finite.
omit [Fintype ι] [DecidableEq ι] in
set_option linter.style.haveILetI false in
/-- Full masked one-head four-point estimate from the two-group envelope on
the visible subtype. This is the causal counterpart of the unmasked group
bound; every softmax sum is over visible keys only. -/
theorem masked_head_state_output_restricted_fourPoint_group_bound
    [CompleteSpace E] [Finite ι] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι)
    (hj : j ∈ visible) [Nonempty {k // k ∈ visible}]
    (x00 x10 x01 x11 : ι → E) [DecidableEq {k // k ∈ visible}]
    (S T : Finset {k // k ∈ visible})
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q)
    (hbar : 0 ≤ abar) (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hdisj : Disjoint S T)
    (hdata : FourPointGroupEnvelopes B ⟨j, hj⟩
      (restrictToVisible visible x00) (restrictToVisible visible x10)
      (restrictToVisible visible x01) (restrictToVisible visible x11)
      S T ρ P O Q Q' abar) :
    ‖FourPoint.mixedDiff (maskedHeadStateOutput_restricted visible B V j hj)
      x00 x10 x01 x11‖ ≤
      (2 * R * β * ρ ^ 2 *
        (if (⟨j, hj⟩ : {k // k ∈ visible}) ∈ S ∪ T then Q' else Q) +
       R * (1 + 2 * β * ρ ^ 2) *
        (Q + ((S ∪ T).card : ℝ) * abar * Q')) +
      (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        (4 * (if (⟨j, hj⟩ : {k // k ∈ visible}) ∈ S then O else P) *
            (if (⟨j, hj⟩ : {k // k ∈ visible}) ∈ T then O else P) +
          2 * (if (⟨j, hj⟩ : {k // k ∈ visible}) ∈ S then O else P) *
            (P + (T.card : ℝ) * abar * O) +
          2 * (if (⟨j, hj⟩ : {k // k ∈ visible}) ∈ T then O else P) *
            (P + (S.card : ℝ) * abar * O) +
          (P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P) +
          (P + (S.card : ℝ) * abar * O) * (P + (T.card : ℝ) * abar * O)) := by
  classical
  letI : Fintype ι := Fintype.ofFinite ι
  let g : ℝ :=
    2 * R * β * ρ ^ 2 *
      (if (⟨j, hj⟩ : {k // k ∈ visible}) ∈ S ∪ T then Q' else Q) +
    R * (1 + 2 * β * ρ ^ 2) *
      (Q + ((S ∪ T).card : ℝ) * abar * Q')
  let h : ℝ :=
    (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
      (4 * (if (⟨j, hj⟩ : {k // k ∈ visible}) ∈ S then O else P) *
          (if (⟨j, hj⟩ : {k // k ∈ visible}) ∈ T then O else P) +
        2 * (if (⟨j, hj⟩ : {k // k ∈ visible}) ∈ S then O else P) *
          (P + (T.card : ℝ) * abar * O) +
        2 * (if (⟨j, hj⟩ : {k // k ∈ visible}) ∈ T then O else P) *
          (P + (S.card : ℝ) * abar * O) +
        (P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P) +
        (P + (S.card : ℝ) * abar * O) * (P + (T.card : ℝ) * abar * O))
  have hg : ∀ u ∈ Set.Icc (0 : ℝ) 1,
      ‖maskedFourPointGradientIntegrand B V j visible hj
        x00 x10 x01 x11 u‖ ≤ g := by
    intro u hu
    simpa [g] using maskedFourPointGradientIntegrand_group_bound
      B V j visible hj x00 x10 x01 x11 S T R β ρ P O Q Q' abar
      hR hβ hρ hQ hbar hV hB hdata u hu
  have hh : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      ‖maskedFourPointHessianIntegrand B V j visible hj
        x00 x10 x01 x11 u t‖ ≤ h := by
    intro u hu t ht
    simpa [h] using maskedFourPointHessianIntegrand_group_bound
      B V j visible hj x00 x10 x01 x11 S T R β ρ P O Q Q' abar
      hR hβ hρ hP hO hbar hV hB hdisj hdata u t hu ht
  have hresult := masked_head_state_output_restricted_fourPoint_norm_le
    B V j visible hj x00 x10 x01 x11 g h hg hh
  simpa [g, h] using hresult

/-- The scalar right-hand side of the masked one-head four-point estimate. -/
def maskedOneHeadFourPointGroupBound {κ : Type*} [DecidableEq κ]
    (j : κ) (S T : Finset κ) (R β ρ P O Q Q' abar : ℝ) : ℝ :=
  (2 * R * β * ρ ^ 2 * (if j ∈ S ∪ T then Q' else Q) +
    R * (1 + 2 * β * ρ ^ 2) * (Q + ((S ∪ T).card : ℝ) * abar * Q')) +
  (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
    (4 * (if j ∈ S then O else P) * (if j ∈ T then O else P) +
      2 * (if j ∈ S then O else P) * (P + (T.card : ℝ) * abar * O) +
      2 * (if j ∈ T then O else P) * (P + (S.card : ℝ) * abar * O) +
      (P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P) +
      (P + (S.card : ℝ) * abar * O) * (P + (T.card : ℝ) * abar * O))

/-- Compact form of the one-head estimate at a position outside both update
groups. -/
theorem maskedOneHeadFourPointGroupBound_outside_compact
    {κ : Type*} [DecidableEq κ]
    (j : κ) (S T : Finset κ) (μ : ℕ)
    (R β ρ P O Q Q' abar : ℝ)
    (hS : S.card ≤ μ) (hT : T.card ≤ μ)
    (hjs : j ∉ S) (hjt : j ∉ T)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q')
    (hbar : 0 ≤ abar) :
    maskedOneHeadFourPointGroupBound j S T R β ρ P O Q Q' abar ≤
      (2 * R * (1 + 2 * β * ρ ^ 2)) * (Q + (μ : ℝ) * abar * Q') +
      10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        (P + (μ : ℝ) * abar * O) ^ 2 := by
  let c : ℝ := 1 + 2 * β * ρ ^ 2
  let K : ℝ := 4 * R * β * ρ * c
  have hgrad := two_group_gradient_polynomial_le_outside
    S T μ R β ρ Q Q' abar hS hT hR hβ hρ hQ hQ' hbar
  have hhess := two_group_hessian_polynomial_le
    S T μ P O abar hS hT hP hO hbar
  have hK0 : 0 ≤ K := by dsimp [K, c]; positivity
  have hhess' : K *
      (4 * P ^ 2 +
        2 * P * (P + (T.card : ℝ) * abar * O) +
        2 * P * (P + (S.card : ℝ) * abar * O) +
        (P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P) +
        (P + (S.card : ℝ) * abar * O) * (P + (T.card : ℝ) * abar * O)) ≤
      10 * K * (P + (μ : ℝ) * abar * O) ^ 2 := by
    calc
      _ ≤ K * (10 * (P + (μ : ℝ) * abar * O) ^ 2) :=
        mul_le_mul_of_nonneg_left hhess hK0
      _ = _ := by ring
  unfold maskedOneHeadFourPointGroupBound
  simp only [Finset.mem_union, hjs, hjt, or_false, ite_false, ge_iff_le]
  dsimp [K, c] at hhess'
  have hsum := add_le_add hgrad hhess'
  convert hsum using 1
  all_goals ring_nf

/-- Compact form of the one-head estimate when the query lies in `S` and the
groups are disjoint. -/
theorem maskedOneHeadFourPointGroupBound_group_compact
    {κ : Type*} [DecidableEq κ]
    (j : κ) (S T : Finset κ) (μ : ℕ)
    (R β ρ P O Q Q' abar : ℝ)
    (hS : S.card ≤ μ) (hT : T.card ≤ μ)
    (hjS : j ∈ S) (hST : Disjoint S T)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q')
    (hbar : 0 ≤ abar) (hPO : P ≤ O) (hsmall : (μ : ℝ) * abar ≤ 1) :
    maskedOneHeadFourPointGroupBound j S T R β ρ P O Q Q' abar ≤
      4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
      2 * R * (1 + 2 * β * ρ ^ 2) * Q +
      13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        O * (P + (μ : ℝ) * abar * O) := by
  let c : ℝ := 1 + 2 * β * ρ ^ 2
  let K : ℝ := 4 * R * β * ρ * c
  have hjT : j ∉ T := by
    intro hj
    exact (Finset.disjoint_left.mp hST) hjS hj
  have hgrad := two_group_gradient_polynomial_le_group
    S T μ R β ρ Q Q' abar hS hT hR hβ hρ hQ hQ' hbar hsmall
  have hhess := two_group_hessian_polynomial_le_group
    S T μ P O abar hS hT hP hO hbar hPO hsmall
  have hK0 : 0 ≤ K := by dsimp [K, c]; positivity
  have hhess' : K *
      (4 * O * P +
        2 * O * (P + (T.card : ℝ) * abar * O) +
        2 * P * (P + (S.card : ℝ) * abar * O) +
        (P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P) +
        (P + (S.card : ℝ) * abar * O) * (P + (T.card : ℝ) * abar * O)) ≤
      13 * K * O * (P + (μ : ℝ) * abar * O) := by
    calc
      _ ≤ K * (13 * O * (P + (μ : ℝ) * abar * O)) :=
        mul_le_mul_of_nonneg_left hhess hK0
      _ = _ := by ring
  unfold maskedOneHeadFourPointGroupBound
  simp only [Finset.mem_union, hjS, hjT, or_false, ite_false, ite_true,
    ge_iff_le]
  dsimp [K, c] at hhess'
  have hsum := add_le_add hgrad hhess'
  convert hsum using 1

/-- Symmetric compact form for either changed query group. -/
theorem maskedOneHeadFourPointGroupBound_group_compact_of_mem_union
    {κ : Type*} [DecidableEq κ]
    (j : κ) (S T : Finset κ) (μ : ℕ)
    (R β ρ P O Q Q' abar : ℝ)
    (hS : S.card ≤ μ) (hT : T.card ≤ μ)
    (hjST : j ∈ S ∪ T) (hST : Disjoint S T)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q')
    (hbar : 0 ≤ abar) (hPO : P ≤ O) (hsmall : (μ : ℝ) * abar ≤ 1) :
    maskedOneHeadFourPointGroupBound j S T R β ρ P O Q Q' abar ≤
      4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
      2 * R * (1 + 2 * β * ρ ^ 2) * Q +
      13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        O * (P + (μ : ℝ) * abar * O) := by
  rcases Finset.mem_union.mp hjST with hjS | hjT
  · exact maskedOneHeadFourPointGroupBound_group_compact
      j S T μ R β ρ P O Q Q' abar hS hT hjS hST
      hR hβ hρ hP hO hQ hQ' hbar hPO hsmall
  · have hswap := maskedOneHeadFourPointGroupBound_group_compact
      j T S μ R β ρ P O Q Q' abar hT hS hjT hST.symm
      hR hβ hρ hP hO hQ hQ' hbar hPO hsmall
    have hboundSwap :
        maskedOneHeadFourPointGroupBound j T S R β ρ P O Q Q' abar =
          maskedOneHeadFourPointGroupBound j S T R β ρ P O Q Q' abar := by
      unfold maskedOneHeadFourPointGroupBound
      rw [Finset.union_comm T S]
      ring
    simpa [hboundSwap] using hswap

/-- Apply the masked one-head estimate at a causal decoder position, using
group envelopes already transported to its visible-prefix subtype. -/
theorem causal_masked_head_fourPoint_group_bound
    [CompleteSpace E] {N : ℕ} (j : Fin N)
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x00 x10 x01 x11 : Fin N → E)
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q)
    (hbar : 0 ≤ abar) (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (S T : Finset (Fin N))
    (hS : ∀ k ∈ S, k ≤ j) (hT : ∀ k ∈ T, k ≤ j)
    (hST : Disjoint S T)
    (hdata : FourPointGroupEnvelopes B
      (⟨j, self_mem_causalVisiblePrefix j⟩ :
        {k // k ∈ causalVisiblePrefix j})
      (restrictToVisible (causalVisiblePrefix j) x00)
      (restrictToVisible (causalVisiblePrefix j) x10)
      (restrictToVisible (causalVisiblePrefix j) x01)
      (restrictToVisible (causalVisiblePrefix j) x11)
      (restrictGroupToVisible (causalVisiblePrefix j) S)
      (restrictGroupToVisible (causalVisiblePrefix j) T)
      ρ P O Q Q' abar) :
    ‖FourPoint.mixedDiff
      (maskedHeadStateOutput B V j (causalVisiblePrefix j))
      x00 x10 x01 x11‖ ≤
      maskedOneHeadFourPointGroupBound j S T R β ρ P O Q Q' abar := by
  classical
  let visible := causalVisiblePrefix j
  let j' : {k // k ∈ visible} := ⟨j, self_mem_causalVisiblePrefix j⟩
  have hdisj : Disjoint (restrictGroupToVisible visible S)
      (restrictGroupToVisible visible T) :=
    restrictGroupToVisible_disjoint visible S T hST
  have hScard : (restrictGroupToVisible visible S).card = S.card :=
    restrictGroupToVisible_card_eq visible S (by
      intro k hk
      exact (mem_causalVisiblePrefix j k).2 (hS k hk))
  have hTcard : (restrictGroupToVisible visible T).card = T.card :=
    restrictGroupToVisible_card_eq visible T (by
      intro k hk
      exact (mem_causalVisiblePrefix j k).2 (hT k hk))
  have hUnionCard :
      (restrictGroupToVisible visible S ∪ restrictGroupToVisible visible T).card =
        (S ∪ T).card := by
    rw [Finset.card_union_of_disjoint hdisj,
      Finset.card_union_of_disjoint hST, hScard, hTcard]
  have hbound := masked_head_state_output_restricted_fourPoint_group_bound
    B V j visible j'.property
    x00 x10 x01 x11
    (restrictGroupToVisible visible S) (restrictGroupToVisible visible T)
    R β ρ P O Q Q' abar hR hβ hρ hP hO hQ hbar hV hB hdisj hdata
  have heq :
      FourPoint.mixedDiff (maskedHeadStateOutput B V j visible)
        x00 x10 x01 x11 =
      FourPoint.mixedDiff (maskedHeadStateOutput_restricted visible B V j
        j'.property)
        x00 x10 x01 x11 := by
    simp only [FourPoint.mixedDiff]
    rw [maskedHeadStateOutput_eq_restricted visible B V j j'.property x00,
      maskedHeadStateOutput_eq_restricted visible B V j j'.property x10,
      maskedHeadStateOutput_eq_restricted visible B V j j'.property x01,
      maskedHeadStateOutput_eq_restricted visible B V j j'.property x11]
  rw [heq]
  simpa [maskedOneHeadFourPointGroupBound, visible, j', hScard, hTcard,
    hUnionCard, mem_restrictGroupToVisible] using hbound

/-- Restrict arbitrary update groups to the visible prefix before applying
the one-head four-point estimate. Unlike the full-group version above, this
lemma also covers a query whose prefix cuts through either update group. -/
theorem causal_masked_head_fourPoint_group_bound_visible
    [CompleteSpace E] {N : ℕ} (j : Fin N)
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N))
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q)
    (hbar : 0 ≤ abar) (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hST : Disjoint S T)
    (hdata : FourPointGroupEnvelopes B
      (⟨j, self_mem_causalVisiblePrefix j⟩ :
        {k // k ∈ causalVisiblePrefix j})
      (restrictToVisible (causalVisiblePrefix j) x00)
      (restrictToVisible (causalVisiblePrefix j) x10)
      (restrictToVisible (causalVisiblePrefix j) x01)
      (restrictToVisible (causalVisiblePrefix j) x11)
      (restrictGroupToVisible (causalVisiblePrefix j) S)
      (restrictGroupToVisible (causalVisiblePrefix j) T)
      ρ P O Q Q' abar) :
    ‖FourPoint.mixedDiff
      (maskedHeadStateOutput B V j (causalVisiblePrefix j))
      x00 x10 x01 x11‖ ≤
      maskedOneHeadFourPointGroupBound
        (⟨j, self_mem_causalVisiblePrefix j⟩ :
          {k // k ∈ causalVisiblePrefix j})
        (restrictGroupToVisible (causalVisiblePrefix j) S)
        (restrictGroupToVisible (causalVisiblePrefix j) T)
        R β ρ P O Q Q' abar := by
  classical
  let visible := causalVisiblePrefix j
  let j' : {k // k ∈ visible} := ⟨j, self_mem_causalVisiblePrefix j⟩
  have hdisj : Disjoint (restrictGroupToVisible visible S)
      (restrictGroupToVisible visible T) :=
    restrictGroupToVisible_disjoint visible S T hST
  have hbound := masked_head_state_output_restricted_fourPoint_group_bound
    B V j visible j'.property x00 x10 x01 x11
    (restrictGroupToVisible visible S) (restrictGroupToVisible visible T)
    R β ρ P O Q Q' abar hR hβ hρ hP hO hQ hbar hV hB hdisj hdata
  have heq :
      FourPoint.mixedDiff (maskedHeadStateOutput B V j visible)
        x00 x10 x01 x11 =
      FourPoint.mixedDiff (maskedHeadStateOutput_restricted visible B V j
        j'.property)
        x00 x10 x01 x11 := by
    simp only [FourPoint.mixedDiff]
    rw [maskedHeadStateOutput_eq_restricted visible B V j j'.property x00,
      maskedHeadStateOutput_eq_restricted visible B V j j'.property x10,
      maskedHeadStateOutput_eq_restricted visible B V j j'.property x01,
      maskedHeadStateOutput_eq_restricted visible B V j j'.property x11]
  rw [heq]
  simpa [maskedOneHeadFourPointGroupBound, visible, j',
    mem_restrictGroupToVisible] using hbound

/-- Compact one-head transition outside both original groups, with groups
first intersected with the query's visible prefix. -/
theorem causal_masked_head_fourPoint_outside_compact_visible
    [CompleteSpace E] {N : ℕ} (j : Fin N)
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q')
    (hbar : 0 ≤ abar) (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hjs : j ∉ S) (hjt : j ∉ T) (hST : Disjoint S T)
    (hdata : FourPointGroupEnvelopes B
      (⟨j, self_mem_causalVisiblePrefix j⟩ :
        {k // k ∈ causalVisiblePrefix j})
      (restrictToVisible (causalVisiblePrefix j) x00)
      (restrictToVisible (causalVisiblePrefix j) x10)
      (restrictToVisible (causalVisiblePrefix j) x01)
      (restrictToVisible (causalVisiblePrefix j) x11)
      (restrictGroupToVisible (causalVisiblePrefix j) S)
      (restrictGroupToVisible (causalVisiblePrefix j) T)
      ρ P O Q Q' abar) :
    ‖FourPoint.mixedDiff
      (maskedHeadStateOutput B V j (causalVisiblePrefix j))
      x00 x10 x01 x11‖ ≤
      (2 * R * (1 + 2 * β * ρ ^ 2)) * (Q + (μ : ℝ) * abar * Q') +
        10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
          (P + (μ : ℝ) * abar * O) ^ 2 := by
  have hbound := causal_masked_head_fourPoint_group_bound_visible
    j B V x00 x10 x01 x11 S T R β ρ P O Q Q' abar
    hR hβ hρ hP hO hQ hbar hV hB hST hdata
  have hS' : (restrictGroupToVisible (causalVisiblePrefix j) S).card ≤ μ :=
    (restrictGroupToVisible_card_le _ _).trans hSsize
  have hT' : (restrictGroupToVisible (causalVisiblePrefix j) T).card ≤ μ :=
    (restrictGroupToVisible_card_le _ _).trans hTsize
  have hjs' : (⟨j, self_mem_causalVisiblePrefix j⟩ :
      {k // k ∈ causalVisiblePrefix j}) ∉
      restrictGroupToVisible (causalVisiblePrefix j) S := by
    simpa [mem_restrictGroupToVisible] using hjs
  have hjt' : (⟨j, self_mem_causalVisiblePrefix j⟩ :
      {k // k ∈ causalVisiblePrefix j}) ∉
      restrictGroupToVisible (causalVisiblePrefix j) T := by
    simpa [mem_restrictGroupToVisible] using hjt
  have hcompact := maskedOneHeadFourPointGroupBound_outside_compact
    (⟨j, self_mem_causalVisiblePrefix j⟩ :
      {k // k ∈ causalVisiblePrefix j})
    (restrictGroupToVisible (causalVisiblePrefix j) S)
    (restrictGroupToVisible (causalVisiblePrefix j) T) μ
    R β ρ P O Q Q' abar hS' hT' hjs' hjt'
    hR hβ hρ hP hO hQ hQ' hbar
  exact hbound.trans hcompact

/-- Compact one-head transition on either changed group, after intersecting
the groups with the visible causal prefix. -/
theorem causal_masked_head_fourPoint_group_compact_visible
    [CompleteSpace E] {N : ℕ} (j : Fin N)
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q')
    (hbar : 0 ≤ abar) (hPO : P ≤ O) (hsmall : (μ : ℝ) * abar ≤ 1)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hjST : j ∈ S ∪ T) (hST : Disjoint S T)
    (hdata : FourPointGroupEnvelopes B
      (⟨j, self_mem_causalVisiblePrefix j⟩ :
        {k // k ∈ causalVisiblePrefix j})
      (restrictToVisible (causalVisiblePrefix j) x00)
      (restrictToVisible (causalVisiblePrefix j) x10)
      (restrictToVisible (causalVisiblePrefix j) x01)
      (restrictToVisible (causalVisiblePrefix j) x11)
      (restrictGroupToVisible (causalVisiblePrefix j) S)
      (restrictGroupToVisible (causalVisiblePrefix j) T)
      ρ P O Q Q' abar) :
    ‖FourPoint.mixedDiff
      (maskedHeadStateOutput B V j (causalVisiblePrefix j))
      x00 x10 x01 x11‖ ≤
      4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
        2 * R * (1 + 2 * β * ρ ^ 2) * Q +
        13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
          O * (P + (μ : ℝ) * abar * O) := by
  have hbound := causal_masked_head_fourPoint_group_bound_visible
    j B V x00 x10 x01 x11 S T R β ρ P O Q Q' abar
    hR hβ hρ hP hO hQ hbar hV hB hST hdata
  have hS' : (restrictGroupToVisible (causalVisiblePrefix j) S).card ≤ μ :=
    (restrictGroupToVisible_card_le _ _).trans hSsize
  have hT' : (restrictGroupToVisible (causalVisiblePrefix j) T).card ≤ μ :=
    (restrictGroupToVisible_card_le _ _).trans hTsize
  have hjST' : (⟨j, self_mem_causalVisiblePrefix j⟩ :
      {k // k ∈ causalVisiblePrefix j}) ∈
      restrictGroupToVisible (causalVisiblePrefix j) S ∪
        restrictGroupToVisible (causalVisiblePrefix j) T := by
    rcases Finset.mem_union.mp hjST with hjS | hjT
    · exact Finset.mem_union.mpr (Or.inl
        ((mem_restrictGroupToVisible _ _ _).2 hjS))
    · exact Finset.mem_union.mpr (Or.inr
        ((mem_restrictGroupToVisible _ _ _).2 hjT))
  have hcompact := maskedOneHeadFourPointGroupBound_group_compact_of_mem_union
    (⟨j, self_mem_causalVisiblePrefix j⟩ :
      {k // k ∈ causalVisiblePrefix j})
    (restrictGroupToVisible (causalVisiblePrefix j) S)
    (restrictGroupToVisible (causalVisiblePrefix j) T) μ
    R β ρ P O Q Q' abar hS' hT' hjST'
    (restrictGroupToVisible_disjoint _ _ _ hST)
    hR hβ hρ hP hO hQ hQ' hbar hPO hsmall
  exact hbound.trans hcompact

-- The proof derives the computational head instance from `Finite κ` locally.
set_option linter.style.haveILetI false in
/-- Sum the causal masked one-head estimates over all heads and include the
residual path. The residual is controlled by the input mixed difference at
the answer position. -/
theorem causal_masked_attention_layer_fourPoint_group_bound
    [CompleteSpace E] {N : ℕ} (j : Fin N)
    {κ : Type*} [Finite κ]
    (heads : Finset κ) (B : κ → BilinearLogit (E := E))
    (V : κ → E →L[ℝ] E)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N))
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q)
    (hbar : 0 ≤ abar)
    (hV : ∀ h ∈ heads, ‖V h‖ ≤ R)
    (hB : ∀ h ∈ heads, ‖B h‖ ≤ β)
    (hS : ∀ k ∈ S, k ≤ j) (hT : ∀ k ∈ T, k ≤ j)
    (hST : Disjoint S T)
    (hrGroup : ∀ k ∈ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q')
    (hrOutside : ∀ k ∉ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q)
    (hdata : ∀ h ∈ heads,
      FourPointGroupEnvelopes (B h)
        (⟨j, self_mem_causalVisiblePrefix j⟩ :
          {k // k ∈ causalVisiblePrefix j})
        (restrictToVisible (causalVisiblePrefix j) x00)
        (restrictToVisible (causalVisiblePrefix j) x10)
        (restrictToVisible (causalVisiblePrefix j) x01)
        (restrictToVisible (causalVisiblePrefix j) x11)
        (restrictGroupToVisible (causalVisiblePrefix j) S)
        (restrictGroupToVisible (causalVisiblePrefix j) T)
        ρ P O Q Q' abar) :
    ‖FourPoint.mixedDiff
      (fun x : Fin N → E => x j +
        ∑ h ∈ heads, maskedHeadStateOutput (B h) (V h) j
          (causalVisiblePrefix j) x)
      x00 x10 x01 x11‖ ≤
      (if j ∈ S ∪ T then Q' else Q) +
        (heads.card : ℝ) *
      maskedOneHeadFourPointGroupBound j S T R β ρ P O Q Q' abar := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  let C := maskedOneHeadFourPointGroupBound j S T R β ρ P O Q Q' abar
  have hResidual :
      ‖FourPoint.mixedDiff (fun x : Fin N → E => x j)
        x00 x10 x01 x11‖ ≤ (if j ∈ S ∪ T then Q' else Q) := by
    have hEq : FourPoint.mixedDiff (fun x : Fin N → E => x j)
        x00 x10 x01 x11 = FourPoint.fourPointR x00 x10 x01 x11 j := by
      simp [FourPoint.mixedDiff, FourPoint.fourPointR,
        FourPoint.upperIncrement]
      abel
    rw [hEq]
    by_cases hj : j ∈ S ∪ T
    · simpa [hj] using hrGroup j hj
    · simpa [hj] using hrOutside j hj
  have hHeads : ∀ h ∈ heads,
      ‖FourPoint.mixedDiff
        (maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j))
        x00 x10 x01 x11‖ ≤ C := by
    intro h hh
    simpa [C] using causal_masked_head_fourPoint_group_bound j
      (B h) (V h) x00 x10 x01 x11 R β ρ P O Q Q' abar
      hR hβ hρ hP hO hQ hbar (hV h hh) (hB h hh)
      S T hS hT hST (hdata h hh)
  simpa [C] using layer_mixedDiff_bound_uniform heads
    (fun x : Fin N → E => x j)
    (fun h => fun x => maskedHeadStateOutput (B h) (V h) j
      (causalVisiblePrefix j) x)
    x00 x10 x01 x11
    (if j ∈ S ∪ T then Q' else Q) C hResidual hHeads

-- The proof derives the computational head instance from `Finite κ` locally.
set_option linter.style.haveILetI false in
/-- Compact causal layer transition for a position outside both update groups.
This is the unnormalized `Q` step before substituting the induction bounds. -/
theorem causal_masked_attention_layer_fourPoint_outside_compact
    [CompleteSpace E] {N : ℕ} (j : Fin N)
    {κ : Type*} [Finite κ]
    (heads : Finset κ) (B : κ → BilinearLogit (E := E))
    (V : κ → E →L[ℝ] E)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q')
    (hbar : 0 ≤ abar)
    (hV : ∀ h ∈ heads, ‖V h‖ ≤ R)
    (hB : ∀ h ∈ heads, ‖B h‖ ≤ β)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hSvis : ∀ k ∈ S, k ≤ j) (hTvis : ∀ k ∈ T, k ≤ j)
    (hjs : j ∉ S) (hjt : j ∉ T) (hST : Disjoint S T)
    (hrGroup : ∀ k ∈ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q')
    (hrOutside : ∀ k ∉ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q)
    (hdata : ∀ h ∈ heads,
      FourPointGroupEnvelopes (B h)
        (⟨j, self_mem_causalVisiblePrefix j⟩ :
          {k // k ∈ causalVisiblePrefix j})
        (restrictToVisible (causalVisiblePrefix j) x00)
        (restrictToVisible (causalVisiblePrefix j) x10)
        (restrictToVisible (causalVisiblePrefix j) x01)
        (restrictToVisible (causalVisiblePrefix j) x11)
        (restrictGroupToVisible (causalVisiblePrefix j) S)
        (restrictGroupToVisible (causalVisiblePrefix j) T)
        ρ P O Q Q' abar) :
    ‖FourPoint.mixedDiff
      (fun x : Fin N → E => x j +
        ∑ h ∈ heads, maskedHeadStateOutput (B h) (V h) j
          (causalVisiblePrefix j) x)
      x00 x10 x01 x11‖ ≤
      Q + (heads.card : ℝ) *
        ((2 * R * (1 + 2 * β * ρ ^ 2)) * (Q + (μ : ℝ) * abar * Q') +
          10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
            (P + (μ : ℝ) * abar * O) ^ 2) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  have hlayer := causal_masked_attention_layer_fourPoint_group_bound
    j heads B V x00 x10 x01 x11 S T R β ρ P O Q Q' abar
    hR hβ hρ hP hO hQ hbar hV hB hSvis hTvis hST
    hrGroup hrOutside hdata
  let C := (2 * R * (1 + 2 * β * ρ ^ 2)) * (Q + (μ : ℝ) * abar * Q') +
    10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
      (P + (μ : ℝ) * abar * O) ^ 2
  have hC := maskedOneHeadFourPointGroupBound_outside_compact
    j S T μ R β ρ P O Q Q' abar hSsize hTsize
    hjs hjt hR hβ hρ hP hO hQ hQ' hbar
  have hcard : 0 ≤ (heads.card : ℝ) := Nat.cast_nonneg _
  calc
    _ ≤ Q + (heads.card : ℝ) *
        maskedOneHeadFourPointGroupBound j S T R β ρ P O Q Q' abar := by
      simpa [hjs, hjt] using hlayer
    _ ≤ Q + (heads.card : ℝ) * C := by
      apply add_le_add le_rfl
      exact mul_le_mul_of_nonneg_left (by simpa [C] using hC) hcard

-- The proof derives the computational head instance from `Finite κ` locally.
set_option linter.style.haveILetI false in
/-- Compact causal layer transition when the query lies in `S` (the `T` case
is symmetric). This is the unnormalized `Q'` step. -/
theorem causal_masked_attention_layer_fourPoint_group_compact
    [CompleteSpace E] {N : ℕ} (j : Fin N)
    {κ : Type*} [Finite κ]
    (heads : Finset κ) (B : κ → BilinearLogit (E := E))
    (V : κ → E →L[ℝ] E)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q')
    (hbar : 0 ≤ abar) (hPO : P ≤ O) (hsmall : (μ : ℝ) * abar ≤ 1)
    (hV : ∀ h ∈ heads, ‖V h‖ ≤ R)
    (hB : ∀ h ∈ heads, ‖B h‖ ≤ β)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hSvis : ∀ k ∈ S, k ≤ j) (hTvis : ∀ k ∈ T, k ≤ j)
    (hjS : j ∈ S) (hST : Disjoint S T)
    (hrGroup : ∀ k ∈ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q')
    (hrOutside : ∀ k ∉ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q)
    (hdata : ∀ h ∈ heads,
      FourPointGroupEnvelopes (B h)
        (⟨j, self_mem_causalVisiblePrefix j⟩ :
          {k // k ∈ causalVisiblePrefix j})
        (restrictToVisible (causalVisiblePrefix j) x00)
        (restrictToVisible (causalVisiblePrefix j) x10)
        (restrictToVisible (causalVisiblePrefix j) x01)
        (restrictToVisible (causalVisiblePrefix j) x11)
        (restrictGroupToVisible (causalVisiblePrefix j) S)
        (restrictGroupToVisible (causalVisiblePrefix j) T)
        ρ P O Q Q' abar) :
    ‖FourPoint.mixedDiff
      (fun x : Fin N → E => x j +
        ∑ h ∈ heads, maskedHeadStateOutput (B h) (V h) j
          (causalVisiblePrefix j) x)
      x00 x10 x01 x11‖ ≤
      Q' + (heads.card : ℝ) *
        (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
          2 * R * (1 + 2 * β * ρ ^ 2) * Q +
          13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
            O * (P + (μ : ℝ) * abar * O)) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  have hlayer := causal_masked_attention_layer_fourPoint_group_bound
    j heads B V x00 x10 x01 x11 S T R β ρ P O Q Q' abar
    hR hβ hρ hP hO hQ hbar hV hB hSvis hTvis hST
    hrGroup hrOutside hdata
  let C := 4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
    2 * R * (1 + 2 * β * ρ ^ 2) * Q +
    13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
      O * (P + (μ : ℝ) * abar * O)
  have hC := maskedOneHeadFourPointGroupBound_group_compact
    j S T μ R β ρ P O Q Q' abar hSsize hTsize hjS hST
    hR hβ hρ hP hO hQ hQ' hbar hPO hsmall
  have hcard : 0 ≤ (heads.card : ℝ) := Nat.cast_nonneg _
  have hjUnion : j ∈ S ∪ T := Finset.mem_union.mpr (Or.inl hjS)
  calc
    _ ≤ Q' + (heads.card : ℝ) *
        maskedOneHeadFourPointGroupBound j S T R β ρ P O Q Q' abar := by
      simpa [hjUnion] using hlayer
    _ ≤ Q' + (heads.card : ℝ) * C := by
      apply add_le_add le_rfl
      exact mul_le_mul_of_nonneg_left (by simpa [C] using hC) hcard

-- The proof derives the computational head instance from `Finite κ` locally.
set_option linter.style.haveILetI false in
/-- Compact causal mixed-difference estimate valid at every position in either
changed group. It supplies the uniform `Q'` transition needed by layer
induction. -/
theorem causal_masked_attention_layer_fourPoint_group_compact_of_mem_union
    [CompleteSpace E] {N : ℕ} (j : Fin N)
    {κ : Type*} [Finite κ]
    (heads : Finset κ) (B : κ → BilinearLogit (E := E))
    (V : κ → E →L[ℝ] E)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q')
    (hbar : 0 ≤ abar) (hPO : P ≤ O) (hsmall : (μ : ℝ) * abar ≤ 1)
    (hV : ∀ h ∈ heads, ‖V h‖ ≤ R)
    (hB : ∀ h ∈ heads, ‖B h‖ ≤ β)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hSvis : ∀ k ∈ S, k ≤ j) (hTvis : ∀ k ∈ T, k ≤ j)
    (hjST : j ∈ S ∪ T) (hST : Disjoint S T)
    (hrGroup : ∀ k ∈ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q')
    (hrOutside : ∀ k ∉ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q)
    (hdata : ∀ h ∈ heads,
      FourPointGroupEnvelopes (B h)
        (⟨j, self_mem_causalVisiblePrefix j⟩ :
          {k // k ∈ causalVisiblePrefix j})
        (restrictToVisible (causalVisiblePrefix j) x00)
        (restrictToVisible (causalVisiblePrefix j) x10)
        (restrictToVisible (causalVisiblePrefix j) x01)
        (restrictToVisible (causalVisiblePrefix j) x11)
        (restrictGroupToVisible (causalVisiblePrefix j) S)
        (restrictGroupToVisible (causalVisiblePrefix j) T)
        ρ P O Q Q' abar) :
    ‖FourPoint.mixedDiff
      (fun x : Fin N → E => x j +
        ∑ h ∈ heads, maskedHeadStateOutput (B h) (V h) j
          (causalVisiblePrefix j) x)
      x00 x10 x01 x11‖ ≤
      Q' + (heads.card : ℝ) *
        (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
          2 * R * (1 + 2 * β * ρ ^ 2) * Q +
          13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
            O * (P + (μ : ℝ) * abar * O)) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  have hlayer := causal_masked_attention_layer_fourPoint_group_bound
    j heads B V x00 x10 x01 x11 S T R β ρ P O Q Q' abar
    hR hβ hρ hP hO hQ hbar hV hB hSvis hTvis hST
    hrGroup hrOutside hdata
  let C := 4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
    2 * R * (1 + 2 * β * ρ ^ 2) * Q +
    13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
      O * (P + (μ : ℝ) * abar * O)
  have hC := maskedOneHeadFourPointGroupBound_group_compact_of_mem_union
    j S T μ R β ρ P O Q Q' abar hSsize hTsize hjST hST
    hR hβ hρ hP hO hQ hQ' hbar hPO hsmall
  have hcard : 0 ≤ (heads.card : ℝ) := Nat.cast_nonneg _
  calc
    _ ≤ Q' + (heads.card : ℝ) *
        maskedOneHeadFourPointGroupBound j S T R β ρ P O Q Q' abar := by
      simpa [hjST] using hlayer
    _ ≤ Q' + (heads.card : ℝ) * C := by
      apply add_le_add le_rfl
      exact mul_le_mul_of_nonneg_left (by simpa [C] using hC) hcard

-- The proof derives the computational head instance from `Finite κ` locally.
set_option linter.style.haveILetI false in
/-- Causal first-difference bound for a residual attention layer. The
residual carries the input difference at `j`; each head adds at most the
group-sensitive first-order term `K' (P + μ abar O)`. -/
theorem causal_masked_attention_layer_first_difference_group_bound
    [CompleteSpace E] {N : ℕ} (hN : 0 < N) (j : Fin N)
    (hmid : (N : ℝ) / 2 ≤ (j.val : ℝ) + 1)
    {κ : Type*} [Finite κ]
    (heads : Finset κ) (B : κ → BilinearLogit (E := E))
    (V : κ → E →L[ℝ] E)
    (x0 x1 : Fin N → E) (S : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hbar : 0 ≤ abar)
    (hV : ∀ h ∈ heads, ‖V h‖ ≤ R)
    (hB : ∀ h ∈ heads, ‖B h‖ ≤ β)
    (hAlpha : 2 * Real.exp (2 * β * ρ ^ 2) / (N : ℝ) ≤ abar)
    (hSsize : S.card ≤ μ) (hj : j ∉ S)
    (hx0 : ∀ k, ‖x0 k‖ ≤ ρ) (hx1 : ∀ k, ‖x1 k‖ ≤ ρ)
    (hgroup : ∀ k ∈ S, ‖x1 k - x0 k‖ ≤ O)
    (houtside : ∀ k ∉ S, ‖x1 k - x0 k‖ ≤ P) :
    ‖(x1 j + ∑ h ∈ heads,
          maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x1) -
      (x0 j + ∑ h ∈ heads,
          maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x0)‖ ≤
      P + (heads.card : ℝ) *
        (2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O)) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  let C := 2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O)
  have hHeads : ∀ h ∈ heads,
      ‖maskedHeadStateOutput (B h) (V h) j
          (causalVisiblePrefix j) x1 -
        maskedHeadStateOutput (B h) (V h) j
          (causalVisiblePrefix j) x0‖ ≤ C := by
    intro h hh
    simpa [C] using causal_masked_head_first_difference_group_bound
      hN j hmid (B h) (V h) x0 x1 S μ R β ρ P O abar
      hR hβ hρ hP hO hbar (hV h hh) (hB h hh) hAlpha
      hSsize hj hx0 hx1 hgroup houtside
  have hres : ‖x1 j - x0 j‖ ≤ P := houtside j hj
  have hsplit :
      (x1 j + ∑ h ∈ heads,
          maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x1) -
        (x0 j + ∑ h ∈ heads,
          maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x0) =
      (x1 j - x0 j) + ∑ h ∈ heads,
        (maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x1 -
          maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x0) := by
    simp only [Finset.sum_sub_distrib]
    abel
  rw [hsplit]
  calc
    _ ≤ ‖x1 j - x0 j‖ +
        ‖∑ h ∈ heads,
          (maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x1 -
            maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x0)‖ :=
      norm_add_le _ _
    _ ≤ P + ∑ h ∈ heads,
          ‖maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x1 -
            maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x0‖ := by
      exact add_le_add hres (norm_sum_le _ _)
    _ ≤ P + (heads.card : ℝ) * C := by
      apply add_le_add le_rfl
      calc
        _ ≤ ∑ h ∈ heads, C := Finset.sum_le_sum fun h hh => hHeads h hh
        _ = (heads.card : ℝ) * C := by simp
-- The proof derives the computational head instance from `Finite κ` locally.
set_option linter.style.haveILetI false in
/-- Compact `Q` transition when the causal prefix cuts through either update
group. -/
theorem causal_masked_attention_layer_fourPoint_outside_compact_visible
    [CompleteSpace E] {N : ℕ} (j : Fin N)
    {κ : Type*} [Finite κ]
    (heads : Finset κ) (B : κ → BilinearLogit (E := E))
    (V : κ → E →L[ℝ] E)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q')
    (hbar : 0 ≤ abar) (hV : ∀ h ∈ heads, ‖V h‖ ≤ R)
    (hB : ∀ h ∈ heads, ‖B h‖ ≤ β)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hjs : j ∉ S) (hjt : j ∉ T) (hST : Disjoint S T)
    (hrOutside : ∀ k ∉ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q)
    (hdata : ∀ h ∈ heads,
      FourPointGroupEnvelopes (B h)
        (⟨j, self_mem_causalVisiblePrefix j⟩ :
          {k // k ∈ causalVisiblePrefix j})
        (restrictToVisible (causalVisiblePrefix j) x00)
        (restrictToVisible (causalVisiblePrefix j) x10)
        (restrictToVisible (causalVisiblePrefix j) x01)
        (restrictToVisible (causalVisiblePrefix j) x11)
        (restrictGroupToVisible (causalVisiblePrefix j) S)
        (restrictGroupToVisible (causalVisiblePrefix j) T)
        ρ P O Q Q' abar) :
    ‖FourPoint.mixedDiff
      (fun x : Fin N → E => x j +
        ∑ h ∈ heads, maskedHeadStateOutput (B h) (V h) j
          (causalVisiblePrefix j) x)
      x00 x10 x01 x11‖ ≤
      Q + (heads.card : ℝ) *
        ((2 * R * (1 + 2 * β * ρ ^ 2)) * (Q + (μ : ℝ) * abar * Q') +
          10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
            (P + (μ : ℝ) * abar * O) ^ 2) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  let C := (2 * R * (1 + 2 * β * ρ ^ 2)) *
      (Q + (μ : ℝ) * abar * Q') +
    10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
      (P + (μ : ℝ) * abar * O) ^ 2
  have hres : ‖FourPoint.mixedDiff (fun x : Fin N → E => x j)
      x00 x10 x01 x11‖ ≤ Q := by
    have heq : FourPoint.mixedDiff (fun x : Fin N → E => x j)
        x00 x10 x01 x11 = FourPoint.fourPointR x00 x10 x01 x11 j := by
      simp [FourPoint.mixedDiff, FourPoint.fourPointR,
        FourPoint.upperIncrement]
      abel
    rw [heq]
    apply hrOutside j
    intro hj
    rcases Finset.mem_union.mp hj with hjS | hjT
    · exact hjs hjS
    · exact hjt hjT
  have hHeads : ∀ h ∈ heads,
      ‖FourPoint.mixedDiff
        (maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j))
        x00 x10 x01 x11‖ ≤ C := by
    intro h hh
    simpa [C] using causal_masked_head_fourPoint_outside_compact_visible
      j (B h) (V h) x00 x10 x01 x11 S T μ R β ρ P O Q Q' abar
      hR hβ hρ hP hO hQ hQ' hbar (hV h hh) (hB h hh)
      hSsize hTsize hjs hjt hST (hdata h hh)
  simpa [C] using layer_mixedDiff_bound_uniform heads
    (fun x : Fin N → E => x j)
    (fun h => fun x => maskedHeadStateOutput (B h) (V h) j
      (causalVisiblePrefix j) x)
    x00 x10 x01 x11 Q C hres hHeads

-- The proof derives the computational head instance from `Finite κ` locally.
set_option linter.style.haveILetI false in
/-- Compact `Q'` transition for every query in either update group, also
when only part of each group is visible. -/
theorem causal_masked_attention_layer_fourPoint_group_compact_visible
    [CompleteSpace E] {N : ℕ} (j : Fin N)
    {κ : Type*} [Finite κ]
    (heads : Finset κ) (B : κ → BilinearLogit (E := E))
    (V : κ → E →L[ℝ] E)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q')
    (hbar : 0 ≤ abar) (hPO : P ≤ O) (hsmall : (μ : ℝ) * abar ≤ 1)
    (hV : ∀ h ∈ heads, ‖V h‖ ≤ R)
    (hB : ∀ h ∈ heads, ‖B h‖ ≤ β)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hjST : j ∈ S ∪ T) (hST : Disjoint S T)
    (hrGroup : ∀ k ∈ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q')
    (hdata : ∀ h ∈ heads,
      FourPointGroupEnvelopes (B h)
        (⟨j, self_mem_causalVisiblePrefix j⟩ :
          {k // k ∈ causalVisiblePrefix j})
        (restrictToVisible (causalVisiblePrefix j) x00)
        (restrictToVisible (causalVisiblePrefix j) x10)
        (restrictToVisible (causalVisiblePrefix j) x01)
        (restrictToVisible (causalVisiblePrefix j) x11)
        (restrictGroupToVisible (causalVisiblePrefix j) S)
        (restrictGroupToVisible (causalVisiblePrefix j) T)
        ρ P O Q Q' abar) :
    ‖FourPoint.mixedDiff
      (fun x : Fin N → E => x j +
        ∑ h ∈ heads, maskedHeadStateOutput (B h) (V h) j
          (causalVisiblePrefix j) x)
      x00 x10 x01 x11‖ ≤
      Q' + (heads.card : ℝ) *
        (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
          2 * R * (1 + 2 * β * ρ ^ 2) * Q +
          13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
            O * (P + (μ : ℝ) * abar * O)) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  let C := 4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
    2 * R * (1 + 2 * β * ρ ^ 2) * Q +
    13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
      O * (P + (μ : ℝ) * abar * O)
  have hres : ‖FourPoint.mixedDiff (fun x : Fin N → E => x j)
      x00 x10 x01 x11‖ ≤ Q' := by
    have heq : FourPoint.mixedDiff (fun x : Fin N → E => x j)
        x00 x10 x01 x11 = FourPoint.fourPointR x00 x10 x01 x11 j := by
      simp [FourPoint.mixedDiff, FourPoint.fourPointR,
        FourPoint.upperIncrement]
      abel
    rw [heq]
    exact hrGroup j hjST
  have hHeads : ∀ h ∈ heads,
      ‖FourPoint.mixedDiff
        (maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j))
        x00 x10 x01 x11‖ ≤ C := by
    intro h hh
    simpa [C] using causal_masked_head_fourPoint_group_compact_visible
      j (B h) (V h) x00 x10 x01 x11 S T μ R β ρ P O Q Q' abar
      hR hβ hρ hP hO hQ hQ' hbar hPO hsmall
      (hV h hh) (hB h hh) hSsize hTsize hjST hST
      (hdata h hh)
  simpa [C] using layer_mixedDiff_bound_uniform heads
    (fun x : Fin N → E => x j)
    (fun h => fun x => maskedHeadStateOutput (B h) (V h) j
      (causalVisiblePrefix j) x)
    x00 x10 x01 x11 Q' C hres hHeads

-- The proof derives the computational head instance from `Finite κ` locally.
set_option linter.style.haveILetI false in
theorem causal_masked_attention_layer_first_difference_group_bound_late
    [CompleteSpace E] {N : ℕ} (hN : 0 < N) (j : Fin N)
    {κ : Type*} [Finite κ]
    (heads : Finset κ) (B : κ → BilinearLogit (E := E))
    (V : κ → E →L[ℝ] E)
    (x0 x1 : Fin N → E) (S : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hbar : 0 ≤ abar)
    (hV : ∀ h ∈ heads, ‖V h‖ ≤ R)
    (hB : ∀ h ∈ heads, ‖B h‖ ≤ β)
    (hAlpha : 2 * Real.exp (2 * β * ρ ^ 2) / (N : ℝ) ≤ abar)
    (hSsize : S.card ≤ μ) (hSlate : ∀ k ∈ S,
      (N : ℝ) / 2 ≤ (k.val : ℝ) + 1) (hj : j ∉ S)
    (hx0 : ∀ k, ‖x0 k‖ ≤ ρ) (hx1 : ∀ k, ‖x1 k‖ ≤ ρ)
    (hgroup : ∀ k ∈ S, ‖x1 k - x0 k‖ ≤ O)
    (houtside : ∀ k ∉ S, ‖x1 k - x0 k‖ ≤ P) :
    ‖(x1 j + ∑ h ∈ heads,
          maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x1) -
      (x0 j + ∑ h ∈ heads,
          maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x0)‖ ≤
      P + (heads.card : ℝ) *
        (2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O)) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  let C := 2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O)
  have hHeads : ∀ h ∈ heads,
      ‖maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x1 -
        maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x0‖ ≤ C := by
    intro h hh
    simpa [C] using causal_masked_head_first_difference_group_bound_late
      hN j (B h) (V h) x0 x1 S μ R β ρ P O abar
      hR hβ hρ hP hO hbar (hV h hh) (hB h hh) hAlpha
      hSsize hSlate hj hx0 hx1 hgroup houtside
  have hres : ‖x1 j - x0 j‖ ≤ P := houtside j hj
  have hsplit :
      (x1 j + ∑ h ∈ heads,
          maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x1) -
        (x0 j + ∑ h ∈ heads,
          maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x0) =
      (x1 j - x0 j) + ∑ h ∈ heads,
        (maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x1 -
          maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x0) := by
    simp only [Finset.sum_sub_distrib]
    abel
  rw [hsplit]
  calc
    _ ≤ ‖x1 j - x0 j‖ +
        ‖∑ h ∈ heads,
          (maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x1 -
            maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x0)‖ :=
      norm_add_le _ _
    _ ≤ P + ∑ h ∈ heads,
          ‖maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x1 -
            maskedHeadStateOutput (B h) (V h) j (causalVisiblePrefix j) x0‖ := by
      exact add_le_add hres (norm_sum_le _ _)
    _ ≤ P + (heads.card : ℝ) * C := by
      apply add_le_add le_rfl
      calc
        _ ≤ ∑ h ∈ heads, C := Finset.sum_le_sum fun h hh => hHeads h hh
        _ = (heads.card : ℝ) * C := by simp

-- The proof derives the computational head instance from `Finite κ` locally.
set_option linter.style.haveILetI false in
/-- One-step scalar transition for an actual causal masked layer. The envelope
data is needed only for latter-half queries; before that, exact causal
agreement makes the mixed difference vanish. The four first-difference
claims track both update directions and both opposite corners. -/
theorem causalMaskedLayer_fourPoint_scalar_step
    [CompleteSpace E] {N : ℕ} (hN : 0 < N)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (L : CausalMaskedLayerConfig E N κ)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O Q Q' abar Pnext Qnext Q'next : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q')
    (hbar : 0 ≤ abar) (hPO : P ≤ O) (hsmall : (μ : ℝ) * abar ≤ 1)
    (hV : ∀ h ∈ L.heads, ‖L.values h‖ ≤ R)
    (hB : ∀ h ∈ L.heads, ‖L.logits h‖ ≤ β)
    (hAlpha : 2 * Real.exp (2 * β * ρ ^ 2) / (N : ℝ) ≤ abar)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hSlate : ∀ k ∈ S, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hTlate : ∀ k ∈ T, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hST : Disjoint S T)
    (hx00 : ∀ k, ‖x00 k‖ ≤ ρ) (hx10 : ∀ k, ‖x10 k‖ ≤ ρ)
    (hx01 : ∀ k, ‖x01 k‖ ≤ ρ) (hx11 : ∀ k, ‖x11 k‖ ≤ ρ)
    (hAgroup : ∀ k ∈ S,
      ‖FourPoint.fourPointA x00 x10 k‖ ≤ O)
    (hAoutside : ∀ k ∉ S,
      ‖FourPoint.fourPointA x00 x10 k‖ ≤ P)
    (hA'group : ∀ k ∈ S,
      ‖FourPoint.fourPointA x01 x11 k‖ ≤ O)
    (hA'outside : ∀ k ∉ S,
      ‖FourPoint.fourPointA x01 x11 k‖ ≤ P)
    (hBgroup : ∀ k ∈ T,
      ‖FourPoint.fourPointB x00 x01 k‖ ≤ O)
    (hBoutside : ∀ k ∉ T,
      ‖FourPoint.fourPointB x00 x01 k‖ ≤ P)
    (hB'group : ∀ k ∈ T,
      ‖FourPoint.fourPointB' x10 x11 k‖ ≤ O)
    (hB'outside : ∀ k ∉ T,
      ‖FourPoint.fourPointB' x10 x11 k‖ ≤ P)
    (hRgroup : ∀ k ∈ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q')
    (hRoutside : ∀ k ∉ S ∪ T,
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q)
    (hEarly : ∀ j : Fin N, (j.val : ℝ) + 1 < (N : ℝ) / 2 →
      (∀ k ≤ j, x10 k = x00 k) ∧
      (∀ k ≤ j, x01 k = x00 k) ∧
      (∀ k ≤ j, x11 k = x00 k))
    (hPnext : Pnext = P + (L.heads.card : ℝ) *
      (2 * R * (1 + 2 * β * ρ ^ 2) *
        (P + (μ : ℝ) * abar * O)))
    (hQnext : Qnext = Q + (L.heads.card : ℝ) *
      ((2 * R * (1 + 2 * β * ρ ^ 2)) *
          (Q + (μ : ℝ) * abar * Q') +
        10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
          (P + (μ : ℝ) * abar * O) ^ 2))
    (hQ'next : Q'next = Q' + (L.heads.card : ℝ) *
      (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
        2 * R * (1 + 2 * β * ρ ^ 2) * Q +
        13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
          O * (P + (μ : ℝ) * abar * O))) :
    (∀ j ∉ S,
      ‖causalMaskedLayerMap L x10 j - causalMaskedLayerMap L x00 j‖ ≤ Pnext) ∧
    (∀ j ∉ S,
      ‖causalMaskedLayerMap L x11 j - causalMaskedLayerMap L x01 j‖ ≤ Pnext) ∧
    (∀ j ∉ T,
      ‖causalMaskedLayerMap L x01 j - causalMaskedLayerMap L x00 j‖ ≤ Pnext) ∧
    (∀ j ∉ T,
      ‖causalMaskedLayerMap L x11 j - causalMaskedLayerMap L x10 j‖ ≤ Pnext) ∧
    (∀ j ∉ S ∪ T,
      ‖FourPoint.mixedDiff (fun x => causalMaskedLayerMap L x j)
        x00 x10 x01 x11‖ ≤ Qnext) ∧
    (∀ j ∈ S ∪ T,
      ‖FourPoint.mixedDiff (fun x => causalMaskedLayerMap L x j)
        x00 x10 x01 x11‖ ≤ Q'next) := by
  classical
  -- The layer configuration needs decidable equality in its type; finite
  -- enumeration is used only while proving the head-sum estimate.
  letI : Fintype κ := Fintype.ofFinite κ
  have hdata_at (j : Fin N) (hmid : (N : ℝ) / 2 ≤ (j.val : ℝ) + 1) :=
    causalMaskedLayer_fourPointEnvelopes_of_bounds hN j hmid L
      x00 x10 x01 x11 S T ρ P O Q Q' abar β hρ hβ hAlpha hST hB
      hx00 hx10 hx01 hx11 hRgroup hRoutside
      hAgroup hAoutside hBgroup hBoutside hB'group hB'outside
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro j hj
    have hstep := causal_masked_attention_layer_first_difference_group_bound_late
      hN j L.heads L.logits L.values x00 x10 S μ R β ρ P O abar
      hR hβ hρ hP hO hbar hV hB hAlpha hSsize hSlate hj
      hx00 hx10 hAgroup hAoutside
    rw [hPnext]
    simpa [causalMaskedLayerMap] using hstep
  · intro j hj
    have hstep := causal_masked_attention_layer_first_difference_group_bound_late
      hN j L.heads L.logits L.values x01 x11 S μ R β ρ P O abar
      hR hβ hρ hP hO hbar hV hB hAlpha hSsize hSlate hj
      hx01 hx11 hA'group hA'outside
    rw [hPnext]
    simpa [causalMaskedLayerMap] using hstep
  · intro j hj
    have hstep := causal_masked_attention_layer_first_difference_group_bound_late
      hN j L.heads L.logits L.values x00 x01 T μ R β ρ P O abar
      hR hβ hρ hP hO hbar hV hB hAlpha hTsize hTlate hj
      hx00 hx01 hBgroup hBoutside
    rw [hPnext]
    simpa [causalMaskedLayerMap] using hstep
  · intro j hj
    have hstep := causal_masked_attention_layer_first_difference_group_bound_late
      hN j L.heads L.logits L.values x10 x11 T μ R β ρ P O abar
      hR hβ hρ hP hO hbar hV hB hAlpha hTsize hTlate hj
      hx10 hx11 hB'group hB'outside
    rw [hPnext]
    simpa [causalMaskedLayerMap] using hstep
  · intro j hj
    by_cases hmid : (N : ℝ) / 2 ≤ (j.val : ℝ) + 1
    · have hstep := causal_masked_attention_layer_fourPoint_outside_compact_visible
        j L.heads L.logits L.values x00 x10 x01 x11 S T μ
        R β ρ P O Q Q' abar hR hβ hρ hP hO hQ hQ' hbar hV hB
        hSsize hTsize (by
          intro hjS
          exact hj (Finset.mem_union.mpr (Or.inl hjS)))
        (by
          intro hjT
          exact hj (Finset.mem_union.mpr (Or.inr hjT)))
        hST hRoutside (hdata_at j hmid)
      rw [hQnext]
      simpa [causalMaskedLayerMap] using hstep
    · rcases hEarly j (lt_of_not_ge hmid) with ⟨h10, h01, h11⟩
      rw [causalMaskedLayerMap_fourPoint_eq_zero_of_prefix_eq
        L j x00 x10 x01 x11 h10 h01 h11]
      rw [hQnext]
      simp only [norm_zero]
      positivity
  · intro j hj
    have hmid : (N : ℝ) / 2 ≤ (j.val : ℝ) + 1 := by
      rcases Finset.mem_union.mp hj with hjS | hjT
      · exact hSlate j hjS
      · exact hTlate j hjT
    have hstep := causal_masked_attention_layer_fourPoint_group_compact_visible
      j L.heads L.logits L.values x00 x10 x01 x11 S T μ
      R β ρ P O Q Q' abar hR hβ hρ hP hO hQ hQ' hbar hPO hsmall
      hV hB hSsize hTsize hj hST hRgroup (hdata_at j hmid)
    rw [hQ'next]
    simpa [causalMaskedLayerMap] using hstep

-- The proof derives the computational head instance from `Finite κ` locally.
set_option linter.style.haveILetI false in
/-- One causal layer advances the actual finite positional envelopes used by
Lemma 7.2. The group-direction envelope is `O = 2ρ`, obtained from the
corner-radius bounds; `P`, `Q`, and `Q'` are the current envelopes themselves. -/
theorem causalMaskedLayer_fourPoint_envelope_step
    [CompleteSpace E] {N : ℕ} (hN : 0 < N)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (L : CausalMaskedLayerConfig E N κ)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N)) (μ : ℕ)
    (R β ρ abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ) (hbar : 0 ≤ abar)
    (hsmall : (μ : ℝ) * abar ≤ 1)
    (hV : ∀ h ∈ L.heads, ‖L.values h‖ ≤ R)
    (hB : ∀ h ∈ L.heads, ‖L.logits h‖ ≤ β)
    (hAlpha : 2 * Real.exp (2 * β * ρ ^ 2) / (N : ℝ) ≤ abar)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hSlate : ∀ k ∈ S, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hTlate : ∀ k ∈ T, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hST : Disjoint S T)
    (hx00 : ∀ k, ‖x00 k‖ ≤ ρ) (hx10 : ∀ k, ‖x10 k‖ ≤ ρ)
    (hx01 : ∀ k, ‖x01 k‖ ≤ ρ) (hx11 : ∀ k, ‖x11 k‖ ≤ ρ)
    (hEarly : ∀ j : Fin N, (j.val : ℝ) + 1 < (N : ℝ) / 2 →
      (∀ k ≤ j, x10 k = x00 k) ∧
      (∀ k ≤ j, x01 k = x00 k) ∧
      (∀ k ≤ j, x11 k = x00 k)) :
    let P := causalFourPointP S T x00 x10 x01 x11
    let Q := causalFourPointQ S T x00 x10 x01 x11
    let Q' := causalFourPointQ' S T x00 x10 x01 x11
    let O := 2 * ρ
    causalFourPointP S T
        (causalMaskedLayerMap L x00) (causalMaskedLayerMap L x10)
        (causalMaskedLayerMap L x01) (causalMaskedLayerMap L x11) ≤
      P + (L.heads.card : ℝ) *
        (2 * R * (1 + 2 * β * ρ ^ 2) *
          (P + (μ : ℝ) * abar * O)) ∧
    causalFourPointQ S T
        (causalMaskedLayerMap L x00) (causalMaskedLayerMap L x10)
        (causalMaskedLayerMap L x01) (causalMaskedLayerMap L x11) ≤
      Q + (L.heads.card : ℝ) *
        ((2 * R * (1 + 2 * β * ρ ^ 2)) *
            (Q + (μ : ℝ) * abar * Q') +
          10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
            (P + (μ : ℝ) * abar * O) ^ 2) ∧
    causalFourPointQ' S T
        (causalMaskedLayerMap L x00) (causalMaskedLayerMap L x10)
        (causalMaskedLayerMap L x01) (causalMaskedLayerMap L x11) ≤
      Q' + (L.heads.card : ℝ) *
        (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
          2 * R * (1 + 2 * β * ρ ^ 2) * Q +
          13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
            O * (P + (μ : ℝ) * abar * O)) := by
  classical
  -- The layer configuration needs decidable equality in its type; finite
  -- enumeration is used only while proving the head-sum estimate.
  letI : Fintype κ := Fintype.ofFinite κ
  dsimp
  let P := causalFourPointP S T x00 x10 x01 x11
  let Q := causalFourPointQ S T x00 x10 x01 x11
  let Q' := causalFourPointQ' S T x00 x10 x01 x11
  let O := 2 * ρ
  have hscalar := causalFourPointScalars_nonneg S T x00 x10 x01 x11
  rcases hscalar with ⟨hP, hQ, hQ'⟩
  have hO : 0 ≤ O := by dsimp [O]; positivity
  have hPO : P ≤ O := by
    dsimp [P, O]
    exact causalFourPointP_le_two_radius hN ρ S T x00 x10 x01 x11
      hx00 hx10 hx01 hx11
  have hdirs := causalFourPoint_directions_le_two_radius ρ
    x00 x10 x01 x11 hx00 hx10 hx01 hx11
  rcases hdirs with ⟨hAall, hA'all, hBall, hB'all⟩
  have hpos := causalFourPointScalars_bound_positions S T x00 x10 x01 x11
  rcases hpos with ⟨hAout, hA'out, hBout, hB'out, hRout, hRgroup⟩
  let Pnext := P + (L.heads.card : ℝ) *
    (2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O))
  let Qnext := Q + (L.heads.card : ℝ) *
    ((2 * R * (1 + 2 * β * ρ ^ 2)) * (Q + (μ : ℝ) * abar * Q') +
      10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        (P + (μ : ℝ) * abar * O) ^ 2)
  let Q'next := Q' + (L.heads.card : ℝ) *
    (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
      2 * R * (1 + 2 * β * ρ ^ 2) * Q +
      13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        O * (P + (μ : ℝ) * abar * O))
  have hPnext_nonneg : 0 ≤ Pnext := by
    dsimp [Pnext]
    positivity
  have hQnext_nonneg : 0 ≤ Qnext := by
    dsimp [Qnext]
    positivity
  have hQ'next_nonneg : 0 ≤ Q'next := by
    dsimp [Q'next]
    positivity
  have hstep := causalMaskedLayer_fourPoint_scalar_step
    hN L x00 x10 x01 x11 S T μ R β ρ P O Q Q' abar Pnext Qnext Q'next
    hR hβ hρ hP hO hQ hQ' hbar hPO hsmall hV hB hAlpha hSsize hTsize
    hSlate hTlate hST hx00 hx10 hx01 hx11
    (fun k hk => hAall k) hAout
    (fun k hk => hA'all k) hA'out
    (fun k hk => hBall k) hBout
    (fun k hk => hB'all k) hB'out hRgroup hRout hEarly
    rfl rfl rfl
  rcases hstep with ⟨hP0, hP1, hP2, hP3, hQ0, hQ'0⟩
  refine ⟨?_, ?_, ?_⟩
  · unfold causalFourPointP
    apply max_le
    · apply max_le
      · exact causalPositionEnvelope_le _ _ Pnext hPnext_nonneg hP0
      · exact causalPositionEnvelope_le _ _ Pnext hPnext_nonneg hP1
    · apply max_le
      · exact causalPositionEnvelope_le _ _ Pnext hPnext_nonneg hP2
      · exact causalPositionEnvelope_le _ _ Pnext hPnext_nonneg hP3
  · unfold causalFourPointQ
    apply causalPositionEnvelope_le _ _ Qnext hQnext_nonneg
    intro j hj
    have hEq : FourPoint.fourPointR
        (causalMaskedLayerMap L x00) (causalMaskedLayerMap L x10)
        (causalMaskedLayerMap L x01) (causalMaskedLayerMap L x11) j =
        FourPoint.mixedDiff (fun x => causalMaskedLayerMap L x j)
          x00 x10 x01 x11 := by
      simp [FourPoint.mixedDiff, FourPoint.fourPointR,
        FourPoint.upperIncrement]
      abel
    rw [hEq]
    exact hQ0 j hj
  · unfold causalFourPointQ'
    apply causalPositionEnvelope_le _ _ Q'next hQ'next_nonneg
    intro j hj
    have hEq : FourPoint.fourPointR
        (causalMaskedLayerMap L x00) (causalMaskedLayerMap L x10)
        (causalMaskedLayerMap L x01) (causalMaskedLayerMap L x11) j =
        FourPoint.mixedDiff (fun x => causalMaskedLayerMap L x j)
          x00 x10 x01 x11 := by
      simp [FourPoint.mixedDiff, FourPoint.fourPointR,
        FourPoint.upperIncrement]
      abel
    rw [hEq]
    exact hQ'0 j hj

/-- The actual scalar envelopes along the four causal network trajectories. -/
noncomputable def causalNetworkFourPointP {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E) (n : ℕ) : ℝ :=
  causalFourPointP S T
    (causalMaskedNetworkState layers x00 n)
    (causalMaskedNetworkState layers x10 n)
    (causalMaskedNetworkState layers x01 n)
    (causalMaskedNetworkState layers x11 n)

noncomputable def causalNetworkFourPointQ {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E) (n : ℕ) : ℝ :=
  causalFourPointQ S T
    (causalMaskedNetworkState layers x00 n)
    (causalMaskedNetworkState layers x10 n)
    (causalMaskedNetworkState layers x01 n)
    (causalMaskedNetworkState layers x11 n)

noncomputable def causalNetworkFourPointQ' {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E) (n : ℕ) : ℝ :=
  causalFourPointQ' S T
    (causalMaskedNetworkState layers x00 n)
    (causalMaskedNetworkState layers x10 n)
    (causalMaskedNetworkState layers x01 n)
    (causalMaskedNetworkState layers x11 n)

/-- Apply the published scalar induction to the actual finite positional
envelopes of a causal network. The three one-layer inequalities are supplied
by `causalMaskedLayer_fourPoint_envelope_step` at each depth. -/
theorem causalNetwork_actual_envelopes_propagate
    {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (μ : ℕ) (abar : ℝ) (R β ρ : ℕ → ℝ)
    (hbar : 0 ≤ abar) (hsmall : (μ : ℝ) * abar ≤ 1)
    (hR : ∀ n, 0 ≤ R n) (hβ : ∀ n, 0 ≤ β n)
    (hρ : ∀ n, 0 ≤ ρ n)
    (hPzero : causalNetworkFourPointP layers S T x00 x10 x01 x11 0 = 0)
    (hQzero : causalNetworkFourPointQ layers S T x00 x10 x01 x11 0 = 0)
    (hQ'zero : causalNetworkFourPointQ' layers S T x00 x10 x01 x11 0 = 0)
    (hPstep : ∀ n,
      causalNetworkFourPointP layers S T x00 x10 x01 x11 (n + 1) ≤
        causalNetworkFourPointP layers S T x00 x10 x01 x11 n +
          ((layers n).heads.card : ℝ) *
            (2 * R n * (1 + 2 * β n * ρ n ^ 2) *
              (causalNetworkFourPointP layers S T x00 x10 x01 x11 n +
                (μ : ℝ) * abar * (2 * ρ n))))
    (hQstep : ∀ n,
      causalNetworkFourPointQ layers S T x00 x10 x01 x11 (n + 1) ≤
        causalNetworkFourPointQ layers S T x00 x10 x01 x11 n +
          ((layers n).heads.card : ℝ) *
            ((2 * R n * (1 + 2 * β n * ρ n ^ 2)) *
                (causalNetworkFourPointQ layers S T x00 x10 x01 x11 n +
                  (μ : ℝ) * abar *
                    causalNetworkFourPointQ' layers S T x00 x10 x01 x11 n) +
              10 * (4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2)) *
                (causalNetworkFourPointP layers S T x00 x10 x01 x11 n +
                  (μ : ℝ) * abar * (2 * ρ n)) ^ 2))
    (hQ'step : ∀ n,
      causalNetworkFourPointQ' layers S T x00 x10 x01 x11 (n + 1) ≤
        causalNetworkFourPointQ' layers S T x00 x10 x01 x11 n +
          ((layers n).heads.card : ℝ) *
            (4 * R n * (1 + 2 * β n * ρ n ^ 2) *
                causalNetworkFourPointQ' layers S T x00 x10 x01 x11 n +
              2 * R n * (1 + 2 * β n * ρ n ^ 2) *
                causalNetworkFourPointQ layers S T x00 x10 x01 x11 n +
              13 * (4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2)) *
                (2 * ρ n) *
                (causalNetworkFourPointP layers S T x00 x10 x01 x11 n +
                  (μ : ℝ) * abar * (2 * ρ n)))) :
    ∀ n,
      causalNetworkFourPointP layers S T x00 x10 x01 x11 n ≤
        (layerRecurrenceSequence
          (fun n => ((layers n).heads.card : ℝ))
          (fun n => 4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * ρ n) n).1 * ((μ : ℝ) * abar) ∧
      causalNetworkFourPointQ' layers S T x00 x10 x01 x11 n ≤
        (layerRecurrenceSequence
          (fun n => ((layers n).heads.card : ℝ))
          (fun n => 4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * ρ n) n).2.1 * ((μ : ℝ) * abar) ∧
      causalNetworkFourPointQ layers S T x00 x10 x01 x11 n ≤
        (layerRecurrenceSequence
          (fun n => ((layers n).heads.card : ℝ))
          (fun n => 4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * ρ n) n).2.2 * ((μ : ℝ) * abar) ^ 2 := by
  let H : ℕ → ℝ := fun n => ((layers n).heads.card : ℝ)
  let K : ℕ → ℝ := fun n =>
    4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2)
  let K' : ℕ → ℝ := fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2)
  let O : ℕ → ℝ := fun n => 2 * ρ n
  let P : ℕ → ℝ := causalNetworkFourPointP layers S T x00 x10 x01 x11
  let Q : ℕ → ℝ := causalNetworkFourPointQ layers S T x00 x10 x01 x11
  let Q' : ℕ → ℝ := causalNetworkFourPointQ' layers S T x00 x10 x01 x11
  have hH : ∀ n, 0 ≤ H n := by
    intro n
    dsimp [H]
    positivity
  have hK : ∀ n, 0 ≤ K n := by
    intro n
    have hRn := hR n
    have hβn := hβ n
    have hρn := hρ n
    dsimp [K]
    positivity
  have hK' : ∀ n, 0 ≤ K' n := by
    intro n
    have hRn := hR n
    have hβn := hβ n
    dsimp [K']
    positivity
  have hO : ∀ n, 0 ≤ O n := by
    intro n
    have hρn := hρ n
    dsimp [O]
    positivity
  have hscalars : ∀ n, 0 ≤ P n ∧ 0 ≤ Q n ∧ 0 ≤ Q' n := by
    intro n
    exact causalFourPointScalars_nonneg S T
      (causalMaskedNetworkState layers x00 n)
      (causalMaskedNetworkState layers x10 n)
      (causalMaskedNetworkState layers x01 n)
      (causalMaskedNetworkState layers x11 n)
  have hPnonneg : ∀ n, 0 ≤ P n := fun n => (hscalars n).1
  have hQnonneg : ∀ n, 0 ≤ Q n := fun n => (hscalars n).2.1
  have hQ'nonneg : ∀ n, 0 ≤ Q' n := fun n => (hscalars n).2.2
  have hPlayer : ∀ n, P (n + 1) ≤ P n + H n * K' n * (P n + (μ : ℝ) * abar * O n) := by
    intro n
    simpa [P, H, K', O, mul_assoc] using hPstep n
  have hQlayer : ∀ n, Q (n + 1) ≤ Q n + H n *
      (K' n * (Q n + (μ : ℝ) * abar * Q' n) +
        10 * K n * (P n + (μ : ℝ) * abar * O n) ^ 2) := by
    intro n
    simpa [P, Q, Q', H, K, K', O, mul_assoc] using hQstep n
  have hQ'layer : ∀ n, Q' (n + 1) ≤ Q' n + H n *
      (2 * K' n * Q' n + K' n * Q n +
        13 * K n * O n * (P n + (μ : ℝ) * abar * O n)) := by
    intro n
    convert hQ'step n using 1
    all_goals ring
  have hresult := propagate_layer_induction ((μ : ℝ) * abar) H K K' O P Q Q'
    (by positivity) hsmall hH hK hK' hO hPnonneg hQnonneg hQ'nonneg
    hPzero hQzero hQ'zero hPlayer hQ'layer hQlayer
  simpa [P, Q, Q', H, K, K', O] using hresult

/-- Full depth-wise propagation for the actual four trajectories of a causal
attention-only network. The radius recursion and layer norm bounds discharge
the corner hypotheses; causal locality supplies early agreement at every
depth; the remaining explicit hypotheses are precisely the per-layer logit,
small-weight, group-size, and location conditions used in Lemma 7.2. -/
theorem causalNetwork_fourPoint_propagation
    [CompleteSpace E]
    {N : ℕ} (hN : 0 < N)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (μ : ℕ) (abar : ℝ) (R β ρ : ℕ → ℝ)
    (hbar : 0 ≤ abar) (hsmall : (μ : ℝ) * abar ≤ 1)
    (hR : ∀ n, 0 ≤ R n) (hβ : ∀ n, 0 ≤ β n)
    (hρ : ∀ n, 0 ≤ ρ n)
    (hV : ∀ n h, h ∈ (layers n).heads → ‖(layers n).values h‖ ≤ R n)
    (hB : ∀ n h, h ∈ (layers n).heads → ‖(layers n).logits h‖ ≤ β n)
    (hAlpha : ∀ n, 2 * Real.exp (2 * β n * ρ n ^ 2) / (N : ℝ) ≤ abar)
    (hRadiusStep : ∀ n, ρ (n + 1) = ρ n +
      ((layers n).heads.card : ℝ) * (R n * ρ n))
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
    ∀ n,
      causalNetworkFourPointP layers S T x00 x10 x01 x11 n ≤
        (layerRecurrenceSequence
          (fun n => ((layers n).heads.card : ℝ))
          (fun n => 4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * ρ n) n).1 * ((μ : ℝ) * abar) ∧
      causalNetworkFourPointQ' layers S T x00 x10 x01 x11 n ≤
        (layerRecurrenceSequence
          (fun n => ((layers n).heads.card : ℝ))
          (fun n => 4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * ρ n) n).2.1 * ((μ : ℝ) * abar) ∧
      causalNetworkFourPointQ layers S T x00 x10 x01 x11 n ≤
        (layerRecurrenceSequence
          (fun n => ((layers n).heads.card : ℝ))
          (fun n => 4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * ρ n) n).2.2 * ((μ : ℝ) * abar) ^ 2 := by
  have hzeros := causalFourPoint_initial_scalars_zero S T hST
    x00 x10 x01 x11 h10Initial h01Initial h11SInitial h11TInitial
  have hPzero : causalNetworkFourPointP layers S T x00 x10 x01 x11 0 = 0 := by
    simpa [causalNetworkFourPointP, causalMaskedNetworkState_zero,
      causalFourPointP] using hzeros.1
  have hQzero : causalNetworkFourPointQ layers S T x00 x10 x01 x11 0 = 0 := by
    simpa [causalNetworkFourPointQ, causalMaskedNetworkState_zero,
      causalFourPointQ] using hzeros.2.1
  have hQ'zero : causalNetworkFourPointQ' layers S T x00 x10 x01 x11 0 = 0 := by
    simpa [causalNetworkFourPointQ', causalMaskedNetworkState_zero,
      causalFourPointQ'] using hzeros.2.2
  have hInitialEarly : ∀ k : Fin N, (k.val : ℝ) + 1 < (N : ℝ) / 2 →
      x10 k = x00 k ∧ x01 k = x00 k ∧ x11 k = x00 k := by
    intro k hk
    have hkS : k ∉ S := by
      intro hmem
      have := hSlate k hmem
      linarith
    have hkT : k ∉ T := by
      intro hmem
      have := hTlate k hmem
      linarith
    exact ⟨h10Initial k hkS, h01Initial k hkT,
      (h11SInitial k hkS).trans (h01Initial k hkT)⟩
  have hradius00 := causalMaskedNetworkState_radius_bound
    layers x00 ρ R hR hV hRadiusStep hρ hx00
  have hradius10 := causalMaskedNetworkState_radius_bound
    layers x10 ρ R hR hV hRadiusStep hρ hx10
  have hradius01 := causalMaskedNetworkState_radius_bound
    layers x01 ρ R hR hV hRadiusStep hρ hx01
  have hradius11 := causalMaskedNetworkState_radius_bound
    layers x11 ρ R hR hV hRadiusStep hρ hx11
  have hPstep : ∀ n,
      causalNetworkFourPointP layers S T x00 x10 x01 x11 (n + 1) ≤
        causalNetworkFourPointP layers S T x00 x10 x01 x11 n +
          ((layers n).heads.card : ℝ) *
            (2 * R n * (1 + 2 * β n * ρ n ^ 2) *
              (causalNetworkFourPointP layers S T x00 x10 x01 x11 n +
                (μ : ℝ) * abar * (2 * ρ n))) := by
    intro n
    have hEarly := causalMaskedNetworkState_fourPoint_early_agreement
      layers x00 x10 x01 x11 hInitialEarly n
    have hstep := causalMaskedLayer_fourPoint_envelope_step hN (layers n)
      (causalMaskedNetworkState layers x00 n)
      (causalMaskedNetworkState layers x10 n)
      (causalMaskedNetworkState layers x01 n)
      (causalMaskedNetworkState layers x11 n) S T μ
      (R n) (β n) (ρ n) abar (hR n) (hβ n) (hρ n) hbar hsmall
      (hV n) (hB n) (hAlpha n) hSsize hTsize hSlate hTlate hST
      (hradius00 n) (hradius10 n) (hradius01 n) (hradius11 n)
      (fun j hj => ⟨(hEarly j hj).1, (hEarly j hj).2.1,
        (hEarly j hj).2.2⟩)
    simpa [causalNetworkFourPointP, causalMaskedNetworkState_succ] using hstep.1
  have hQstep : ∀ n,
      causalNetworkFourPointQ layers S T x00 x10 x01 x11 (n + 1) ≤
        causalNetworkFourPointQ layers S T x00 x10 x01 x11 n +
          ((layers n).heads.card : ℝ) *
            ((2 * R n * (1 + 2 * β n * ρ n ^ 2)) *
                (causalNetworkFourPointQ layers S T x00 x10 x01 x11 n +
                  (μ : ℝ) * abar *
                    causalNetworkFourPointQ' layers S T x00 x10 x01 x11 n) +
              10 * (4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2)) *
                (causalNetworkFourPointP layers S T x00 x10 x01 x11 n +
                  (μ : ℝ) * abar * (2 * ρ n)) ^ 2) := by
    intro n
    have hEarly := causalMaskedNetworkState_fourPoint_early_agreement
      layers x00 x10 x01 x11 hInitialEarly n
    have hstep := causalMaskedLayer_fourPoint_envelope_step hN (layers n)
      (causalMaskedNetworkState layers x00 n)
      (causalMaskedNetworkState layers x10 n)
      (causalMaskedNetworkState layers x01 n)
      (causalMaskedNetworkState layers x11 n) S T μ
      (R n) (β n) (ρ n) abar (hR n) (hβ n) (hρ n) hbar hsmall
      (hV n) (hB n) (hAlpha n) hSsize hTsize hSlate hTlate hST
      (hradius00 n) (hradius10 n) (hradius01 n) (hradius11 n)
      (fun j hj => ⟨(hEarly j hj).1, (hEarly j hj).2.1,
        (hEarly j hj).2.2⟩)
    simpa [causalNetworkFourPointQ, causalNetworkFourPointQ',
      causalNetworkFourPointP, causalMaskedNetworkState_succ] using hstep.2.1
  have hQ'step : ∀ n,
      causalNetworkFourPointQ' layers S T x00 x10 x01 x11 (n + 1) ≤
        causalNetworkFourPointQ' layers S T x00 x10 x01 x11 n +
          ((layers n).heads.card : ℝ) *
            (4 * R n * (1 + 2 * β n * ρ n ^ 2) *
                causalNetworkFourPointQ' layers S T x00 x10 x01 x11 n +
              2 * R n * (1 + 2 * β n * ρ n ^ 2) *
                causalNetworkFourPointQ layers S T x00 x10 x01 x11 n +
              13 * (4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2)) *
                (2 * ρ n) *
                (causalNetworkFourPointP layers S T x00 x10 x01 x11 n +
                  (μ : ℝ) * abar * (2 * ρ n))) := by
    intro n
    have hEarly := causalMaskedNetworkState_fourPoint_early_agreement
      layers x00 x10 x01 x11 hInitialEarly n
    have hstep := causalMaskedLayer_fourPoint_envelope_step hN (layers n)
      (causalMaskedNetworkState layers x00 n)
      (causalMaskedNetworkState layers x10 n)
      (causalMaskedNetworkState layers x01 n)
      (causalMaskedNetworkState layers x11 n) S T μ
      (R n) (β n) (ρ n) abar (hR n) (hβ n) (hρ n) hbar hsmall
      (hV n) (hB n) (hAlpha n) hSsize hTsize hSlate hTlate hST
      (hradius00 n) (hradius10 n) (hradius01 n) (hradius11 n)
      (fun j hj => ⟨(hEarly j hj).1, (hEarly j hj).2.1,
        (hEarly j hj).2.2⟩)
    simpa [causalNetworkFourPointQ, causalNetworkFourPointQ',
      causalNetworkFourPointP, causalMaskedNetworkState_succ] using hstep.2.2
  exact causalNetwork_actual_envelopes_propagate
    layers S T x00 x10 x01 x11 μ abar R β ρ hbar hsmall hR hβ hρ
    hPzero hQzero hQ'zero hPstep hQstep hQ'step

/-- At any answer position outside the edited groups, the network's mixed
difference is controlled by the `Q` component of the propagated envelope. -/
theorem causalNetwork_answer_mixedDiff_bound
    {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (star : Fin N) (n : ℕ) (Qbound : ℝ)
    (hstar : star ∉ S ∪ T)
    (hQbound : causalNetworkFourPointQ layers S T x00 x10 x01 x11 n ≤ Qbound) :
    ‖FourPoint.mixedDiff
      (fun x => causalMaskedNetworkState layers x n star)
      x00 x10 x01 x11‖ ≤ Qbound := by
  have hpositions := causalFourPointScalars_bound_positions S T
    (causalMaskedNetworkState layers x00 n)
    (causalMaskedNetworkState layers x10 n)
    (causalMaskedNetworkState layers x01 n)
    (causalMaskedNetworkState layers x11 n)
  have hR := hpositions.2.2.2.2.1 star hstar
  have hEq : FourPoint.fourPointR
      (causalMaskedNetworkState layers x00 n)
      (causalMaskedNetworkState layers x10 n)
      (causalMaskedNetworkState layers x01 n)
      (causalMaskedNetworkState layers x11 n) star =
      FourPoint.mixedDiff
        (fun x => causalMaskedNetworkState layers x n star)
        x00 x10 x01 x11 := by
    simp [FourPoint.fourPointR, FourPoint.mixedDiff,
      FourPoint.upperIncrement]
    abel
  rw [← hEq]
  exact hR.trans hQbound

/-- Four signed margin inequalities force a large mixed difference. This is
the cancellation step in Theorem 7: all first-order effects disappear before
the propagated `Q` bound is applied. -/
theorem fourPoint_margin_le_half_mixedNorm {E : Type*}
    {X : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (G : X → E) (x00 x10 x01 x11 : X)
    (w : E →L[ℝ] ℝ) (γ : ℝ)
    (hw : ‖w‖ ≤ 2)
    (h00 : γ ≤ w (G x00))
    (h10 : w (G x10) ≤ -γ)
    (h01 : w (G x01) ≤ -γ)
    (h11 : γ ≤ w (G x11)) :
    γ ≤ (1 / 2 : ℝ) *
      ‖FourPoint.mixedDiff G x00 x10 x01 x11‖ := by
  have hlinear :
      w (FourPoint.mixedDiff G x00 x10 x01 x11) =
        FourPoint.mixedDiff (fun x => w (G x)) x00 x10 x01 x11 := by
    simp [FourPoint.mixedDiff, map_sub]
  have hfour : 4 * γ ≤ w (FourPoint.mixedDiff G x00 x10 x01 x11) := by
    rw [hlinear]
    simp only [FourPoint.mixedDiff]
    linarith
  have hnorm := w.le_opNorm (FourPoint.mixedDiff G x00 x10 x01 x11)
  have hbound :
      ‖w (FourPoint.mixedDiff G x00 x10 x01 x11)‖ ≤
        2 * ‖FourPoint.mixedDiff G x00 x10 x01 x11‖ := by
    calc
      _ ≤ ‖w‖ * ‖FourPoint.mixedDiff G x00 x10 x01 x11‖ := hnorm
      _ ≤ 2 * ‖FourPoint.mixedDiff G x00 x10 x01 x11‖ :=
        mul_le_mul_of_nonneg_right hw (norm_nonneg _)
  have hreal :
      w (FourPoint.mixedDiff G x00 x10 x01 x11) ≤
        ‖w (FourPoint.mixedDiff G x00 x10 x01 x11)‖ := le_abs_self _
  nlinarith

/-- The length condition in Theorem 7 implies the small-weight condition for
the two edited groups (`μ = 2`). -/
theorem twoHop_alpha_small_of_length {N : ℕ} (hN : 0 < N)
    (Delta : ℝ) (hLength : 4 * Real.exp Delta ≤ (N : ℝ)) :
    (2 : ℝ) * (2 * Real.exp Delta / (N : ℝ)) ≤ 1 := by
  have hNpos : 0 < (N : ℝ) := by exact_mod_cast hN
  calc
    (2 : ℝ) * (2 * Real.exp Delta / (N : ℝ)) =
        (4 * Real.exp Delta) / (N : ℝ) := by ring
    _ ≤ 1 := (div_le_one hNpos).2 hLength

/-- A uniform logit-range bound `2βₙρₙ² ≤ Δmax` yields the per-layer
causal attention bound with `abar = 2 exp(Δmax)/N`. -/
theorem twoHop_causal_alpha_bound {N : ℕ} (hN : 0 < N)
    (Delta : ℝ) (β ρ : ℕ → ℝ)
    (hDelta : ∀ n, 2 * β n * ρ n ^ 2 ≤ Delta) :
    ∀ n, 2 * Real.exp (2 * β n * ρ n ^ 2) / (N : ℝ) ≤
      2 * Real.exp Delta / (N : ℝ) := by
  intro n
  have hNpos : 0 < (N : ℝ) := by exact_mod_cast hN
  have hexp : Real.exp (2 * β n * ρ n ^ 2) ≤ Real.exp Delta :=
    Real.exp_le_exp.mpr (hDelta n)
  have hnum : 2 * Real.exp (2 * β n * ρ n ^ 2) ≤ 2 * Real.exp Delta := by
    nlinarith [Real.exp_pos (2 * β n * ρ n ^ 2)]
  exact div_le_div_of_nonneg_right hnum (le_of_lt hNpos)

/-- Final algebraic form of the attention-only two-hop margin estimate. The
input `hQbound` is the `Q_L` consequence of
`causalNetwork_fourPoint_propagation` with `μ = 2`. -/
theorem twoHop_margin_bound_from_propagation
    {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (star : Fin N) (L : ℕ) (w : E →L[ℝ] ℝ)
    (gamma Delta abar theta : ℝ)
    (hN : 0 < N)
    (hAbar : abar = 2 * Real.exp Delta / (N : ℝ))
    (hstar : star ∉ S ∪ T)
    (hQbound : causalNetworkFourPointQ layers S T x00 x10 x01 x11 L ≤
      theta * ((2 : ℝ) * abar) ^ 2)
    (hw : ‖w‖ ≤ 2)
    (h00 : gamma ≤ w (causalMaskedNetworkState layers x00 L star))
    (h10 : w (causalMaskedNetworkState layers x10 L star) ≤ -gamma)
    (h01 : w (causalMaskedNetworkState layers x01 L star) ≤ -gamma)
    (h11 : gamma ≤ w (causalMaskedNetworkState layers x11 L star)) :
    gamma ≤ 8 * theta * Real.exp (2 * Delta) / (N : ℝ) ^ 2 := by
  have hmixed := causalNetwork_answer_mixedDiff_bound layers S T
    x00 x10 x01 x11 star L (theta * ((2 : ℝ) * abar) ^ 2)
    hstar hQbound
  have hmargin := fourPoint_margin_le_half_mixedNorm
    (fun x => causalMaskedNetworkState layers x L star)
    x00 x10 x01 x11 w gamma hw h00 h10 h01 h11
  calc
    gamma ≤ (1 / 2 : ℝ) *
        ‖FourPoint.mixedDiff
          (fun x => causalMaskedNetworkState layers x L star)
          x00 x10 x01 x11‖ := hmargin
    _ ≤ (1 / 2 : ℝ) * (theta * ((2 : ℝ) * abar) ^ 2) :=
      mul_le_mul_of_nonneg_left hmixed (by norm_num)
    _ = 8 * theta * Real.exp (2 * Delta) / (N : ℝ) ^ 2 := by
      rw [hAbar]
      have hNne : (N : ℝ) ≠ 0 := ne_of_gt (by exact_mod_cast hN)
      field_simp [hNne]
      rw [pow_two]
      rw [← Real.exp_add]
      have hDelta : Delta + Delta = 2 * Delta := by ring
      rw [hDelta]
      ring

/-- Decoder-side propagation-plus-margin theorem for a specified four-corner
input family. It instantiates network propagation with two edited groups
(`μ = 2`), derives the causal weight and smallness bounds from `Δmax`, and
closes with the four-margin cancellation argument. The pointer-chasing input
construction and the encoder variant are separate from this conditional
four-corner theorem. -/
theorem twoHop_attention_only_margin_bound
    [CompleteSpace E]
    {N : ℕ} (hN : 0 < N)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E N κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (star : Fin N) (L : ℕ) (w : E →L[ℝ] ℝ)
    (gamma Delta : ℝ) (R β ρ : ℕ → ℝ)
    (hLength : 4 * Real.exp Delta ≤ (N : ℝ))
    (hDelta : ∀ n, 2 * β n * ρ n ^ 2 ≤ Delta)
    (hR : ∀ n, 0 ≤ R n) (hβ : ∀ n, 0 ≤ β n)
    (hρ : ∀ n, 0 ≤ ρ n)
    (hV : ∀ n h, h ∈ (layers n).heads → ‖(layers n).values h‖ ≤ R n)
    (hB : ∀ n h, h ∈ (layers n).heads → ‖(layers n).logits h‖ ≤ β n)
    (hRadiusStep : ∀ n, ρ (n + 1) = ρ n +
      ((layers n).heads.card : ℝ) * (R n * ρ n))
    (hx00 : ∀ k, ‖x00 k‖ ≤ ρ 0) (hx10 : ∀ k, ‖x10 k‖ ≤ ρ 0)
    (hx01 : ∀ k, ‖x01 k‖ ≤ ρ 0) (hx11 : ∀ k, ‖x11 k‖ ≤ ρ 0)
    (h10Initial : ∀ k ∉ S, x10 k = x00 k)
    (h01Initial : ∀ k ∉ T, x01 k = x00 k)
    (h11SInitial : ∀ k ∉ S, x11 k = x01 k)
    (h11TInitial : ∀ k ∉ T, x11 k = x10 k)
    (hSsize : S.card ≤ 2) (hTsize : T.card ≤ 2)
    (hSlate : ∀ k ∈ S, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hTlate : ∀ k ∈ T, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hST : Disjoint S T) (hstar : star ∉ S ∪ T)
    (hw : ‖w‖ ≤ 2)
    (h00 : gamma ≤ w (causalMaskedNetworkState layers x00 L star))
    (h10 : w (causalMaskedNetworkState layers x10 L star) ≤ -gamma)
    (h01 : w (causalMaskedNetworkState layers x01 L star) ≤ -gamma)
    (h11 : gamma ≤ w (causalMaskedNetworkState layers x11 L star)) :
    gamma ≤ 8 *
      (layerRecurrenceSequence
        (fun n => ((layers n).heads.card : ℝ))
        (fun n => 4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2))
        (fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2))
        (fun n => 2 * ρ n) L).2.2 *
      Real.exp (2 * Delta) / (N : ℝ) ^ 2 := by
  let abar : ℝ := 2 * Real.exp Delta / (N : ℝ)
  have hNpos : 0 < (N : ℝ) := by exact_mod_cast hN
  have hbar : 0 ≤ abar := by
    dsimp [abar]
    positivity
  have hsmall : (2 : ℝ) * abar ≤ 1 := by
    dsimp [abar]
    exact twoHop_alpha_small_of_length hN Delta hLength
  have hAlpha := twoHop_causal_alpha_bound hN Delta β ρ hDelta
  have hprop := causalNetwork_fourPoint_propagation hN layers S T
    x00 x10 x01 x11 2 abar R β ρ hbar hsmall hR hβ hρ hV hB hAlpha
    hRadiusStep hx00 hx10 hx01 hx11
    h10Initial h01Initial h11SInitial h11TInitial
    hSsize hTsize hSlate hTlate hST
  let theta := (layerRecurrenceSequence
    (fun n => ((layers n).heads.card : ℝ))
    (fun n => 4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2))
    (fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2))
    (fun n => 2 * ρ n) L).2.2
  have hQbound : causalNetworkFourPointQ layers S T x00 x10 x01 x11 L ≤
      theta * ((2 : ℝ) * abar) ^ 2 := by
    simpa [theta] using (hprop L).2.2
  have hfinal := twoHop_margin_bound_from_propagation
    layers S T x00 x10 x01 x11 star L w gamma Delta abar theta hN
    (by rfl) hstar hQbound hw h00 h10 h01 h11
  simpa [theta] using hfinal

/-- The constants in the concrete causal-layer step are exactly those used
by `propagate_layer_induction`: head count is `H`, the quadratic coefficient
is `K`, the linear coefficient is `K'`, and the paper's small parameter is
`μ * abar`. -/
theorem causalLayer_recurrence_coefficients
    {κ : Type*}
    (heads : Finset κ) (R β ρ P O Q Q' abar : ℝ) (μ : ℕ) :
    let H : ℝ := (heads.card : ℝ)
    let K : ℝ := 4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)
    let K' : ℝ := 2 * R * (1 + 2 * β * ρ ^ 2)
    let a : ℝ := (μ : ℝ) * abar
    (P + H * K' * (P + a * O) =
      P + (heads.card : ℝ) *
        (2 * R * (1 + 2 * β * ρ ^ 2) *
          (P + (μ : ℝ) * abar * O))) ∧
    (Q + H * (K' * (Q + a * Q') + 10 * K * (P + a * O) ^ 2) =
      Q + (heads.card : ℝ) *
        ((2 * R * (1 + 2 * β * ρ ^ 2)) *
          (Q + (μ : ℝ) * abar * Q') +
          10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
            (P + (μ : ℝ) * abar * O) ^ 2)) ∧
    (Q' + H * (2 * K' * Q' + K' * Q +
        13 * K * O * (P + a * O)) =
      Q' + (heads.card : ℝ) *
        (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
          2 * R * (1 + 2 * β * ρ ^ 2) * Q +
          13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
            O * (P + (μ : ℝ) * abar * O))) := by
  dsimp
  constructor
  · ring_nf
  · constructor <;> ring_nf

end AttentionHead

end
