/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Math.AttentionHead.MaskedSoftmax

/-!
# Four pointer-chasing inputs

The four pointer tables used in the two-hop construction differ only on the
two prescribed update groups. This module isolates that combinatorial fact
from the attention estimates.
-/

public section

namespace AttentionHead

variable {ι : Type*} [DecidableEq ι]
variable {E : Type*}

/-- A pointer-chasing input token is either a position/value pair or the
query token carrying the start position. -/
inductive PCToken (n : ℕ) where
  | pair (position value : Fin n)
  | start (position : Fin n)
  deriving DecidableEq

/-- Encode the token table for `π` in the first `n` slots and put the query
token at the final slot. The embedding is intentionally arbitrary, as in the
paper's task definition. -/
def pcInputState {n : ℕ} (embed : PCToken n → E)
    (π : Fin n → Fin n) (s : Fin n) : Fin (n + 1) → E :=
  Fin.lastCases (embed (.start s)) (fun j => embed (.pair j (π j)))

/-- At an ordinary position, the input state contains precisely the token
whose second component is the pointer value. -/
@[simp]
theorem pcInputState_at_castSucc {n : ℕ} (embed : PCToken n → E)
    (π : Fin n → Fin n) (s j : Fin n) :
    pcInputState embed π s j.castSucc = embed (.pair j (π j)) := by
  simp [pcInputState]

/-- The final position always contains the same query token when the start
position is fixed. -/
@[simp]
theorem pcInputState_at_last {n : ℕ} (embed : PCToken n → E)
    (π : Fin n → Fin n) (s : Fin n) :
    pcInputState embed π s (Fin.last n) = embed (.start s) := by
  simp [pcInputState]

/-- Pointwise equality of pointer values gives equality of the encoded token
states at that position. -/
theorem pcInputState_eq_at_castSucc {n : ℕ} (embed : PCToken n → E)
    {π π' : Fin n → Fin n} (s j : Fin n) (h : π j = π' j) :
    pcInputState embed π s j.castSucc = pcInputState embed π' s j.castSucc := by
  simp [h]

/-- If pointer tables agree off `S`, their embedded inputs agree off the
corresponding ordinary token positions. The query token is unchanged. -/
theorem pcInputState_eqOutside (n : ℕ) (embed : PCToken n → E)
    {π π' : Fin n → Fin n} (s : Fin n) (S : Set (Fin n))
    (hπ : ∀ j, j ∉ S → π j = π' j) :
    pcInputState embed π s (Fin.last n) =
        pcInputState embed π' s (Fin.last n) ∧
      ∀ j, j ∉ S →
        pcInputState embed π s j.castSucc = pcInputState embed π' s j.castSucc := by
  constructor
  · simp
  · intro j hj
    exact pcInputState_eq_at_castSucc embed s j (hπ j hj)

/-- Equality of two tables away from a designated set of positions. -/
def EqOutside (S : Set ι) (f g : ι → ι) : Prop :=
  ∀ i, i ∉ S → f i = g i

/-- The first pointer table: `s ↦ t₁`, `t₁ ↦ c₁`, `t₂ ↦ c₃`. -/
def pcBase (π : ι → ι) (s t₁ t₂ : ι) (c₁ c₃ : ι) : ι → ι :=
  Function.update (Function.update (Function.update π s t₁) t₁ c₁) t₂ c₃

/-- Change the pointer at `s` from `t₁` to `t₂`. -/
def pcSwitchS (π : ι → ι) (s t₁ t₂ : ι) (c₁ c₃ : ι) : ι → ι :=
  Function.update (pcBase π s t₁ t₂ c₁ c₃) s t₂

/-- Swap the two targets stored at `t₁` and `t₂`. -/
def pcSwitchT (π : ι → ι) (s t₁ t₂ : ι) (c₁ c₃ : ι) : ι → ι :=
  Function.update (Function.update (Function.update π s t₁) t₁ c₃) t₂ c₁

/-- The fourth corner switches both the pointer at `s` and the two targets. -/
def pcSwitchST (π : ι → ι) (s t₁ t₂ : ι) (c₁ c₃ : ι) : ι → ι :=
  Function.update (pcSwitchT π s t₁ t₂ c₁ c₃) s t₂

/-- The `S`-switch changes no pointer outside `{s}`. -/
theorem pcSwitchS_eqOutside (π : ι → ι) (s t₁ t₂ : ι) (c₁ c₃ : ι) :
    EqOutside {s} (pcSwitchS π s t₁ t₂ c₁ c₃) (pcBase π s t₁ t₂ c₁ c₃) := by
  intro i hi
  have his : i ≠ s := by simpa using hi
  simp [pcSwitchS, pcBase, Function.update, his]

/-- The `T`-switch changes no pointer outside `{t₁,t₂}`. -/
theorem pcSwitchT_eqOutside (π : ι → ι) (s t₁ t₂ : ι) (c₁ c₃ : ι) :
    EqOutside {t₁, t₂} (pcSwitchT π s t₁ t₂ c₁ c₃) (pcBase π s t₁ t₂ c₁ c₃) := by
  intro i hi
  simp only [Set.mem_insert_iff, Set.mem_singleton_iff, not_or] at hi
  have hit₁ : i ≠ t₁ := hi.1
  have hit₂ : i ≠ t₂ := hi.2
  simp [pcSwitchT, pcBase, Function.update, hit₁, hit₂]

/-- The fourth corner differs from the `T`-switch only at `s`. -/
theorem pcSwitchST_eqOutside (π : ι → ι) (s t₁ t₂ : ι) (c₁ c₃ : ι) :
    EqOutside {s} (pcSwitchST π s t₁ t₂ c₁ c₃) (pcSwitchT π s t₁ t₂ c₁ c₃) := by
  intro i hi
  have his : i ≠ s := by simpa using hi
  simp [pcSwitchST, Function.update, his]

/-- The fourth corner differs from the `S`-switch only on `{t₁,t₂}`.
The distinctness assumptions express that the two update groups are disjoint. -/
theorem pcSwitchST_eqOutside_T (π : ι → ι) (s t₁ t₂ : ι) (c₁ c₃ : ι) :
    EqOutside {t₁, t₂} (pcSwitchST π s t₁ t₂ c₁ c₃)
      (pcSwitchS π s t₁ t₂ c₁ c₃) := by
  intro i hi
  simp only [Set.mem_insert_iff, Set.mem_singleton_iff, not_or] at hi
  have hit₁ : i ≠ t₁ := hi.1
  have hit₂ : i ≠ t₂ := hi.2
  simp [pcSwitchST, pcSwitchS, pcSwitchT, pcBase, Function.update, hit₁, hit₂]

/-- The four encoded PC inputs inherit exactly the two positional update
groups from the pointer tables. The clauses are ordered as the four square
edges used by the decoder propagation theorem. -/
theorem pcInputSquare_locality {n : ℕ} (embed : PCToken n → E)
    (π : Fin n → Fin n) (s t₁ t₂ c₁ c₃ : Fin n) :
    (∀ j, j ≠ s →
      pcInputState embed (pcSwitchS π s t₁ t₂ c₁ c₃) s j.castSucc =
        pcInputState embed (pcBase π s t₁ t₂ c₁ c₃) s j.castSucc) ∧
    (∀ j, j ≠ t₁ → j ≠ t₂ →
      pcInputState embed (pcSwitchT π s t₁ t₂ c₁ c₃) s j.castSucc =
        pcInputState embed (pcBase π s t₁ t₂ c₁ c₃) s j.castSucc) ∧
    (∀ j, j ≠ s →
      pcInputState embed (pcSwitchST π s t₁ t₂ c₁ c₃) s j.castSucc =
        pcInputState embed (pcSwitchT π s t₁ t₂ c₁ c₃) s j.castSucc) ∧
    (∀ j, j ≠ t₁ → j ≠ t₂ →
      pcInputState embed (pcSwitchST π s t₁ t₂ c₁ c₃) s j.castSucc =
        pcInputState embed (pcSwitchS π s t₁ t₂ c₁ c₃) s j.castSucc) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro j hj
    exact pcInputState_eq_at_castSucc embed s j
      (pcSwitchS_eqOutside π s t₁ t₂ c₁ c₃ j hj)
  · intro j hj₁ hj₂
    exact pcInputState_eq_at_castSucc embed s j
      (pcSwitchT_eqOutside π s t₁ t₂ c₁ c₃ j (by
        simp [Set.mem_insert_iff, Set.mem_singleton_iff, hj₁, hj₂]))
  · intro j hj
    exact pcInputState_eq_at_castSucc embed s j
      (pcSwitchST_eqOutside π s t₁ t₂ c₁ c₃ j hj)
  · intro j hj₁ hj₂
    exact pcInputState_eq_at_castSucc embed s j
      (pcSwitchST_eqOutside_T π s t₁ t₂ c₁ c₃ j (by
        simp [Set.mem_insert_iff, Set.mem_singleton_iff, hj₁, hj₂]))

/-- The four pointer tables have the four target answers displayed in the
paper's construction. Pairwise distinctness of the three positions ensures
the override at `s` does not overwrite either target edge. -/
theorem pcAnswer_fourCorners {n : ℕ} (π : Fin n → Fin n)
    (s t₁ t₂ c₁ c₃ : Fin n)
    (hst₁ : s ≠ t₁) (hst₂ : s ≠ t₂) (ht₁t₂ : t₁ ≠ t₂) :
    pcBase π s t₁ t₂ c₁ c₃ (pcBase π s t₁ t₂ c₁ c₃ s) = c₁ ∧
    pcSwitchT π s t₁ t₂ c₁ c₃
        (pcSwitchT π s t₁ t₂ c₁ c₃ s) = c₃ ∧
    pcSwitchS π s t₁ t₂ c₁ c₃
        (pcSwitchS π s t₁ t₂ c₁ c₃ s) = c₃ ∧
    pcSwitchST π s t₁ t₂ c₁ c₃
        (pcSwitchST π s t₁ t₂ c₁ c₃ s) = c₁ := by
  simp [pcBase, pcSwitchS, pcSwitchT, pcSwitchST,
    hst₁, hst₂, ht₁t₂, hst₂.symm]

/-- Correct classification margins on the four PC inputs produce the signed
linear-functional assumptions used by the four-point cancellation theorem.
Each class readout has norm at most one, so their difference has norm at most
two. -/
theorem pcReadout_fourCornerMargins [NormedAddCommGroup E] [NormedSpace ℝ E]
    {n : ℕ} (readout : Fin n → E →L[ℝ] ℝ)
    (c₁ c₃ : Fin n) (y00 y10 y01 y11 : E) (gamma : ℝ)
    (hreadout : ∀ c, ‖readout c‖ ≤ 1)
    (h00 : gamma ≤ readout c₁ y00 - readout c₃ y00)
    (h10 : gamma ≤ readout c₃ y10 - readout c₁ y10)
    (h01 : gamma ≤ readout c₃ y01 - readout c₁ y01)
    (h11 : gamma ≤ readout c₁ y11 - readout c₃ y11) :
    ∃ w : E →L[ℝ] ℝ, ‖w‖ ≤ 2 ∧
      gamma ≤ w y00 ∧ w y10 ≤ -gamma ∧
      w y01 ≤ -gamma ∧ gamma ≤ w y11 := by
  let w : E →L[ℝ] ℝ := readout c₁ - readout c₃
  have hw : ‖w‖ ≤ 2 := by
    calc
      ‖w‖ ≤ ‖readout c₁‖ + ‖readout c₃‖ := by
        dsimp [w]
        exact norm_sub_le _ _
      _ ≤ 1 + 1 := add_le_add (hreadout c₁) (hreadout c₃)
      _ = 2 := by norm_num
  refine ⟨w, hw, ?_, ?_, ?_, ?_⟩
  · change gamma ≤ readout c₁ y00 - readout c₃ y00
    exact h00
  · have h := h10
    change gamma ≤ readout c₃ y10 - readout c₁ y10 at h
    change readout c₁ y10 - readout c₃ y10 ≤ -gamma
    linarith
  · have h := h01
    change gamma ≤ readout c₃ y01 - readout c₁ y01 at h
    change readout c₁ y01 - readout c₃ y01 ≤ -gamma
    linarith
  · change gamma ≤ readout c₁ y11 - readout c₃ y11
    exact h11

/-- The decoder update groups as finite sets of token positions in the full
`n+1`-slot input. -/
def pcSGroup {n : ℕ} (s : Fin n) : Finset (Fin (n + 1)) := {s.castSucc}

def pcTGroup {n : ℕ} (t₁ t₂ : Fin n) : Finset (Fin (n + 1)) :=
  {t₁.castSucc, t₂.castSucc}

@[simp]
theorem pcSGroup_card {n : ℕ} (s : Fin n) : (pcSGroup s).card = 1 := by
  simp [pcSGroup]

theorem pcTGroup_card {n : ℕ} (t₁ t₂ : Fin n) (h : t₁ ≠ t₂) :
    (pcTGroup t₁ t₂).card = 2 := by
  have hcast : t₁.castSucc ≠ t₂.castSucc := by
    intro heq
    exact h (Fin.castSucc_injective n heq)
  simp [pcTGroup, hcast]

theorem pcGroups_disjoint {n : ℕ} (s t₁ t₂ : Fin n)
    (hst₁ : s ≠ t₁) (hst₂ : s ≠ t₂) : Disjoint (pcSGroup s) (pcTGroup t₁ t₂) := by
  have hcast₁ : s.castSucc ≠ t₁.castSucc := fun h => hst₁ (Fin.castSucc_injective n h)
  have hcast₂ : s.castSucc ≠ t₂.castSucc := fun h => hst₂ (Fin.castSucc_injective n h)
  simp [pcSGroup, pcTGroup, hcast₁, hcast₂]

theorem pcQuery_notin_groups {n : ℕ} (s t₁ t₂ : Fin n) :
    Fin.last n ∉ pcSGroup s ∧ Fin.last n ∉ pcTGroup t₁ t₂ := by
  constructor
  · simp only [pcSGroup, Finset.mem_singleton]
    exact (Fin.castSucc_ne_last s).symm
  · simp only [pcTGroup, Finset.mem_insert, Finset.mem_singleton]
    intro h
    rcases h with h | h
    · exact (Fin.castSucc_ne_last t₁).symm h
    · exact (Fin.castSucc_ne_last t₂).symm h

theorem pcGroups_late {n : ℕ} (s t₁ t₂ : Fin n)
    (hs : ((n + 1 : ℕ) : ℝ) / 2 ≤ (s.val : ℝ) + 1)
    (ht₁ : ((n + 1 : ℕ) : ℝ) / 2 ≤ (t₁.val : ℝ) + 1)
    (ht₂ : ((n + 1 : ℕ) : ℝ) / 2 ≤ (t₂.val : ℝ) + 1) :
    (∀ k ∈ pcSGroup s, ((n + 1 : ℕ) : ℝ) / 2 ≤ (k.val : ℝ) + 1) ∧
    (∀ k ∈ pcTGroup t₁ t₂, ((n + 1 : ℕ) : ℝ) / 2 ≤ (k.val : ℝ) + 1) := by
  constructor
  · intro k hk
    simp only [pcSGroup, Finset.mem_singleton] at hk
    simpa [hk, Fin.val_castSucc] using hs
  · intro k hk
    simp only [pcTGroup, Finset.mem_insert, Finset.mem_singleton] at hk
    rcases hk with h | h
    · simpa [h, Fin.val_castSucc] using ht₁
    · simpa [h, Fin.val_castSucc] using ht₂

/-- When `n ≥ 5`, the second half of the `n` ordinary tokens contains three
distinct positions. Positions are represented by zero-based `Fin n` indices;
the `+1` in the inequalities converts them to the paper's one-based positions. -/
theorem pcChooseLatePositions {n : ℕ} (hn : 5 ≤ n) :
    ∃ s t₁ t₂ : Fin n, s ≠ t₁ ∧ s ≠ t₂ ∧ t₁ ≠ t₂ ∧
      ((n + 1 : ℕ) : ℝ) / 2 ≤ (s.val : ℝ) + 1 ∧
      ((n + 1 : ℕ) : ℝ) / 2 ≤ (t₁.val : ℝ) + 1 ∧
      ((n + 1 : ℕ) : ℝ) / 2 ≤ (t₂.val : ℝ) + 1 := by
  let s : Fin n := ⟨n - 3, by omega⟩
  let t₁ : Fin n := ⟨n - 2, by omega⟩
  let t₂ : Fin n := ⟨n - 1, by omega⟩
  have hst₁ : s ≠ t₁ := by
    intro h
    have hv := congrArg Fin.val h
    simp [s, t₁] at hv
    omega
  have hst₂ : s ≠ t₂ := by
    intro h
    have hv := congrArg Fin.val h
    simp [s, t₂] at hv
    omega
  have ht₁t₂ : t₁ ≠ t₂ := by
    intro h
    have hv := congrArg Fin.val h
    simp [t₁, t₂] at hv
    omega
  have late (k : ℕ) (hk : n + 1 ≤ 2 * (k + 1)) :
      ((n + 1 : ℕ) : ℝ) / 2 ≤ (k : ℝ) + 1 := by
    have hk' : ((n + 1 : ℕ) : ℝ) ≤ 2 * ((k : ℝ) + 1) := by
      exact_mod_cast hk
    linarith
  refine ⟨s, t₁, t₂, hst₁, hst₂, ht₁t₂, ?_, ?_, ?_⟩
  · apply late
    simp [s]
    omega
  · apply late
    simp [t₁]
    omega
  · apply late
    simp [t₂]
    omega

/-- Full-table form of the singleton localization: equality holds at the
query slot and at every ordinary token position outside `{s}`. -/
theorem pcInputState_eqOutside_pcS {n : ℕ} (embed : PCToken n → E)
    (π π' : Fin n → Fin n) (s : Fin n)
    (hπ : ∀ j, j ≠ s → π j = π' j) :
    ∀ k : Fin (n + 1), k ≠ s.castSucc →
      pcInputState embed π s k = pcInputState embed π' s k := by
  intro k hk
  induction k using Fin.lastCases with
  | last => simp [pcInputState]
  | cast j =>
      have hj : j ≠ s := by
        intro heq
        apply hk
        simp [heq]
      exact pcInputState_eq_at_castSucc embed s j (hπ j hj)

/-- Full-table form of localization outside the two-position group. -/
theorem pcInputState_eqOutside_pcT {n : ℕ} (embed : PCToken n → E)
    (π π' : Fin n → Fin n) (s t₁ t₂ : Fin n)
    (hπ : ∀ j, j ≠ t₁ → j ≠ t₂ → π j = π' j) :
    ∀ k : Fin (n + 1), k ∉ pcTGroup t₁ t₂ →
      pcInputState embed π s k = pcInputState embed π' s k := by
  intro k hk
  induction k using Fin.lastCases with
  | last => simp [pcInputState]
  | cast j =>
      have hj₁ : j ≠ t₁ := by
        intro heq
        apply hk
        simp [pcTGroup, heq]
      have hj₂ : j ≠ t₂ := by
        intro heq
        apply hk
        simp [pcTGroup, heq]
      exact pcInputState_eq_at_castSucc embed s j (hπ j hj₁ hj₂)

/-- The four corner state tables satisfy precisely the four full-table
locality hypotheses expected by the decoder propagation theorem. -/
theorem pcInputSquare_full_locality {n : ℕ} (embed : PCToken n → E)
    (π : Fin n → Fin n) (s t₁ t₂ c₁ c₃ : Fin n) :
    (∀ k ∉ pcSGroup s,
      pcInputState embed (pcSwitchS π s t₁ t₂ c₁ c₃) s k =
        pcInputState embed (pcBase π s t₁ t₂ c₁ c₃) s k) ∧
    (∀ k ∉ pcTGroup t₁ t₂,
      pcInputState embed (pcSwitchT π s t₁ t₂ c₁ c₃) s k =
        pcInputState embed (pcBase π s t₁ t₂ c₁ c₃) s k) ∧
    (∀ k ∉ pcSGroup s,
      pcInputState embed (pcSwitchST π s t₁ t₂ c₁ c₃) s k =
        pcInputState embed (pcSwitchT π s t₁ t₂ c₁ c₃) s k) ∧
    (∀ k ∉ pcTGroup t₁ t₂,
      pcInputState embed (pcSwitchST π s t₁ t₂ c₁ c₃) s k =
        pcInputState embed (pcSwitchS π s t₁ t₂ c₁ c₃) s k) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro k hk
    apply pcInputState_eqOutside_pcS embed _ _ s
    · intro j hj
      exact pcSwitchS_eqOutside π s t₁ t₂ c₁ c₃ j (by
        simpa [pcSGroup] using hj)
    · simpa [pcSGroup] using hk
  · intro k hk
    exact pcInputState_eqOutside_pcT embed _ _ s t₁ t₂
      (fun j hj₁ hj₂ => pcSwitchT_eqOutside π s t₁ t₂ c₁ c₃ j (by
        simp [Set.mem_insert_iff, Set.mem_singleton_iff, hj₁, hj₂])) k hk
  · intro k hk
    have hk' : k ≠ s.castSucc := by simpa [pcSGroup] using hk
    exact pcInputState_eqOutside_pcS embed _ _ s
      (fun j hj => pcSwitchST_eqOutside π s t₁ t₂ c₁ c₃ j (by
        simpa [pcSGroup] using hj)) k hk'
  · intro k hk
    exact pcInputState_eqOutside_pcT embed _ _ s t₁ t₂
      (fun j hj₁ hj₂ => pcSwitchST_eqOutside_T π s t₁ t₂ c₁ c₃ j (by
        simp [Set.mem_insert_iff, Set.mem_singleton_iff, hj₁, hj₂])) k hk

/-- Uniform margin correctness for the two-hop pointer-chasing task with a
fixed token embedding and linear readout family. -/
def PCMarginCorrect [NormedAddCommGroup E] [NormedSpace ℝ E]
    {n : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E (n + 1) κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma : ℝ) : Prop :=
  0 < gamma ∧
  ∀ (π : Fin n → Fin n) (s c : Fin n), c ≠ π (π s) →
    gamma ≤ readout (π (π s))
        (causalMaskedNetworkState layers (pcInputState embed π s) L (Fin.last n)) -
      readout c (causalMaskedNetworkState layers (pcInputState embed π s) L (Fin.last n))

/-- A unit-bounded token embedding gives the initial radius bounds for every
pointer-chasing input table. -/
theorem pcInputState_radius_bound [NormedAddCommGroup E] [NormedSpace ℝ E]
    {n : ℕ} (embed : PCToken n → E) (π : Fin n → Fin n) (s : Fin n)
    (ρ₀ : ℝ) (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1) (hρ₀ : 1 ≤ ρ₀) :
    ∀ k, ‖pcInputState embed π s k‖ ≤ ρ₀ := by
  intro k
  induction k using Fin.lastCases with
  | last => simpa [pcInputState] using (hEmbed (.start s)).trans hρ₀
  | cast j => simpa [pcInputState] using (hEmbed (.pair j (π j))).trans hρ₀

-- The proof needs a local Fintype derived from the proposition `Finite κ`.
set_option linter.style.haveILetI false in
/-- Decoder half of the two-hop theorem, now stated directly for the PC task.
Uniform margin correctness supplies the four class comparisons, the explicit
four PC inputs supply the localized square, and the proved propagation bound
then gives the advertised `N⁻²` upper bound. -/
theorem pcDecoder_margin_bound [NormedAddCommGroup E] [NormedSpace ℝ E]
    [CompleteSpace E] {n : ℕ} (hn : 5 ≤ n)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E (n + 1) κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma Delta : ℝ) (R β ρ : ℕ → ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ ℓ, 2 * β ℓ * ρ ℓ ^ 2 ≤ Delta)
    (hR : ∀ ℓ, 0 ≤ R ℓ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (hρ : ∀ ℓ, 0 ≤ ρ ℓ)
    (hV : ∀ ℓ h, h ∈ (layers ℓ).heads → ‖(layers ℓ).values h‖ ≤ R ℓ)
    (hB : ∀ ℓ h, h ∈ (layers ℓ).heads → ‖(layers ℓ).logits h‖ ≤ β ℓ)
    (hRadiusStep : ∀ ℓ, ρ (ℓ + 1) = ρ ℓ +
      ((layers ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ))
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1) (hρ₀ : 1 ≤ ρ 0)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : PCMarginCorrect layers embed readout L gamma) :
    gamma ≤ 8 *
      (layerRecurrenceSequence
        (fun ℓ => ((layers ℓ).heads.card : ℝ))
        (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * ρ ℓ) L).2.2 *
    Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  rcases pcChooseLatePositions hn with
    ⟨s, t₁, t₂, hst₁, hst₂, ht₁t₂, hsLate, ht₁Late, ht₂Late⟩
  let π : Fin n → Fin n := fun j => j
  let x00 := pcInputState embed (pcBase π s t₁ t₂ t₁ t₂) s
  let x10 := pcInputState embed (pcSwitchS π s t₁ t₂ t₁ t₂) s
  let x01 := pcInputState embed (pcSwitchT π s t₁ t₂ t₁ t₂) s
  let x11 := pcInputState embed (pcSwitchST π s t₁ t₂ t₁ t₂) s
  let S := pcSGroup s
  let T := pcTGroup t₁ t₂
  have hLocal := pcInputSquare_full_locality embed π s t₁ t₂ t₁ t₂
  have hAnswer := pcAnswer_fourCorners π s t₁ t₂ t₁ t₂
    hst₁ hst₂ ht₁t₂
  have hwitness : ∃ w : E →L[ℝ] ℝ, ‖w‖ ≤ 2 ∧
      gamma ≤ w (causalMaskedNetworkState layers x00 L (Fin.last n)) ∧
      w (causalMaskedNetworkState layers x10 L (Fin.last n)) ≤ -gamma ∧
      w (causalMaskedNetworkState layers x01 L (Fin.last n)) ≤ -gamma ∧
      gamma ≤ w (causalMaskedNetworkState layers x11 L (Fin.last n)) := by
    apply pcReadout_fourCornerMargins readout t₁ t₂
      (causalMaskedNetworkState layers x00 L (Fin.last n))
      (causalMaskedNetworkState layers x10 L (Fin.last n))
      (causalMaskedNetworkState layers x01 L (Fin.last n))
      (causalMaskedNetworkState layers x11 L (Fin.last n)) gamma hReadout
    · have h := hSolve.2 (pcBase π s t₁ t₂ t₁ t₂) s t₂ (by
        simpa [hAnswer.1] using ht₁t₂.symm)
      simpa [x00, hAnswer.1] using h
    · have h := hSolve.2 (pcSwitchS π s t₁ t₂ t₁ t₂) s t₁ (by
        simpa [hAnswer.2.2.1] using ht₁t₂)
      simpa [x10, hAnswer.2.2.1] using h
    · have h := hSolve.2 (pcSwitchT π s t₁ t₂ t₁ t₂) s t₁ (by
        simpa [hAnswer.2.1] using ht₁t₂)
      simpa [x01, hAnswer.2.1] using h
    · have h := hSolve.2 (pcSwitchST π s t₁ t₂ t₁ t₂) s t₂ (by
        simpa [hAnswer.2.2.2] using ht₁t₂.symm)
      simpa [x11, hAnswer.2.2.2] using h
  rcases hwitness with ⟨w, hw, h00, h10, h01, h11⟩
  have hx00 : ∀ k, ‖x00 k‖ ≤ ρ 0 := by
    intro k
    exact pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀ k
  have hx10 : ∀ k, ‖x10 k‖ ≤ ρ 0 := by
    intro k
    exact pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀ k
  have hx01 : ∀ k, ‖x01 k‖ ≤ ρ 0 := by
    intro k
    exact pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀ k
  have hx11 : ∀ k, ‖x11 k‖ ≤ ρ 0 := by
    intro k
    exact pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀ k
  have hLate := pcGroups_late s t₁ t₂ hsLate ht₁Late ht₂Late
  have hQuery := pcQuery_notin_groups s t₁ t₂
  have hcall := twoHop_attention_only_margin_bound (N := n + 1) (by omega)
    layers S T x00 x10 x01 x11 (Fin.last n) L w gamma Delta R β ρ
    hLength hDelta hR hβ hρ hV hB hRadiusStep hx00 hx10 hx01 hx11
    (by simpa [x10, x00, S] using hLocal.1)
    (by simpa [x01, x00, T] using hLocal.2.1)
    (by simpa [x11, x01, S] using hLocal.2.2.1)
    (by simpa [x11, x10, T] using hLocal.2.2.2)
    (by simp [S]) (by
      rw [pcTGroup_card t₁ t₂ ht₁t₂]
      )
    (fun k hk => by simpa using hLate.1 k hk)
    (fun k hk => by simpa using hLate.2 k hk)
    (pcGroups_disjoint s t₁ t₂ hst₁ hst₂)
    (by
      intro hk
      rcases Finset.mem_union.mp hk with hk | hk
      · exact hQuery.1 (by simpa [S] using hk)
      · exact hQuery.2 (by simpa [T] using hk))
    hw h00 h10 h01 h11
  simpa using hcall

/-- Finite data indexing every four-corner PC construction. -/
structure PCFourCornerSpec (n : ℕ) where
  pointer : Fin n → Fin n
  s : Fin n
  t₁ : Fin n
  t₂ : Fin n
  c₁ : Fin n
  c₃ : Fin n
  deriving DecidableEq, Fintype

/-- A valid square uses three distinct positions and two distinct answer
labels. -/
@[expose] def pcFourCornerValid {n : ℕ} (q : PCFourCornerSpec n) : Prop :=
  q.s ≠ q.t₁ ∧ q.s ≠ q.t₂ ∧ q.t₁ ≠ q.t₂ ∧ q.c₁ ≠ q.c₃

/-- The finite set of all valid four-corner PC configurations. -/
@[expose] noncomputable def pcFourCornerSpecs (n : ℕ) : Finset (PCFourCornerSpec n) := by
  classical
  exact Finset.univ.filter pcFourCornerValid

@[simp] theorem mem_pcFourCornerSpecs {n : ℕ} (q : PCFourCornerSpec n) :
    q ∈ pcFourCornerSpecs n ↔ pcFourCornerValid q := by
  classical
  simp [pcFourCornerSpecs]

/-- The answer-position mixed difference for one PC square under a network. -/
noncomputable def pcFourCornerMixedDiff [NormedAddCommGroup E] [NormedSpace ℝ E]
    {n : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E (n + 1) κ)
    (embed : PCToken n → E) (L : ℕ) (q : PCFourCornerSpec n) : E :=
  FourPoint.mixedDiff
    (fun x => causalMaskedNetworkState layers x L (Fin.last n))
    (pcInputState embed (pcBase q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s)
    (pcInputState embed (pcSwitchS q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s)
    (pcInputState embed (pcSwitchT q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s)
    (pcInputState embed (pcSwitchST q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s)

/-- Every valid four-corner configuration has mixed norm at least twice the
uniform task margin. This is the intermediate inequality in Theorem 7. -/
theorem pcMargin_le_half_mixedDiff [NormedAddCommGroup E] [NormedSpace ℝ E]
    {n : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E (n + 1) κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma : ℝ)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : PCMarginCorrect layers embed readout L gamma)
    (q : PCFourCornerSpec n) (hq : pcFourCornerValid q) :
    gamma ≤ (1 / 2 : ℝ) * ‖pcFourCornerMixedDiff layers embed L q‖ := by
  rcases hq with ⟨hs₁, hs₂, ht, hc⟩
  have hAnswer := pcAnswer_fourCorners q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃
    hs₁ hs₂ ht
  let x00 := pcInputState embed
    (pcBase q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  let x10 := pcInputState embed
    (pcSwitchS q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  let x01 := pcInputState embed
    (pcSwitchT q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  let x11 := pcInputState embed
    (pcSwitchST q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  have hmargin : ∃ w : E →L[ℝ] ℝ, ‖w‖ ≤ 2 ∧
      gamma ≤ w (causalMaskedNetworkState layers x00 L (Fin.last n)) ∧
      w (causalMaskedNetworkState layers x10 L (Fin.last n)) ≤ -gamma ∧
      w (causalMaskedNetworkState layers x01 L (Fin.last n)) ≤ -gamma ∧
      gamma ≤ w (causalMaskedNetworkState layers x11 L (Fin.last n)) := by
    apply pcReadout_fourCornerMargins readout q.c₁ q.c₃
      (causalMaskedNetworkState layers x00 L (Fin.last n))
      (causalMaskedNetworkState layers x10 L (Fin.last n))
      (causalMaskedNetworkState layers x01 L (Fin.last n))
      (causalMaskedNetworkState layers x11 L (Fin.last n)) gamma hReadout
    · have h := hSolve.2 (pcBase q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃)
        q.s q.c₃ (by simpa [hAnswer.1] using hc.symm)
      simpa [x00, hAnswer.1] using h
    · have h := hSolve.2 (pcSwitchS q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃)
        q.s q.c₁ (by simpa [hAnswer.2.2.1] using hc)
      simpa [x10, hAnswer.2.2.1] using h
    · have h := hSolve.2 (pcSwitchT q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃)
        q.s q.c₁ (by simpa [hAnswer.2.1] using hc)
      simpa [x01, hAnswer.2.1] using h
    · have h := hSolve.2 (pcSwitchST q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃)
        q.s q.c₃ (by simpa [hAnswer.2.2.2] using hc.symm)
      simpa [x11, hAnswer.2.2.2] using h
  rcases hmargin with ⟨w, hw, h00, h10, h01, h11⟩
  have h := fourPoint_margin_le_half_mixedNorm
    (fun x => causalMaskedNetworkState layers x L (Fin.last n))
    x00 x10 x01 x11 w gamma hw h00 h10 h01 h11
  simpa [pcFourCornerMixedDiff, x00, x10, x01, x11] using h

/-- For `n ≥ 5`, the finite family of valid PC squares is nonempty. -/
theorem pcFourCornerSpecs_nonempty {n : ℕ} (hn : 5 ≤ n) :
    (pcFourCornerSpecs n).Nonempty := by
  classical
  rcases pcChooseLatePositions hn with
    ⟨s, t₁, t₂, hs₁, hs₂, ht, _, _, _⟩
  let q : PCFourCornerSpec n :=
    ⟨fun j => j, s, t₁, t₂, t₁, t₂⟩
  have hq : pcFourCornerValid q := by
    exact ⟨hs₁, hs₂, ht, ht⟩
  refine ⟨q, ?_⟩
  exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, hq⟩

/-- Literal finite-minimum form of the first inequality in Theorem 7 for the
decoder task. The minimum ranges over every pointer table, valid position
triple, and distinct pair of answer labels. -/
theorem pcDecoder_margin_le_half_min [NormedAddCommGroup E] [NormedSpace ℝ E]
    {n : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E (n + 1) κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma : ℝ)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : PCMarginCorrect layers embed readout L gamma)
    (hSpecs : (pcFourCornerSpecs n).Nonempty) :
    gamma ≤ (1 / 2 : ℝ) *
      (pcFourCornerSpecs n).inf' hSpecs
        (fun q => ‖pcFourCornerMixedDiff layers embed L q‖) := by
  classical
  have hAll : ∀ q ∈ pcFourCornerSpecs n,
      2 * gamma ≤ ‖pcFourCornerMixedDiff layers embed L q‖ := by
    intro q hq
    have hvalid : pcFourCornerValid q := by
      simpa [pcFourCornerSpecs] using hq
    have hmargin := pcMargin_le_half_mixedDiff
      layers embed readout L gamma hReadout hSolve q
      hvalid
    nlinarith [hmargin]
  have hinf := Finset.le_inf' hSpecs
    (fun q => ‖pcFourCornerMixedDiff layers embed L q‖) hAll
  nlinarith [hinf]

/-- The decoder finite-minimum theorem with its nonemptiness obligation
discharged by the paper's size range `n ≥ 5`. -/
theorem pcDecoder_margin_le_half_min_of_size [NormedAddCommGroup E]
    [NormedSpace ℝ E] {n : ℕ} (hn : 5 ≤ n)
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E (n + 1) κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma : ℝ)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : PCMarginCorrect layers embed readout L gamma) :
    gamma ≤ (1 / 2 : ℝ) *
      (pcFourCornerSpecs n).inf' (pcFourCornerSpecs_nonempty hn)
        (fun q => ‖pcFourCornerMixedDiff layers embed L q‖) := by
  exact pcDecoder_margin_le_half_min layers embed readout L gamma
    hReadout hSolve (pcFourCornerSpecs_nonempty hn)

-- The proof needs a local Fintype derived from the proposition `Finite κ`.
set_option linter.style.haveILetI false in
/-- Quantitative upper bound on the finite minimum in the decoder branch.
This is the second inequality in Theorem 7; it uses propagation alone and
does not assume that the model solves `PC_n`. -/
theorem pcDecoder_half_min_upper_bound_of_size
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {n : ℕ} (hn : 5 ≤ n)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E (n + 1) κ)
    (embed : PCToken n → E)
    (L : ℕ) (Delta : ℝ) (R β ρ : ℕ → ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ ℓ, 2 * β ℓ * ρ ℓ ^ 2 ≤ Delta)
    (hR : ∀ ℓ, 0 ≤ R ℓ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (hρ : ∀ ℓ, 0 ≤ ρ ℓ)
    (hV : ∀ ℓ h, h ∈ (layers ℓ).heads → ‖(layers ℓ).values h‖ ≤ R ℓ)
    (hB : ∀ ℓ h, h ∈ (layers ℓ).heads → ‖(layers ℓ).logits h‖ ≤ β ℓ)
    (hRadiusStep : ∀ ℓ, ρ (ℓ + 1) = ρ ℓ +
      ((layers ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ))
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1) (hρ₀ : 1 ≤ ρ 0) :
    (1 / 2 : ℝ) * (pcFourCornerSpecs n).inf'
      (pcFourCornerSpecs_nonempty hn)
      (fun q => ‖pcFourCornerMixedDiff layers embed L q‖) ≤
      8 * (layerRecurrenceSequence
        (fun ℓ => ((layers ℓ).heads.card : ℝ))
        (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * ρ ℓ) L).2.2 *
      Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  rcases pcChooseLatePositions hn with
    ⟨s, t₁, t₂, hst₁, hst₂, ht₁t₂, hsLate, ht₁Late, ht₂Late⟩
  let q : PCFourCornerSpec n := ⟨fun j => j, s, t₁, t₂, t₁, t₂⟩
  have hq : q ∈ pcFourCornerSpecs n := by
    apply (mem_pcFourCornerSpecs q).2
    exact ⟨hst₁, hst₂, ht₁t₂, ht₁t₂⟩
  let x00 := pcInputState embed (pcBase q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  let x10 := pcInputState embed (pcSwitchS q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  let x01 := pcInputState embed (pcSwitchT q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  let x11 := pcInputState embed (pcSwitchST q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  let S := pcSGroup q.s
  let T := pcTGroup q.t₁ q.t₂
  have hLocal := pcInputSquare_full_locality embed q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃
  have hx00 : ∀ k, ‖x00 k‖ ≤ ρ 0 := by
    intro k; exact pcInputState_radius_bound embed _ q.s (ρ 0) hEmbed hρ₀ k
  have hx10 : ∀ k, ‖x10 k‖ ≤ ρ 0 := by
    intro k; exact pcInputState_radius_bound embed _ q.s (ρ 0) hEmbed hρ₀ k
  have hx01 : ∀ k, ‖x01 k‖ ≤ ρ 0 := by
    intro k; exact pcInputState_radius_bound embed _ q.s (ρ 0) hEmbed hρ₀ k
  have hx11 : ∀ k, ‖x11 k‖ ≤ ρ 0 := by
    intro k; exact pcInputState_radius_bound embed _ q.s (ρ 0) hEmbed hρ₀ k
  have hLate := pcGroups_late q.s q.t₁ q.t₂ hsLate ht₁Late ht₂Late
  have hQueryAux := pcQuery_notin_groups q.s q.t₁ q.t₂
  have hQuery : Fin.last n ∉ S ∪ T := by
    intro hk
    rcases Finset.mem_union.mp hk with hkS | hkT
    · exact hQueryAux.1 (by simpa [S] using hkS)
    · exact hQueryAux.2 (by simpa [T] using hkT)
  let abar : ℝ := 2 * Real.exp Delta / ((n + 1 : ℕ) : ℝ)
  have hN : 0 < n + 1 := by omega
  have hbar : 0 ≤ abar := by dsimp [abar]; positivity
  have hsmall : (2 : ℝ) * abar ≤ 1 := by
    simpa [abar] using twoHop_alpha_small_of_length hN Delta hLength
  have hAlpha := twoHop_causal_alpha_bound hN Delta β ρ hDelta
  have hprop := causalNetwork_fourPoint_propagation hN layers S T
    x00 x10 x01 x11 2 abar R β ρ hbar hsmall hR hβ hρ hV hB hAlpha
    hRadiusStep hx00 hx10 hx01 hx11
    (by simpa [x10, x00, S] using hLocal.1)
    (by simpa [x01, x00, T] using hLocal.2.1)
    (by simpa [x11, x01, S] using hLocal.2.2.1)
    (by simpa [x11, x10, T] using hLocal.2.2.2)
    (by simp [S]) (by rw [pcTGroup_card q.t₁ q.t₂ ht₁t₂])
    (fun k hk => by simpa using hLate.1 k hk)
    (fun k hk => by simpa using hLate.2 k hk)
    (pcGroups_disjoint q.s q.t₁ q.t₂ hst₁ hst₂)
  let theta := (layerRecurrenceSequence
    (fun ℓ => ((layers ℓ).heads.card : ℝ))
    (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
    (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
    (fun ℓ => 2 * ρ ℓ) L).2.2
  have hQ : causalNetworkFourPointQ layers S T x00 x10 x01 x11 L ≤
      theta * ((2 : ℝ) * abar) ^ 2 := by
    simpa [theta] using (hprop L).2.2
  have hMix := causalNetwork_answer_mixedDiff_bound layers S T
    x00 x10 x01 x11 (Fin.last n) L (theta * ((2 : ℝ) * abar) ^ 2)
    hQuery hQ
  have hSelected : ‖pcFourCornerMixedDiff layers embed L q‖ ≤
      16 * theta * Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
    have hEq : pcFourCornerMixedDiff layers embed L q =
        FourPoint.mixedDiff
          (fun x => causalMaskedNetworkState layers x L (Fin.last n))
          x00 x10 x01 x11 := by
      simp [pcFourCornerMixedDiff, x00, x10, x01, x11]
    rw [hEq]
    calc
      _ ≤ theta * ((2 : ℝ) * abar) ^ 2 := hMix
      _ = 16 * theta * Real.exp (2 * Delta) /
          (((n + 1 : ℕ) : ℝ) ^ 2) := by
        dsimp [abar]
        have hNne : (((n + 1 : ℕ) : ℝ)) ≠ 0 := by positivity
        rw [show (2 : ℝ) * Delta = Delta + Delta by ring, Real.exp_add]
        field_simp [hNne]
        ring
  have hinf := Finset.inf'_le
    (f := fun q => ‖pcFourCornerMixedDiff layers embed L q‖) hq
  calc
    (1 / 2 : ℝ) * (pcFourCornerSpecs n).inf'
        (pcFourCornerSpecs_nonempty hn)
        (fun q => ‖pcFourCornerMixedDiff layers embed L q‖) ≤
      (1 / 2 : ℝ) * ‖pcFourCornerMixedDiff layers embed L q‖ :=
        mul_le_mul_of_nonneg_left hinf (by norm_num)
    _ ≤ (1 / 2 : ℝ) *
        (16 * theta * Real.exp (2 * Delta) /
          (((n + 1 : ℕ) : ℝ) ^ 2)) :=
        mul_le_mul_of_nonneg_left hSelected (by norm_num)
    _ = 8 * (layerRecurrenceSequence
        (fun ℓ => ((layers ℓ).heads.card : ℝ))
        (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * ρ ℓ) L).2.2 *
      Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
        dsimp [theta]
        ring

-- The proof needs a local Fintype derived from the proposition `Finite κ`.
set_option linter.style.haveILetI false in
/-- Full finite-minimum chain from Theorem 7 for the decoder branch. -/
theorem pcDecoder_theorem7_chain
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {n : ℕ} (hn : 5 ≤ n)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (layers : ℕ → CausalMaskedLayerConfig E (n + 1) κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma Delta : ℝ) (R β ρ : ℕ → ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ ℓ, 2 * β ℓ * ρ ℓ ^ 2 ≤ Delta)
    (hR : ∀ ℓ, 0 ≤ R ℓ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (hρ : ∀ ℓ, 0 ≤ ρ ℓ)
    (hV : ∀ ℓ h, h ∈ (layers ℓ).heads → ‖(layers ℓ).values h‖ ≤ R ℓ)
    (hB : ∀ ℓ h, h ∈ (layers ℓ).heads → ‖(layers ℓ).logits h‖ ≤ β ℓ)
    (hRadiusStep : ∀ ℓ, ρ (ℓ + 1) = ρ ℓ +
      ((layers ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ))
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1) (hρ₀ : 1 ≤ ρ 0)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : PCMarginCorrect layers embed readout L gamma) :
    gamma ≤ (1 / 2 : ℝ) * (pcFourCornerSpecs n).inf'
        (pcFourCornerSpecs_nonempty hn)
        (fun q => ‖pcFourCornerMixedDiff layers embed L q‖) ∧
      (1 / 2 : ℝ) * (pcFourCornerSpecs n).inf'
        (pcFourCornerSpecs_nonempty hn)
        (fun q => ‖pcFourCornerMixedDiff layers embed L q‖) ≤
        8 * (layerRecurrenceSequence
          (fun ℓ => ((layers ℓ).heads.card : ℝ))
          (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
          (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
          (fun ℓ => 2 * ρ ℓ) L).2.2 *
        Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  exact ⟨pcDecoder_margin_le_half_min_of_size hn layers embed readout L gamma
      hReadout hSolve,
    pcDecoder_half_min_upper_bound_of_size hn layers embed L Delta R β ρ
      hLength hDelta hR hβ hρ hV hB hRadiusStep hEmbed hρ₀⟩


end AttentionHead
