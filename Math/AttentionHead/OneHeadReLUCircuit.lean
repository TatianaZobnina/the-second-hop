module
import all Math.AttentionHead.OneHeadReLU
import all Math.AttentionHead.ReLUCircuit
import all Math.AttentionHead.ReLUReadout
public import Math.AttentionHead.OneHeadReLU
public import Math.AttentionHead.ReLUCircuit

/-! Synchronous double lookup. The table relay pays for both signs at every
hidden layer of the first lookup. All remaining wiring is linear. -/
public section
noncomputable section
namespace AttentionHead.OneHead
open PolyReadout

variable {n : ℕ} [NeZero n]

def reluUnits (n : ℕ) :=
  6*n^2 + 9*n*(2^Nat.clog 2 n - 1) + 2*n^2*(Nat.clog 2 n + 1) + 2*n*Nat.clog 2 n + n

private def pack (x : (Fin n → ℝ) × (Fin n × Fin n → ℝ)) :
    EuclideanSpace ℝ (Fin n ⊕ (Fin n × Fin n)) :=
  WithLp.toLp 2 (Sum.elim x.1 x.2)

theorem relu_net (M : ℝ) :
    Net (3 * Nat.clog 2 n + 3) (reluUnits n) (reluMLP (n := n) M) := by
  have mn : Net 1 3 (fun x : ℝ × ℝ => min x.1 x.2) := Net.comparator false
  have start := ((mn.copies (I := Fin n)).copies (I := Fin n)).pre
    (fun (x : State n) (c k : Fin n) => (qBlock x k, tBlock x k c))
    (by intros; rfl) (by intros; rfl)
  have lookup := start.seq ((Net.padded (n := n)).copies (I := Fin n))
  have relay := ((Net.keep (1 + Nat.clog 2 n)).copies (I := Fin n × Fin n)).pre
    (fun (x : State n) (p : Fin n × Fin n) => tBlock x p.1 p.2)
    (by intros; rfl) (by intros; rfl)
  have first := (lookup.both relay).post pack
    (by intro x y; ext i; cases i <;> rfl) (by intro a x; ext i; cases i <;> rfl)
  have second := Net.readout (fun k : Fin n => (Sum.inl k : Fin n ⊕ (Fin n × Fin n)))
    (fun i j => Sum.inr (i,j)) M
  have h := (first.seq second).post writeAnswer (map_add _) (map_smul _)
  simp only [Fintype.card_fin, Fintype.card_prod, Net.depth, Net.units] at h
  unfold reluUnits
  convert h using 1 <;> first | rfl | ring

theorem relu_size (n : ℕ) [NeZero n] :
    reluUnits n ≤ (29 + 2 * Nat.clog 2 n) * n^2 := by
  have hn := NeZero.pos n
  have hd : Nat.clog 2 n ≤ n := Nat.clog_le_of_le_pow Nat.lt_two_pow_self.le
  have hp : 2^Nat.clog 2 n - 1 ≤ 2*n := by
    by_cases h : 1 < n
    · have h1 := Nat.pow_pred_clog_lt_self (by decide : 1 < 2) h
      have h2 := Nat.clog_pos (by decide : 1 < 2) h
      rw [show 2^Nat.clog 2 n = 2^(Nat.clog 2 n - 1)*2 by
        rw [← pow_succ, Nat.sub_add_cancel h2]]
      rw [Nat.pred_eq_sub_one] at h1
      omega
    · have : n = 1 := by omega
      simp [this]
  unfold reluUnits
  nlinarith [Nat.mul_le_mul_left n hp, Nat.mul_le_mul_left n hd]

theorem relu_polynomial_size (n : ℕ) [NeZero n] : reluUnits n ≤ 31*n^3 := by
  have hd : Nat.clog 2 n ≤ n := Nat.clog_le_of_le_pow Nat.lt_two_pow_self.le
  calc
    _ ≤ _ := relu_size n
    _ ≤ (31 * n) * n^2 := Nat.mul_le_mul_right _ (by have := NeZero.pos n; omega)
    _ = _ := by ring

/-- A single explicit witness for all tables and queries of this length. -/
theorem polynomial_relu {R M : ℝ} (hr : 0 < R) (hm : 0 < M) :
    let f := reluMLP (n := n) M
    let γ := M / 4 * min 1 (R / (n + 1 : ℝ))
    (layer n R).heads.card = 1 ∧
    (∀ i, ‖(layer n R).logits i‖ = 0 ∧ ‖(layer n R).values i‖ ≤ R) ∧
    (∀ t : PCToken n, ‖embed t‖ = 1) ∧ (∀ c : Fin n, ‖read c‖ ≤ 1) ∧
    f 0 = 0 ∧ (∀ x y, ‖f x - f y‖ ≤ M * ‖x - y‖) ∧
    Net (3 * Nat.clog 2 n + 3) (reluUnits n) f ∧
    reluUnits n ≤ (29 + 2 * Nat.clog 2 n) * n^2 ∧
    0 < γ ∧ Solves R f γ := by
  exact ⟨(budgets n hr.le).1, (budgets n hr.le).2, embed_norm, read_bound,
    relu_zero M, relu_lipschitz hm.le, relu_net M, relu_size n,
    by positivity, relu_solves hr.le M⟩

end AttentionHead.OneHead
