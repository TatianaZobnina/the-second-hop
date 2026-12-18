module
import all Math.AttentionHead.ReLUReadout
public import Math.AttentionHead.ReLUReadout

/-! Synchronous bias-free ReLU circuits. Only linear wiring is free.
Parallel branches have equal depth, so there are no skip connections. -/
public section
noncomputable section
namespace PolyReadout

inductive Net : {X Y : Type} → [AddCommGroup X] → [Module ℝ X] →
    [AddCommGroup Y] → [Module ℝ Y] → ℕ → ℕ → (X → Y) → Prop where
  | lin {X Y : Type} [AddCommGroup X] [Module ℝ X] [AddCommGroup Y] [Module ℝ Y]
      (f : X → Y) (ha : ∀ x y, f (x + y) = f x + f y)
      (hs : ∀ (a : ℝ) x, f (a • x) = a • f x) : Net 0 0 f
  | relu : Net 1 1 (fun x : ℝ => max x 0)
  | seq {X Y Z : Type} [AddCommGroup X] [Module ℝ X] [AddCommGroup Y] [Module ℝ Y]
      [AddCommGroup Z] [Module ℝ Z] [FiniteDimensional ℝ Y] {d e a b : ℕ} {f : X → Y} {g : Y → Z}
      (hf : Net d a f) (hg : Net e b g) : Net (d+e) (a+b) (fun x => g (f x))
  | both {X Y Z : Type} [AddCommGroup X] [Module ℝ X] [AddCommGroup Y] [Module ℝ Y]
      [AddCommGroup Z] [Module ℝ Z] {d a b : ℕ} {f : X → Y} {g : X → Z}
      (hf : Net d a f) (hg : Net d b g) : Net d (a+b) (fun x => (f x, g x))
  | copies {X Y I : Type} [AddCommGroup X] [Module ℝ X] [AddCommGroup Y] [Module ℝ Y]
      [Fintype I] {d a : ℕ} {f : X → Y} (hf : Net d a f) :
      Net d (Fintype.card I * a) (fun x : I → X => fun i => f (x i))

namespace Net
variable {X Y Z : Type} [AddCommGroup X] [Module ℝ X] [AddCommGroup Y] [Module ℝ Y]
  [AddCommGroup Z] [Module ℝ Z] {a d : ℕ} {f : X → Y}

theorem pre [FiniteDimensional ℝ X] (hf : Net d a f) (g : Z → X)
    (ha : ∀ x y, g (x + y) = g x + g y)
    (hs : ∀ (r : ℝ) x, g (r • x) = r • g x) : Net d a (fun x => f (g x)) := by
  simpa only [zero_add] using (lin g ha hs).seq hf

theorem post [FiniteDimensional ℝ Y] (hf : Net d a f) (g : Y → Z)
    (ha : ∀ x y, g (x + y) = g x + g y)
    (hs : ∀ (r : ℝ) x, g (r • x) = r • g x) : Net d a (fun x => g (f x)) :=
  hf.seq (lin g ha hs)

theorem relay : Net 1 2 (fun x : ℝ => x) := by
  have h := (relu.both (relu.pre (fun x : ℝ => -x) (by intros; abel)
    (by intros; simp))).post (fun x => x.1 - x.2)
      (by intros; simp; abel) (by intros; simp [mul_sub])
  convert h using 1
  funext x
  simp only
  cases le_total x 0 with
  | inl h => rw [max_eq_right h, max_eq_left (by linarith)]; ring
  | inr h => rw [max_eq_left h, max_eq_right (by linarith)]; ring

theorem keep (d : ℕ) : Net d (2*d) (fun x : ℝ => x) := by
  induction d with
  | zero => exact lin _ (by intros; rfl) (by intros; rfl)
  | succ d ih => rw [Nat.mul_succ]; exact ih.seq relay

theorem comparator (b : Bool) :
    Net 1 3 (fun x : ℝ × ℝ => if b then max x.1 x.2 else min x.1 x.2) := by
  have h := relu.pre (fun x : ℝ × ℝ => x.1 - x.2)
    (by intros; simp; abel) (by intros; simp [mul_sub])
  cases b
  · have t := ((relay.pre (Prod.fst (α := ℝ) (β := ℝ)) (by intros; rfl)
      (by intros; rfl)).both h).post (fun x => x.1 - x.2)
        (by intros; simp; abel) (by intros; simp [mul_sub])
    convert t using 1
    funext x
    simp only [Bool.false_eq_true, ↓reduceIte]
    rcases le_total x.1 x.2 with l | l
    · rw [min_eq_left l, max_eq_right (by linarith), sub_zero]
    · rw [min_eq_right l, max_eq_left (by linarith)]; ring
  · have t := ((relay.pre (Prod.snd (α := ℝ) (β := ℝ)) (by intros; rfl)
      (by intros; rfl)).both h).post (fun x => x.1 + x.2)
        (by intros; simp; abel) (by intros; simp [mul_add])
    convert t using 1
    funext x
    simp only [↓reduceIte]
    rcases le_total x.1 x.2 with l | l
    · rw [max_eq_right l, max_eq_right (by linarith), add_zero]
    · rw [max_eq_left l, max_eq_left (by linarith)]; ring

theorem tree (d : ℕ) {I : Type} [Fintype I] [Nonempty I] (h : Fintype.card I = 2 ^ d) :
    Net d (3*(2 ^ d-1)) (peak (I := I)) := by
  induction d generalizing I with
  | zero =>
    obtain ⟨i, hi⟩ := Fintype.card_eq_one_iff.mp (by simpa using h)
    have e : peak (I := I) = fun x => x i := by
      funext x
      exact le_antisymm (peak_le fun j => le_of_eq (congrArg x (hi j))) (PolyReadout.below x i)
    rw [e]
    exact lin _ (by intros; rfl) (by intros; rfl)
  | succ d ih =>
    let J := Fin (2 ^ d)
    have : Nonempty J := ⟨⟨0, by positivity⟩⟩
    let e : I ≃ J ⊕ J := Fintype.equivOfCardEq (by simp [J, h, pow_succ, mul_two])
    have t := ih (I := J) (Fintype.card_fin _)
    let l := fun (x : I → ℝ) (j : J) => x (e.symm (.inl j))
    let r := fun (x : I → ℝ) (j : J) => x (e.symm (.inr j))
    have w := ((t.pre l (by intros; rfl) (by intros; rfl)).both
      (t.pre r (by intros; rfl) (by intros; rfl))).seq (comparator true)
    have eq : peak (I := I) = fun x => max (peak (l x)) (peak (r x)) := by
      funext x
      apply le_antisymm
      · apply peak_le
        intro i
        obtain ⟨j, rfl⟩ := e.symm.surjective i
        cases j with
        | inl j => exact (PolyReadout.below (l x) j).trans (le_max_left _ _)
        | inr j => exact (PolyReadout.below (r x) j).trans (le_max_right _ _)
      · exact max_le (peak_le fun j => PolyReadout.below x (e.symm (.inl j)))
          (peak_le fun j => PolyReadout.below x (e.symm (.inr j)))
    have hp : 0 < 2 ^ d := by positivity
    rw [eq, show 3*(2^(d+1)-1) = 3*(2 ^ d-1)+3*(2 ^ d-1)+3 by rw [pow_succ]; omega]
    exact w

variable {n : ℕ} [NeZero n]

theorem padded :
    Net (Nat.clog 2 n) (3*(2^Nat.clog 2 n-1)) (peak (I := Fin n)) := by
  let m := 2^Nat.clog 2 n
  have hm : n ≤ m := Nat.le_pow_clog (by decide) _
  have : Nonempty (Fin m) := ⟨⟨0, lt_of_lt_of_le (NeZero.pos n) hm⟩⟩
  let p := fun i : Fin m => if h : i.val < n then (⟨i.val,h⟩ : Fin n) else 0
  have ep : peak (I := Fin n) = fun x => peak (fun i => x (p i)) := by
    funext x
    apply le_antisymm
    · apply peak_le
      intro i
      have eq : p (i.castLE hm) = i := by simp [p]
      simpa only [eq] using PolyReadout.below (fun j => x (p j)) (i.castLE hm)
    · exact peak_le fun i => PolyReadout.below x (p i)
  rw [ep]
  exact (tree (Nat.clog 2 n) (Fintype.card_fin m)).pre
    (fun (x : Fin n → ℝ) i => x (p i)) (by intros; rfl) (by intros; rfl)

def depth (n : ℕ) := 2 * Nat.clog 2 n + 2
def units (n : ℕ) := 3*n^2 + 6*n*(2^Nat.clog 2 n-1) + 2*n*Nat.clog 2 n + n

theorem quadratic (n : ℕ) [NeZero n] : units n ≤ 18*n^2 := by
  have hn := NeZero.pos n
  have hd : Nat.clog 2 n ≤ n := Nat.clog_le_of_le_pow (Nat.lt_two_pow_self.le)
  have hm : 2^Nat.clog 2 n ≤ 2*n := by
    by_cases h : 1 < n
    · have h1 := Nat.pow_pred_clog_lt_self (by decide : 1 < 2) h
      have h2 := Nat.clog_pos (by decide : 1 < 2) h
      calc
        _ = 2^(Nat.clog 2 n - 1)*2 := by rw [← pow_succ, Nat.sub_add_cancel h2]
        _ ≤ _ := by rw [Nat.pred_eq_sub_one] at h1; omega
    · have : n = 1 := by omega
      simp [this]
  unfold units
  have hm' : 2^Nat.clog 2 n - 1 ≤ 2*n := by omega
  nlinarith [Nat.mul_le_mul_left n hm', Nat.mul_le_mul_left n hd]

theorem readout {J : Type} (P : Fin n → J) (T : Fin n → Fin n → J) (M : ℝ) :
    Net (depth n) (units n) (fun x : EuclideanSpace ℝ J =>
      output M (fun k => x (P k)) (fun k c => x (T k c))) := by
  have mn : Net 1 3 (fun x : ℝ × ℝ => min x.1 x.2) := comparator false
  have start := ((mn.copies (I := Fin n)).copies (I := Fin n)).pre
    (fun (x : EuclideanSpace ℝ J) (c k : Fin n) => (x (P k), x (T k c)))
    (by intros; rfl) (by intros; rfl)
  have trees := (padded (n := n)).copies (I := Fin n)
  have rivals := trees.pre
    (fun (z : Fin n → ℝ) (c j : Fin n) => if j = c then (0 : ℝ) else z j)
    (by intros; funext c j; by_cases h : j = c <;> simp [h])
    (by intros; funext c j; by_cases h : j = c <;> simp [h])
  have pair := ((keep (Nat.clog 2 n)).copies (I := Fin n)).both rivals
  have finish := ((relu.copies (I := Fin n)).pre
    (fun x : (Fin n → ℝ) × (Fin n → ℝ) => x.1 - x.2)
    (by intros; simp; abel) (by intros; simp [smul_sub])).post
    (fun x => WithLp.toLp 2 (fun c => M/4 * x c) : (Fin n → ℝ) → EuclideanSpace ℝ (Fin n))
    (by intros; ext; simp [mul_add]) (by intros; ext; simp; ring)
  have h := ((start.seq trees).seq pair).seq finish
  simp only [Fintype.card_fin] at h
  unfold units depth
  convert h using 1 <;> first | rfl | ring

end Net
end PolyReadout
