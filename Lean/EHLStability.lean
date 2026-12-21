import Mathlib

open scoped BigOperators
/-! Conditional energy stability for the normal-impact EHL scheme,
    Appendix C of arXiv:2612.11544.

    Abstract interface: B is the weighted compliance form,
    A is the frozen Reynolds form including the Stokes number,
    and F is the discrete vertical force. The pressure equation is
    expressed in weak form (for every test pressure q).
-/

namespace EHL

noncomputable section

variable {P : Type*} [AddCommGroup P]

-- Equation (86), proved from symmetry and subtraction-linearity.
theorem polarization (B : P → P → ℝ)
    (hsym : ∀ x y, B x y = B y x)
    (hsub : ∀ x y z, B x (y - z) = B x y - B x z)
    (a b : P) :
    B a (a - b) = (B a a - B b b + B (a - b) (a - b)) / 2 := by
  have hd : B (a - b) (a - b) = B a a - B a b - (B a b - B b b) := by
    calc
      B (a - b) (a - b) = B (a - b) a - B (a - b) b := hsub _ _ _
      _ = B a (a - b) - B b (a - b) := by
        rw [hsym (a - b) a, hsym (a - b) b]
      _ = B a a - B a b - (B a b - B b b) := by
        rw [hsub a a b, hsub b a b, hsym b a]
  rw [hd, hsub a a b]
  ring

def energy (B : P → P → ℝ) (M load dmin : ℝ)
    (p : P) (v d : ℝ) : ℝ :=
  B p p / 2 + M / 2 * v ^ 2 + load * (d - dmin)

def dissipation (B A : P → P → ℝ) (dt M : ℝ)
    (p0 p1 : P) (v0 v1 : ℝ) : ℝ :=
  dt * A p1 p1 + B (p1 - p0) (p1 - p0) / 2 + M / 2 * (v1 - v0) ^ 2

-- Equation (90), with the equivalent velocity-increment term.
-- No positivity assumptions are necessary for this algebraic identity
theorem energy_balance (B A : P → P → ℝ) (F : P → ℝ)
    (dt M load dmin : ℝ) (p0 p1 : P) (v0 v1 d0 d1 : ℝ)
    (hsym : ∀ x y, B x y = B y x)
    (hsub : ∀ x y z, B x (y - z) = B x y - B x z)
    (hpressure : ∀ q : P,
      B q (p1 - p0) + dt * A q p1 = -(dt * v1 * F q))
    (hnewton : M * (v1 - v0) = dt * (F p1 - load))
    (hposition : d1 - d0 = dt * v1) :
    energy B M load dmin p1 v1 d1 + dissipation B A dt M p0 p1 v0 v1 =
      energy B M load dmin p0 v0 d0 := by
  have hp := hpressure p1
  have hpol := polarization B hsym hsub p1 p0
  have hk : M / 2 * (v1 ^ 2 - v0 ^ 2) + M / 2 * (v1 - v0) ^ 2 =
      dt * v1 * (F p1 - load) := by
    linear_combination v1 * hnewton
  have hpot : load * (d1 - d0) = dt * load * v1 := by
    linear_combination load * hposition
  unfold energy dissipation
  linear_combination hp - hpol + hk + hpot

-- The paper's precise force-increment expression.
theorem kinetic_loss_force (dt M v0 v1 force load : ℝ)
    (hM : M ≠ 0)
    (hnewton : M * (v1 - v0) = dt * (force - load)) :
    M / 2 * (v1 - v0) ^ 2 = dt ^ 2 / (2 * M) * (force - load) ^ 2 := by
  have h : v1 - v0 = dt * (force - load) / M := by
    apply (eq_div_iff hM).2
    calc
      (v1 - v0) * M = M * (v1 - v0) := mul_comm _ _
      _ = dt * (force - load) := hnewton
  rw [h]
  field_simp [hM] <;> ring

-- The actual sign argument uses only positive semidefiniteness (PSD)
theorem dissipation_nonneg (B A : P → P → ℝ) (dt M : ℝ)
    (p0 p1 : P) (v0 v1 : ℝ)
    (hB : ∀ x, 0 ≤ B x x) (hA : ∀ x, 0 ≤ A x x)
    (ht : 0 ≤ dt) (hM : 0 ≤ M) :
    0 ≤ dissipation B A dt M p0 p1 v0 v1 := by
  unfold dissipation
  exact add_nonneg
    (add_nonneg (mul_nonneg ht (hA p1))
      (div_nonneg (hB (p1 - p0)) (by norm_num)))
    (mul_nonneg (div_nonneg hM (by norm_num)) (sq_nonneg _))

-- Unconditional-in-dt one-step stability.
theorem one_step_stability (B A : P → P → ℝ) (F : P → ℝ)
    (dt M load dmin : ℝ) (p0 p1 : P) (v0 v1 d0 d1 : ℝ)
    (hsym : ∀ x y, B x y = B y x)
    (hsub : ∀ x y z, B x (y - z) = B x y - B x z)
    (hB : ∀ x, 0 ≤ B x x) (hA : ∀ x, 0 ≤ A x x)
    (ht : 0 ≤ dt) (hM : 0 ≤ M)
    (hpressure : ∀ q : P,
      B q (p1 - p0) + dt * A q p1 = -(dt * v1 * F q))
    (hnewton : M * (v1 - v0) = dt * (F p1 - load))
    (hposition : d1 - d0 = dt * v1) :
    energy B M load dmin p1 v1 d1 ≤ energy B M load dmin p0 v0 d0 := by
  have hb := energy_balance B A F dt M load dmin p0 p1 v0 v1 d0 d1
    hsym hsub hpressure hnewton hposition
  have hl := dissipation_nonneg B A dt M p0 p1 v0 v1 hB hA ht hM
  linarith only [hb, hl]

-- Equation (75): a generic finite face representation. The weights
-- may absorb St and the boundary factor; jumps include boundary traces.
def faceForm {ι : Type*} [Fintype ι]
    (w : ι → ℝ) (jump : P → ι → ℝ) (p q : P) : ℝ :=
  ∑ f, w f * (jump p f * jump q f)

omit [AddCommGroup P] in
theorem faceForm_nonneg {ι : Type*} [Fintype ι]
    (w : ι → ℝ) (jump : P → ι → ℝ)
    (hw : ∀ f, 0 ≤ w f) (p : P) : 0 ≤ faceForm w jump p p := by
  unfold faceForm
  apply Finset.sum_nonneg
  intro f hf
  exact mul_nonneg (hw f) (mul_self_nonneg (jump p f))

-- Harmonic mean of the two cubed positive gaps.
def mobility (a b : ℝ) : ℝ := 2 * a ^ 3 * b ^ 3 / (a ^ 3 + b ^ 3)

theorem mobility_pos (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    0 < mobility a b := by
  unfold mobility
  positivity

-- Positive discrete gaps imply nonnegative frozen face dissipation,
-- including boundary faces when their geometric weights are nonnegative.
theorem frozen_form_nonneg {ι : Type*} [Fintype ι]
    (St : ℝ) (geom left right : ι → ℝ) (jump : P → ι → ℝ)
    (hSt : 0 ≤ St) (hg : ∀ f, 0 ≤ geom f)
    (hl : ∀ f, 0 < left f) (hr : ∀ f, 0 < right f) (p : P) :
    0 ≤ faceForm (fun f => St * geom f * mobility (left f) (right f)) jump p p := by
  apply faceForm_nonneg
  intro f
  exact mul_nonneg (mul_nonneg hSt (hg f)) (le_of_lt (mobility_pos _ _ (hl f) (hr f)))

-- Finite-horizon energy balance, by telescoping one-step identities.
-- The loss function can change at each step, as the gap does...
theorem cumulative_balance (E L : ℕ → ℝ) (N : ℕ)
    (hstep : ∀ n < N, E (n + 1) + L n = E n) :
    E N + ∑ n ∈ Finset.range N, L n = E 0 := by
  induction N with
  | zero => simp
  | succ N ih =>
    have hprev := ih (fun n hn => hstep n (Nat.lt_trans hn (Nat.lt_succ_self N)))
    have hlast := hstep N (Nat.lt_succ_self N)
    rw [Finset.sum_range_succ]
    linarith only [hprev, hlast]

theorem cumulative_stability (E L : ℕ → ℝ) (N : ℕ)
    (hstep : ∀ n < N, E (n + 1) + L n = E n)
    (hnonneg : ∀ n < N, 0 ≤ L n) : E N ≤ E 0 := by
  have hb := cumulative_balance E L N hstep
  have hl : 0 ≤ ∑ n ∈ Finset.range N, L n := by
    apply Finset.sum_nonneg
    intro n hn
    exact hnonneg n (Finset.mem_range.mp hn)
  linarith only [hb, hl]

-- Instantiation for a full numerical trajectory, up to a finite horizon N.
theorem trajectory_stability (B : P → P → ℝ) (A : ℕ → P → P → ℝ)
    (F : P → ℝ) (dt M load dmin : ℝ) (p : ℕ → P) (v d : ℕ → ℝ) (N : ℕ)
    (hsym : ∀ x y, B x y = B y x)
    (hsub : ∀ x y z, B x (y - z) = B x y - B x z)
    (hB : ∀ x, 0 ≤ B x x)
    (hA : ∀ n < N, ∀ x, 0 ≤ A n x x)
    (ht : 0 ≤ dt) (hM : 0 ≤ M)
    (hp : ∀ n < N, ∀ q : P,
      B q (p (n + 1) - p n) + dt * A n q (p (n + 1)) =
        -(dt * v (n + 1) * F q))
    (hk : ∀ n < N, M * (v (n + 1) - v n) = dt * (F (p (n + 1)) - load))
    (hd : ∀ n < N, d (n + 1) - d n = dt * v (n + 1)) :
    energy B M load dmin (p N) (v N) (d N) ≤
      energy B M load dmin (p 0) (v 0) (d 0) := by
  refine cumulative_stability
    (fun n => energy B M load dmin (p n) (v n) (d n))
    (fun n => dissipation B (A n) dt M (p n) (p (n + 1)) (v n) (v (n + 1)))
    N ?_ ?_
  · intro n hn
    exact energy_balance B (A n) F dt M load dmin (p n) (p (n + 1))
      (v n) (v (n + 1)) (d n) (d (n + 1)) hsym hsub (hp n hn) (hk n hn) (hd n hn)
  · intro n hn
    exact dissipation_nonneg B (A n) dt M (p n) (p (n + 1))
      (v n) (v (n + 1)) hB (hA n hn) ht hM

end

end EHL

#print axioms EHL.energy_balance
#print axioms EHL.one_step_stability
#print axioms EHL.cumulative_stability
#print axioms EHL.trajectory_stability
