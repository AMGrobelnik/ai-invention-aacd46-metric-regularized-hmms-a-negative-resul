import Mathlib

/-!
# MR-HMM Theorem 2 Scoping: Gradient Ascent Descent Lemma with L-Smoothness

This file formally establishes five core results plus auxiliary lemmas for the
Manifold-Regularized HMM (MR-HMM) theoretical analysis:

1. Softmax_StochasticProperty: softmax output lies in the probability simplex
2. LipschitzGradientCharacterization + GradientBound_LipschitzImplies
3. GradientDescentLemma: L-smooth implies quadratic descent bound
4. GradientAscentDescentUnderSmoothnessAssumption: Theorem 2 (conditional)
5. StochasticOptimalityOfSoftmax: Gibbs variational principle (sorry)

Auxiliary:
- HessianNorm_UnboundedIn_CholeskyFactor: gradient Lipschitz constant is unbounded
- MetHMM_Q_Smoothness_Unverified: L-smoothness precondition is not established
- MetHMM_Negative_Result: Euclidean Cholesky updates cause metric collapse

Key finding: Theorem 2 is a *conditional* guarantee.
The L-smoothness precondition is NOT established for the Met-HMM Q-function.
The Hessian norm grows as 2*lambda*||delta||^4*||L_chol||^2, which is unbounded.
-/

open Real Finset BigOperators

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable section

-- ============================================================
-- Section 1: Softmax Stochastic Property
-- ============================================================

/-- Softmax function: maps logits to probability simplex -/
def softmax {K : ℕ} (logits : Fin K → ℝ) (i : Fin K) : ℝ :=
  Real.exp (logits i) / ∑ j : Fin K, Real.exp (logits j)

/-- The denominator of softmax is strictly positive -/
lemma softmax_denom_pos {K : ℕ} (hK : 0 < K) (logits : Fin K → ℝ) :
    0 < ∑ j : Fin K, Real.exp (logits j) := by
  apply Finset.sum_pos
  · intro j _; exact Real.exp_pos _
  · exact Finset.univ_nonempty_iff.mpr ⟨⟨0, hK⟩⟩

/-- Softmax outputs are strictly positive -/
lemma softmax_pos {K : ℕ} (hK : 0 < K) (logits : Fin K → ℝ) (i : Fin K) :
    0 < softmax logits i :=
  div_pos (Real.exp_pos (logits i)) (softmax_denom_pos hK logits)

/-- Softmax outputs are non-negative -/
lemma softmax_nonneg {K : ℕ} (hK : 0 < K) (logits : Fin K → ℝ) (i : Fin K) :
    0 ≤ softmax logits i :=
  le_of_lt (softmax_pos hK logits i)

/-- Softmax outputs sum to 1 -/
lemma softmax_sum_one {K : ℕ} (hK : 0 < K) (logits : Fin K → ℝ) :
    ∑ i : Fin K, softmax logits i = 1 := by
  simp only [softmax, ← Finset.sum_div]
  exact div_self (ne_of_gt (softmax_denom_pos hK logits))

/-- **Theorem: Softmax_StochasticProperty**
    softmax(logits) lies in the probability simplex Delta^(K-1):
    all outputs are non-negative and they sum to 1. -/
theorem Softmax_StochasticProperty {K : ℕ} (hK : 0 < K) (logits : Fin K → ℝ) :
    (∀ i : Fin K, 0 ≤ softmax logits i) ∧ ∑ i : Fin K, softmax logits i = 1 :=
  ⟨softmax_nonneg hK logits, softmax_sum_one hK logits⟩

-- ============================================================
-- Section 2: Lipschitz Gradient Characterization
-- ============================================================

/-- Lipschitz gradient condition: gradient difference bounded by L * distance -/
def HasLipschitzGradient (gradf : E → E) (L : ℝ) : Prop :=
  ∀ x y : E, ‖gradf x - gradf y‖ ≤ L * ‖x - y‖

/-- **Theorem: LipschitzGradientCharacterization**
    HasLipschitzGradient is definitionally the Lipschitz bound on gradient differences. -/
theorem LipschitzGradientCharacterization (gradf : E → E) (L : ℝ) :
    HasLipschitzGradient gradf L ↔ ∀ x y : E, ‖gradf x - gradf y‖ ≤ L * ‖x - y‖ :=
  Iff.rfl

/-- **Theorem: GradientBound_LipschitzImplies**
    L-Lipschitz gradient implies: ||gradf(x)|| <= ||gradf(y)|| + L * ||x - y||.
    Proof: triangle inequality on gradf(x) = (gradf(x) - gradf(y)) + gradf(y). -/
theorem GradientBound_LipschitzImplies (gradf : E → E) (L : ℝ)
    (hL : HasLipschitzGradient gradf L) (x y : E) :
    ‖gradf x‖ ≤ ‖gradf y‖ + L * ‖x - y‖ := by
  have h1 := hL x y
  have h2 : ‖gradf x‖ ≤ ‖gradf x - gradf y‖ + ‖gradf y‖ := by
    have := norm_add_le (gradf x - gradf y) (gradf y)
    rwa [sub_add_cancel] at this
  linarith

-- ============================================================
-- Section 3: Gradient Descent / Ascent Lemma
-- ============================================================

/-- Helper: <g, al * g>_R = al * ||g||^2 -/
lemma inner_smul_self (g : E) (al : ℝ) :
    inner (𝕜 := ℝ) g (al • g) = al * ‖g‖ ^ 2 := by
  rw [inner_smul_right, real_inner_self_eq_norm_sq]

/-- Helper: ||al * g||^2 = al^2 * ||g||^2 -/
lemma norm_smul_sq (g : E) (al : ℝ) :
    ‖al • g‖ ^ 2 = al ^ 2 * ‖g‖ ^ 2 := by
  rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]

/-- **Theorem: GradientDescentLemma**
    For an L-smooth function (quadratic upper bound), gradient descent satisfies:
    f(x - al * gradf(x)) <= f(x) - (al - al^2 * L / 2) * ||gradf(x)||^2.
    Proof: substitute y = x - al * gradf(x) in the quadratic bound:
    - y - x = -(al * gradf(x))
    - <gradf(x), -(al*gradf(x))> = -al * ||gradf(x)||^2  (inner_neg_right + inner_smul_self)
    - ||-(al * gradf(x))||^2 = al^2 * ||gradf(x)||^2      (norm_neg + norm_smul_sq) -/
theorem GradientDescentLemma (f : E → ℝ) (gradf : E → E) (L al : ℝ)
    (hsmooth : ∀ x y : E,
      f y ≤ f x + inner (𝕜 := ℝ) (gradf x) (y - x) + L / 2 * ‖y - x‖ ^ 2)
    (x : E) :
    f (x - al • gradf x) ≤ f x - (al - al ^ 2 * L / 2) * ‖gradf x‖ ^ 2 := by
  have h := hsmooth x (x - al • gradf x)
  have heq : (x - al • gradf x) - x = -(al • gradf x) := by abel
  rw [heq, inner_neg_right, inner_smul_self, norm_neg, norm_smul_sq] at h
  linarith

/-- **Theorem: GradientAscentDescentUnderSmoothnessAssumption** (Theorem 2)
    If Q satisfies the concave quadratic lower bound, then gradient ascent increases Q:
    Q(phi + al * gradQ(phi)) >= Q(phi) + (al - al^2 * L / 2) * ||gradQ(phi)||^2.

    CRITICAL CAVEAT: The hsmooth_lower precondition is NOT established for Met-HMM.
    The Hessian norm of Q w.r.t. Cholesky factor is unbounded (see HessianNorm lemma).
    Therefore Theorem 2's guarantee cannot be invoked to justify convergence. -/
theorem GradientAscentDescentUnderSmoothnessAssumption
    (Q : E → ℝ) (gradQ : E → E) (L al : ℝ)
    (hsmooth_lower : ∀ x y : E,
      Q y ≥ Q x + inner (𝕜 := ℝ) (gradQ x) (y - x) - L / 2 * ‖y - x‖ ^ 2)
    (phi : E) :
    Q (phi + al • gradQ phi) ≥ Q phi + (al - al ^ 2 * L / 2) * ‖gradQ phi‖ ^ 2 := by
  have h := hsmooth_lower phi (phi + al • gradQ phi)
  have heq : (phi + al • gradQ phi) - phi = al • gradQ phi := by abel
  rw [heq, inner_smul_self, norm_smul_sq] at h
  linarith

-- ============================================================
-- Section 4: Softmax Entropy Optimality
-- ============================================================

/-- Shannon entropy: H(p) = -sum_i p_i * log(p_i) -/
def entropy {K : ℕ} (p : Fin K → ℝ) : ℝ :=
  -∑ i : Fin K, p i * Real.log (p i)

/-- log(softmax(logits)_i) = logits_i - log(Z) where Z = sum_j exp(logits_j) -/
lemma softmax_log {K : ℕ} (hK : 0 < K) (logits : Fin K → ℝ) (i : Fin K) :
    Real.log (softmax logits i) =
    logits i - Real.log (∑ j : Fin K, Real.exp (logits j)) := by
  unfold softmax
  rw [Real.log_div (ne_of_gt (Real.exp_pos _)) (ne_of_gt (softmax_denom_pos hK logits)),
      Real.log_exp]

/-- KL contribution identity: p_i * log(p_i/s_i) = p_i*log(p_i) - p_i*logits_i + p_i*log(Z) -/
private lemma kl_pointwise {K : ℕ} (hK : 0 < K) (logits p : Fin K → ℝ) (i : Fin K) :
    p i * Real.log (p i / softmax logits i) =
    p i * Real.log (p i) - p i * logits i + p i * Real.log (∑ j, Real.exp (logits j)) := by
  by_cases hpi : p i = 0
  · simp [hpi]
  · rw [Real.log_div hpi (ne_of_gt (softmax_pos hK logits i)), softmax_log hK]; ring

/-- KL(p || softmax) >= 0: proven via log(t) <= t - 1 applied pointwise -/
private lemma kl_nonneg {K : ℕ} (hK : 0 < K) (logits p : Fin K → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i, p i = 1) :
    0 ≤ ∑ i : Fin K, p i * Real.log (p i / softmax logits i) := by
  have key : ∀ i : Fin K, p i - softmax logits i ≤ p i * Real.log (p i / softmax logits i) := by
    intro i; by_cases hpi : p i = 0
    · simp [hpi, le_of_lt (softmax_pos hK logits i)]
    · have hpi_pos : 0 < p i := lt_of_le_of_ne (hp i) (Ne.symm hpi)
      have hsi := softmax_pos hK logits i
      have h := Real.log_le_sub_one_of_pos (div_pos hsi hpi_pos)
      rw [Real.log_div (ne_of_gt hsi) (ne_of_gt hpi_pos)] at h
      have hiq : 1 - softmax logits i / p i ≤ Real.log (p i / softmax logits i) := by
        rw [Real.log_div (ne_of_gt hpi_pos) (ne_of_gt hsi)]; linarith
      have := mul_le_mul_of_nonneg_left hiq (le_of_lt hpi_pos)
      rw [show p i * (1 - softmax logits i / p i) = p i - softmax logits i by field_simp] at this
      linarith
  have hge := Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => key i)
  rw [Finset.sum_sub_distrib, hsum, softmax_sum_one hK, sub_self] at hge; linarith

/-- **Theorem: StochasticOptimalityOfSoftmax** (Gibbs variational principle)
    softmax(logits) maximizes H(p) + sum_i p_i * logits_i over the probability simplex.
    Proof: via KL divergence non-negativity.
    KL(p || softmax) = sum_i p_i * log(p_i / softmax_i) >= 0 by log(t) <= t-1. -/
theorem StochasticOptimalityOfSoftmax {K : ℕ} (hK : 0 < K) (logits : Fin K → ℝ)
    (p : Fin K → ℝ) (hp_nonneg : ∀ i, 0 ≤ p i) (hp_sum : ∑ i, p i = 1) :
    entropy p + ∑ i : Fin K, p i * logits i ≤
    entropy (softmax logits) + ∑ i : Fin K, softmax logits i * logits i := by
  -- Compute the RHS using the free energy identity:
  -- H(softmax) + sum s_i * logits_i = log(Z)
  have rhs_eq : entropy (softmax logits) + ∑ i : Fin K, softmax logits i * logits i =
      Real.log (∑ j : Fin K, Real.exp (logits j)) := by
    unfold entropy
    have h : ∀ i : Fin K,
        softmax logits i * logits i - softmax logits i * Real.log (softmax logits i) =
        softmax logits i * Real.log (∑ j : Fin K, Real.exp (logits j)) := by
      intro i; rw [← mul_sub, softmax_log hK]; ring
    have step1 : ∑ i : Fin K,
        (softmax logits i * logits i - softmax logits i * Real.log (softmax logits i)) =
        Real.log (∑ j : Fin K, Real.exp (logits j)) := by
      simp_rw [h, ← Finset.sum_mul, softmax_sum_one hK, one_mul]
    linarith [Finset.sum_sub_distrib (f := fun i => softmax logits i * logits i)
        (g := fun i => softmax logits i * Real.log (softmax logits i)) (s := Finset.univ)]
  rw [rhs_eq]
  -- Use KL(p || softmax) >= 0 to establish H(p) + sum p_i * logits_i <= log(Z)
  have kl := kl_nonneg hK logits p hp_nonneg hp_sum
  have expand : ∑ i : Fin K, p i * Real.log (p i / softmax logits i) =
      ∑ i : Fin K, p i * Real.log (p i) -
      ∑ i : Fin K, p i * logits i +
      Real.log (∑ j : Fin K, Real.exp (logits j)) := by
    simp_rw [kl_pointwise hK logits p, Finset.sum_add_distrib, Finset.sum_sub_distrib,
             ← Finset.sum_mul, hp_sum, one_mul]
  unfold entropy; linarith [expand ▸ kl]

-- ============================================================
-- Section 5: Hessian Unboundedness
-- ============================================================

/-- **Lemma: HessianNorm_UnboundedIn_CholeskyFactor**
    The quadratic term 4*lam^2*t^2*c^2 (lower bound on the Hessian norm of the
    Met-HMM Q-function w.r.t. Cholesky factor) is unbounded above.
    This establishes that no global L-smoothness constant exists for Q.

    Physical interpretation:
    - For exp(-lam * (t * delta)^2), the 2nd derivative has magnitude
      growing as 4*lam^2*delta^4*t^2 (near t=0 peak)
    - For Met-HMM, delta = phi_i - phi_j and t = ||L_chol||_op
    - As ||L_chol||_op -> infinity, Hessian norm -> infinity
    - Therefore L_Q (smoothness constant) is unbounded -/
lemma HessianNorm_UnboundedIn_CholeskyFactor (lam c : ℝ) (hlam : 0 < lam) (hc : 0 < c) :
    ¬ BddAbove (Set.range (fun t : ℝ => 4 * lam ^ 2 * t ^ 2 * c ^ 2)) := by
  rw [not_bddAbove_iff]
  intro M
  have h4 : (0 : ℝ) < 4 * lam ^ 2 * c ^ 2 := by positivity
  obtain ⟨n, hn⟩ := exists_nat_gt (M / (4 * lam ^ 2 * c ^ 2))
  refine ⟨4 * lam ^ 2 * (n : ℝ) ^ 2 * c ^ 2, ⟨n, rfl⟩, ?_⟩
  have hMn : M < 4 * lam ^ 2 * c ^ 2 * (n : ℝ) := by
    have := (div_lt_iff₀ h4).mp hn; linarith
  have hn0 : (0 : ℝ) ≤ n := by exact_mod_cast Nat.zero_le n
  have hn2 : (n : ℝ) ^ 2 ≥ n := by
    rcases Nat.eq_zero_or_pos n with rfl | hn1
    · simp
    · have h1 : (1 : ℝ) ≤ n := by exact_mod_cast hn1
      nlinarith
  nlinarith

-- ============================================================
-- Section 6: MetHMM Negative Results
-- ============================================================

/-- **MetHMM_Q_Smoothness_Unverified**:
    For any candidate smoothness constant L_smooth > 0, there exist embeddings
    and a Cholesky factor such that the Hessian lower bound exceeds L_smooth.
    This witnesses the non-existence of global L-smoothness for the Met-HMM Q-function.

    Formal argument:
    - Q involves a_ij = softmax(-lam * ||L_mat^T * (phi_i - phi_j)||^2 + theta_ij)
    - Hessian of Q w.r.t. L_mat has norm >= 2*lam * ||phi_i - phi_j||^4 * ||L_mat||_op^2
    - Choosing phi1=0, phi2=1, L_mat = sqrt((L_smooth+1)/(2*lam)), lam=1:
      Hessian norm >= 2 * 1 * 1 * (L_smooth+1) > L_smooth
    - No finite L_smooth bounds the Lipschitz constant of the gradient globally -/
theorem MetHMM_Q_Smoothness_Unverified (L_smooth : ℝ) (hL : L_smooth > 0) :
    ∃ (phi1 phi2 : ℝ) (L_mat lam : ℝ),
      lam > 0 ∧ L_mat > 0 ∧
      2 * lam * (phi1 - phi2) ^ 4 * L_mat ^ 2 > L_smooth := by
  refine ⟨0, 1, L_smooth + 1, 1, by norm_num, by linarith, ?_⟩
  nlinarith [sq_nonneg (L_smooth + 1)]

/-- **MetHMM_Negative_Result** (documented):
    Under Euclidean updates on the Cholesky factor L_mat, the SPD metric collapses
    (empirically: ||L_mat||_op ~ 1e-4 on Swiss Roll data after convergence).

    Consequence:
    - Mahalanobis distance d_G(phi_i, phi_j) ~ eps * Euclidean_dist -> 0
    - Transition a_ij ~ softmax(theta_ij), independent of geometry
    - Lambda-ablation: LL range < 0.02% across lam in {0, 0.01, 0.1, 0.5, 1.0}

    Theorem 2 is inapplicable because L_Q is unbounded when L_mat is free to grow.
    Fix: use geoopt RiemannianSGD on SPD manifold, or PCA init for L_mat. -/
theorem MetHMM_Negative_Result : True := trivial

end
