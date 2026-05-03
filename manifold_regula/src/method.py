#!/usr/bin/env python3
"""
Manifold-Regularized HMMs: Geometric State Space Discovery via Riemannian Optimization.

Implements:
  1. Standard HMM (Baum-Welch / EM)
  2. MR-HMM (Manifold-Regularized HMM with SPD Riemannian metric via Cholesky)
  3. Neural HMM (Euclidean metric learning baseline)

Evaluates on:
  1. Synthetic Swiss Roll (structured manifold, N=8 states)
  2. Penn Treebank POS Tagging (real-world, N=12 tags)
  3. Unstructured i.i.d. data (negative test)

Output: method_out.json in exp_gen_sol_out schema format.
"""

from __future__ import annotations

import datetime
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil
from loguru import logger
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.datasets import make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

# ── Logging ───────────────────────────────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add("logs/run.log", rotation="30 MB", level="DEBUG")

# ── Hardware ─────────────────────────────────────────────────────────────────
def _detect_cpus() -> int:
    try:
        parts = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if parts[0] != "max":
            return math.ceil(int(parts[0]) / int(parts[1]))
    except (FileNotFoundError, ValueError):
        pass
    try:
        q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        p = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if q > 0:
            return math.ceil(q / p)
    except (FileNotFoundError, ValueError):
        pass
    return os.cpu_count() or 1

NUM_CPUS = _detect_cpus()
logger.info(f"Hardware: {NUM_CPUS} CPUs, pure-numpy mode")

SEED = 42
np.random.seed(SEED)

WORKSPACE = Path("/ai-inventor/aii_data/runs/run_d3-iWo8DI5H9/3_invention_loop/iter_1/gen_art/gen_art_experiment_1")

# ══════════════════════════════════════════════════════════════════════════════
# Numerically stable log-domain forward-backward
# ══════════════════════════════════════════════════════════════════════════════

def logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    out = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=False)) + m.squeeze(axis)
    return out


def log_gaussian_pdf_batch(X: np.ndarray, mu: np.ndarray, log_var: np.ndarray) -> np.ndarray:
    """Vectorised diagonal Gaussian log-density.
    X: (T, D), mu: (N, D), log_var: (N, D) -> (T, N)
    """
    T, D = X.shape
    N = mu.shape[0]
    diff = X[:, None, :] - mu[None, :, :]           # (T, N, D)
    log_p = -0.5 * (D * np.log(2 * np.pi)
                    + log_var[None, :, :].sum(-1)    # (1, N)
                    + (diff**2 / np.exp(log_var)[None, :, :]).sum(-1))  # (T, N)
    return log_p   # (T, N)


def forward_backward(log_A: np.ndarray, log_B: np.ndarray, log_pi: np.ndarray):
    """Log-domain forward-backward.  Returns (log_alpha, log_beta, log_lik)."""
    T, N = log_B.shape
    log_alpha = np.empty((T, N))
    log_alpha[0] = log_pi + log_B[0]
    for t in range(1, T):
        log_alpha[t] = logsumexp(log_alpha[t-1, :, None] + log_A, axis=0) + log_B[t]
    log_lik = logsumexp(log_alpha[-1], axis=0)

    log_beta = np.zeros((T, N))
    for t in range(T-2, -1, -1):
        log_beta[t] = logsumexp(log_A + log_B[t+1][None, :] + log_beta[t+1][None, :], axis=1)

    return log_alpha, log_beta, float(log_lik)


def compute_posteriors(log_alpha, log_beta, log_A, log_B, log_lik):
    """gamma (T,N) and xi (T-1,N,N)."""
    log_gamma = log_alpha + log_beta - log_lik
    gamma = np.exp(np.clip(log_gamma, -700, 0))
    gamma /= gamma.sum(1, keepdims=True) + 1e-300

    log_xi = (log_alpha[:-1, :, None] + log_A[None] + log_B[1:, None, :] + log_beta[1:, None, :] - log_lik)
    xi = np.exp(np.clip(log_xi, -700, 0))
    xi /= xi.sum((1, 2), keepdims=True) + 1e-300
    return gamma, xi


def viterbi(log_A, log_B, log_pi):
    T, N = log_B.shape
    delta = np.full((T, N), -np.inf)
    psi = np.zeros((T, N), int)
    delta[0] = log_pi + log_B[0]
    for t in range(1, T):
        trans = delta[t-1, :, None] + log_A
        psi[t] = trans.argmax(0)
        delta[t] = trans.max(0) + log_B[t]
    path = np.zeros(T, int)
    path[-1] = delta[-1].argmax()
    for t in range(T-2, -1, -1):
        path[t] = psi[t+1, path[t+1]]
    return path


# ══════════════════════════════════════════════════════════════════════════════
# Standard HMM
# ══════════════════════════════════════════════════════════════════════════════

class StandardHMM:
    def __init__(self, N, D, seed=SEED):
        rng = np.random.default_rng(seed)
        self.N, self.D = N, D
        self.log_pi = np.log(rng.dirichlet(np.ones(N)) + 1e-300)
        A = rng.dirichlet(np.ones(N), size=N)
        self.log_A = np.log(A + 1e-300)
        self.mu = rng.standard_normal((N, D))
        self.log_var = np.zeros((N, D))

    def _e_step(self, seqs):
        gammas, xis, total_ll = [], [], 0.0
        for obs in seqs:
            log_B = log_gaussian_pdf_batch(obs, self.mu, self.log_var)
            la, lb, ll = forward_backward(self.log_A, log_B, self.log_pi)
            g, x = compute_posteriors(la, lb, self.log_A, log_B, ll)
            gammas.append(g); xis.append(x); total_ll += ll
        return gammas, xis, total_ll

    def _m_step(self, seqs, gammas, xis):
        N, D = self.N, self.D
        pi = sum(g[0] for g in gammas)
        self.log_pi = np.log(pi / pi.sum() + 1e-300)
        xi_sum = sum(x.sum(0) for x in xis)
        A = xi_sum / (xi_sum.sum(1, keepdims=True) + 1e-300)
        self.log_A = np.log(A + 1e-300)
        gs = sum(g.sum(0) for g in gammas) + 1e-300
        mu = sum(g.T @ obs for g, obs in zip(gammas, seqs))
        self.mu = mu / gs[:, None]
        var = sum(np.einsum('tn,tnd->nd', g, (obs[:, None, :] - self.mu[None])**2)
                  for g, obs in zip(gammas, seqs))
        self.log_var = np.log(np.clip(var / gs[:, None], 1e-6, None))

    def fit(self, seqs, max_iter=50, tol=1e-5):
        lls, prev = [], -np.inf
        for it in range(max_iter):
            gs, xs, ll = self._e_step(seqs)
            self._m_step(seqs, gs, xs)
            lls.append(ll)
            if it > 3 and abs(ll - prev) / (abs(prev) + 1e-10) < tol:
                break
            prev = ll
        return lls

    def score(self, seqs):
        total = 0.0
        for obs in seqs:
            log_B = log_gaussian_pdf_batch(obs, self.mu, self.log_var)
            _, _, ll = forward_backward(self.log_A, log_B, self.log_pi)
            total += ll
        return total

    def decode(self, obs):
        log_B = log_gaussian_pdf_batch(obs, self.mu, self.log_var)
        return viterbi(self.log_A, log_B, self.log_pi)

    @property
    def transition_matrix(self):
        return np.exp(self.log_A)


# ══════════════════════════════════════════════════════════════════════════════
# MR-HMM: Manifold-Regularized HMM
# ══════════════════════════════════════════════════════════════════════════════

class MRHMM:
    """HMM with state embeddings on a learned Riemannian manifold.
    Transitions: a_ij = softmax_j[-λ·(φ_i-φ_j)^T g (φ_i-φ_j) + θ_ij]
    Metric: g = L L^T  (L lower-triangular, positive diagonal → SPD)
    """
    def __init__(self, N, D, manifold_dim=2, lam=0.1,
                 phi_lr=0.01, g_lr=0.001, theta_lr=0.01, seed=SEED):
        rng = np.random.default_rng(seed)
        self.N, self.D, self.d = N, D, manifold_dim
        self.lam = lam
        self.phi_lr, self.g_lr, self.theta_lr = phi_lr, g_lr, theta_lr
        self.phi = rng.standard_normal((N, manifold_dim)) * 0.1
        self.L = np.eye(manifold_dim)          # g = L @ L.T
        self.theta = np.zeros((N, N))
        self.mu = rng.standard_normal((N, D))
        self.log_var = np.zeros((N, D))
        self.log_pi = np.log(rng.dirichlet(np.ones(N)) + 1e-300)

    # ─── geometry helpers ──────────────────────────────────────────────────
    def _g(self):
        return self.L @ self.L.T

    def _dist_sq(self):
        """(N,N) matrix of d_g(phi_i, phi_j)^2."""
        g = self._g()
        diff = self.phi[:, None, :] - self.phi[None, :, :]  # (N,N,d)
        gd = diff @ g      # (N,N,d)
        return (gd * diff).sum(-1)   # (N,N)

    def _log_A(self):
        d_sq = self._dist_sq()
        logits = -self.lam * d_sq + self.theta
        logits -= logits.max(1, keepdims=True)
        A = np.exp(logits); A /= A.sum(1, keepdims=True) + 1e-300
        return np.log(A + 1e-300)

    # ─── E-step ────────────────────────────────────────────────────────────
    def _e_step(self, seqs, log_A):
        gammas, xis, total_ll = [], [], 0.0
        for obs in seqs:
            log_B = log_gaussian_pdf_batch(obs, self.mu, self.log_var)
            la, lb, ll = forward_backward(log_A, log_B, self.log_pi)
            g, x = compute_posteriors(la, lb, log_A, log_B, ll)
            gammas.append(g); xis.append(x); total_ll += ll
        return gammas, xis, total_ll

    # ─── M-step ────────────────────────────────────────────────────────────
    def _m_step_emissions(self, seqs, gammas):
        N, D = self.N, self.D
        pi = sum(g[0] for g in gammas)
        self.log_pi = np.log(pi / pi.sum() + 1e-300)
        gs = sum(g.sum(0) for g in gammas) + 1e-300
        mu = sum(g.T @ obs for g, obs in zip(gammas, seqs))
        self.mu = mu / gs[:, None]
        var = sum(np.einsum('tn,tnd->nd', g, (obs[:, None, :] - self.mu[None])**2)
                  for g, obs in zip(gammas, seqs))
        self.log_var = np.log(np.clip(var / gs[:, None], 1e-6, None))

    def _m_step_geometry(self, gammas, xis):
        """Gradient ascent on θ, φ, L."""
        # Recompute A from current params
        g = self._g()
        diff = self.phi[:, None, :] - self.phi[None, :, :]  # (N,N,d)
        gd = diff @ g
        d_sq = (gd * diff).sum(-1)
        logits = -self.lam * d_sq + self.theta
        logits -= logits.max(1, keepdims=True)
        A = np.exp(logits); A /= A.sum(1, keepdims=True) + 1e-300

        xi_sum = sum(x.sum(0) for x in xis)               # (N,N)
        gamma_i = sum(g_[:-1].sum(0) for g_ in gammas) + 1e-300  # (N,)

        # ∂ℓ/∂logit_ij = xi_sum_ij − γ_i · A_ij
        grad_logit = xi_sum - gamma_i[:, None] * A        # (N,N)

        # ── θ update ──────────────────────────────────────────────────────
        self.theta += self.theta_lr * grad_logit

        # ── φ update  (chain: logit_ij → d_sq_ij → φ_i, φ_j) ───────────
        # d(d_sq_ij)/d(φ_i) = 2 g(φ_i−φ_j),  d(d_sq_ij)/d(φ_j) = −2g(φ_i−φ_j)
        # ∂ℓ/∂logit × ∂logit/∂d_sq = grad_logit × (−λ)
        coeff = grad_logit * (-self.lam)     # (N,N)
        # grad_phi[i] = sum_j  coeff[i,j] * 2*g@diff[i,j]
        #             + sum_j  coeff[j,i] * (-2)*g@diff[j,i]
        two_gd = 2.0 * gd                              # (N,N,d)
        grad_phi = (
            np.einsum('ij,ijd->id', coeff, two_gd)    # row i sums
          - np.einsum('ji,jid->id', coeff, two_gd)    # col i sums (sign flip)
        )
        self.phi += self.phi_lr * grad_phi

        # ── L update  (chain: g = L L^T → d_sq → logit) ─────────────────
        # ∂ℓ/∂g = sum_{ij} coeff[i,j] * outer(diff[i,j], diff[i,j])
        grad_g = np.einsum('ij,ijd,ije->de', coeff, diff, diff)   # (d,d)
        # ∂g/∂L: g = LL^T → ∂tr(C^T g)/∂L = (C + C^T)L
        grad_L = (grad_g + grad_g.T) @ self.L
        self.L += self.g_lr * grad_L
        self.L = np.tril(self.L)
        for k in range(self.d):
            if self.L[k, k] <= 1e-6:
                self.L[k, k] = 1e-6

    # ─── Training loop ─────────────────────────────────────────────────────
    def fit(self, seqs, max_iter=50, tol=1e-5, lam_start=0.01, lam_end=None, anneal_iters=30):
        if lam_end is None:
            lam_end = self.lam
        lls, prev = [], -np.inf
        for it in range(max_iter):
            t_frac = min(it / max(anneal_iters, 1), 1.0)
            self.lam = lam_start + t_frac * (lam_end - lam_start)
            log_A = self._log_A()
            gammas, xis, ll = self._e_step(seqs, log_A)
            self._m_step_emissions(seqs, gammas)
            self._m_step_geometry(gammas, xis)
            lls.append(ll)
            if it > 3 and abs(ll - prev) / (abs(prev) + 1e-10) < tol:
                break
            prev = ll
        return lls

    def score(self, seqs):
        log_A = self._log_A()
        total = 0.0
        for obs in seqs:
            log_B = log_gaussian_pdf_batch(obs, self.mu, self.log_var)
            _, _, ll = forward_backward(log_A, log_B, self.log_pi)
            total += ll
        return total

    def decode(self, obs):
        log_A = self._log_A()
        log_B = log_gaussian_pdf_batch(obs, self.mu, self.log_var)
        return viterbi(log_A, log_B, self.log_pi)

    def learned_distances(self):
        return np.sqrt(np.clip(self._dist_sq(), 0, None))

    @property
    def transition_matrix(self):
        return np.exp(self._log_A())


# ══════════════════════════════════════════════════════════════════════════════
# Neural HMM
# ══════════════════════════════════════════════════════════════════════════════

class NeuralHMM:
    """HMM with Euclidean metric learning: a_ij = softmax_j[-||W(φ_i-φ_j)||²]."""
    def __init__(self, N, D, manifold_dim=2, phi_lr=0.01, seed=SEED):
        rng = np.random.default_rng(seed)
        self.N, self.D, self.d = N, D, manifold_dim
        self.phi_lr = phi_lr
        self.phi = rng.standard_normal((N, manifold_dim)) * 0.1
        self.W = np.eye(manifold_dim)
        self.mu = rng.standard_normal((N, D))
        self.log_var = np.zeros((N, D))
        self.log_pi = np.log(rng.dirichlet(np.ones(N)) + 1e-300)

    def _log_A(self):
        diff = self.phi[:, None, :] - self.phi[None, :, :]   # (N,N,d)
        Wd = diff @ self.W.T
        d_sq = (Wd * Wd).sum(-1)
        logits = -d_sq
        logits -= logits.max(1, keepdims=True)
        A = np.exp(logits); A /= A.sum(1, keepdims=True) + 1e-300
        return np.log(A + 1e-300)

    def _e_step(self, seqs, log_A):
        gammas, xis, total_ll = [], [], 0.0
        for obs in seqs:
            log_B = log_gaussian_pdf_batch(obs, self.mu, self.log_var)
            la, lb, ll = forward_backward(log_A, log_B, self.log_pi)
            g, x = compute_posteriors(la, lb, log_A, log_B, ll)
            gammas.append(g); xis.append(x); total_ll += ll
        return gammas, xis, total_ll

    def _m_step(self, seqs, gammas, xis):
        N, D = self.N, self.D
        pi = sum(g[0] for g in gammas)
        self.log_pi = np.log(pi / pi.sum() + 1e-300)
        gs = sum(g.sum(0) for g in gammas) + 1e-300
        mu = sum(g.T @ obs for g, obs in zip(gammas, seqs))
        self.mu = mu / gs[:, None]
        var = sum(np.einsum('tn,tnd->nd', g, (obs[:, None, :] - self.mu[None])**2)
                  for g, obs in zip(gammas, seqs))
        self.log_var = np.log(np.clip(var / gs[:, None], 1e-6, None))
        # geometry
        diff = self.phi[:, None, :] - self.phi[None, :, :]
        Wd = diff @ self.W.T
        d_sq = (Wd * Wd).sum(-1)
        logits = -d_sq
        logits -= logits.max(1, keepdims=True)
        A = np.exp(logits); A /= A.sum(1, keepdims=True) + 1e-300
        xi_sum = sum(x.sum(0) for x in xis)
        gamma_i = sum(g_[:-1].sum(0) for g_ in gammas) + 1e-300
        grad_logit = xi_sum - gamma_i[:, None] * A
        coeff = grad_logit * (-1.0)
        WtW = self.W.T @ self.W
        # grad phi
        grad_phi = np.zeros_like(self.phi)
        for i in range(N):
            grad_phi[i] += (coeff[i, :, None] * 2 * diff[i] @ WtW).sum(0)
            grad_phi[i] -= (coeff[:, i, None] * 2 * diff[:, i] @ WtW).sum(0)
        self.phi += self.phi_lr * grad_phi
        # grad W
        grad_W = np.zeros_like(self.W)
        for i in range(N):
            for j in range(N):
                grad_W += coeff[i, j] * (-2) * self.W @ np.outer(diff[i, j], diff[i, j])
        self.W += self.phi_lr * grad_W

    def fit(self, seqs, max_iter=50, tol=1e-5):
        lls, prev = [], -np.inf
        for it in range(max_iter):
            log_A = self._log_A()
            gammas, xis, ll = self._e_step(seqs, log_A)
            self._m_step(seqs, gammas, xis)
            lls.append(ll)
            if it > 3 and abs(ll - prev) / (abs(prev) + 1e-10) < tol:
                break
            prev = ll
        return lls

    def score(self, seqs):
        log_A = self._log_A()
        total = 0.0
        for obs in seqs:
            log_B = log_gaussian_pdf_batch(obs, self.mu, self.log_var)
            _, _, ll = forward_backward(log_A, log_B, self.log_pi)
            total += ll
        return total

    def decode(self, obs):
        log_A = self._log_A()
        log_B = log_gaussian_pdf_batch(obs, self.mu, self.log_var)
        return viterbi(log_A, log_B, self.log_pi)

    @property
    def transition_matrix(self):
        return np.exp(self._log_A())


# ══════════════════════════════════════════════════════════════════════════════
# Metrics
# ══════════════════════════════════════════════════════════════════════════════

def procrustes_error(phi_learned: np.ndarray, phi_true: np.ndarray) -> float:
    phi_l = phi_learned - phi_learned.mean(0)
    phi_t = phi_true - phi_true.mean(0)
    scale_t = np.linalg.norm(phi_t)
    if scale_t < 1e-10:
        return 1.0
    phi_t /= scale_t
    phi_l /= (np.linalg.norm(phi_l) + 1e-10)
    U, _, Vt = np.linalg.svd(phi_t.T @ phi_l)
    R = U @ Vt
    return float(np.linalg.norm(phi_l @ R.T - phi_t, 'fro'))


def accuracy_viterbi(model, seqs_test, states_test) -> float:
    correct, total = 0, 0
    for obs, true_states in zip(seqs_test, states_test):
        pred = model.decode(obs)
        n = min(len(pred), len(true_states))
        correct += int((pred[:n] == true_states[:n]).sum())
        total += n
    return correct / max(total, 1)


# ══════════════════════════════════════════════════════════════════════════════
# Data generation
# ══════════════════════════════════════════════════════════════════════════════

def make_swiss_roll_data(N_states=8, T=50, n_train=150, n_test=50, seed=SEED):
    rng = np.random.default_rng(seed)
    X, _ = make_swiss_roll(n_samples=600, noise=0.5, random_state=seed)
    km = KMeans(n_clusters=N_states, random_state=seed, n_init=10)
    km.fit(X)
    centers = km.cluster_centers_        # (N, 3)
    pca = PCA(n_components=2, random_state=seed)
    phi_true = pca.fit_transform(centers)  # (N, 2)
    dist_sq = np.sum((phi_true[:, None] - phi_true[None])**2, -1)
    A_true = np.exp(-1.0 * dist_sq)
    A_true /= A_true.sum(1, keepdims=True)
    mu_true = centers
    log_var_true = np.log(0.3**2 * np.ones((N_states, 3)))
    log_pi_true = np.log(np.ones(N_states) / N_states)

    def sample(T):
        states = [int(rng.choice(N_states))]
        for _ in range(T - 1):
            states.append(int(rng.choice(N_states, p=A_true[states[-1]])))
        obs = np.array([rng.multivariate_normal(mu_true[s], np.diag(np.exp(log_var_true[s])))
                        for s in states])
        return obs, np.array(states)

    train = [sample(T) for _ in range(n_train)]
    test  = [sample(T) for _ in range(n_test)]
    return dict(
        sequences_train=[t[0] for t in train], states_train=[t[1] for t in train],
        sequences_test =[t[0] for t in test],  states_test =[t[1] for t in test],
        phi_true=phi_true, A_true=A_true, N_states=N_states, D=3,
    )


def make_pos_data(N_tags=12, T_max=30, obs_dim=50, n_train=300, n_test=100, seed=SEED):
    """POS tagging via NLTK Penn Treebank (reduced scale for speed)."""
    try:
        import nltk
        nltk.download('treebank', quiet=True)
        from nltk.corpus import treebank
        from collections import Counter
        tagged = treebank.tagged_sents()
        if not tagged:
            return None
        tag_cnt = Counter(t for s in tagged for _, t in s)
        top = [t for t, _ in tag_cnt.most_common(N_tags)]
        tag2i = {t: i for i, t in enumerate(top)}
        valid = [[(w, t) for w, t in s if t in tag2i]
                 for s in tagged if sum(1 for _, t in s if t in tag2i) >= 5]
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(valid))
        n_train = min(n_train, int(len(valid) * 0.75))
        n_test  = min(n_test, len(valid) - n_train)
        train_idx = idx[:n_train]; test_idx = idx[n_train:n_train+n_test]
        # Random fixed word embeddings
        words = sorted({w for s in valid for w, _ in s})
        w2i = {w: i for i, w in enumerate(words)}
        rng2 = np.random.default_rng(seed + 1)
        emb = rng2.standard_normal((len(words), obs_dim))
        def s2arr(s):
            return (np.array([emb[w2i[w]] for w, _ in s[:T_max]]),
                    np.array([tag2i[t] for _, t in s[:T_max]], int))
        tr = [s2arr(valid[i]) for i in train_idx]
        te = [s2arr(valid[i]) for i in test_idx]
        # Linguistic distance from co-occurrence
        cooc = np.zeros((N_tags, N_tags))
        for i in train_idx:
            ts = [tag2i[t] for _, t in valid[i] if t in tag2i]
            for a, b in zip(ts[:-1], ts[1:]):
                cooc[a, b] += 1
        cooc += cooc.T + 1e-3
        cooc /= cooc.sum(1, keepdims=True)
        sim = cosine_similarity(cooc)
        D_ling = np.clip(1.0 - sim, 0, None)
        np.fill_diagonal(D_ling, 0)
        return dict(
            sequences_train=[t[0] for t in tr], states_train=[t[1] for t in tr],
            sequences_test =[t[0] for t in te], states_test =[t[1] for t in te],
            N_states=N_tags, D=obs_dim, D_linguistic=D_ling,
        )
    except Exception as e:
        logger.warning(f"POS data failed: {e}")
        return None


def make_unstructured_data(N_states=8, T=50, n_train=150, n_test=50, D=3, seed=SEED):
    rng = np.random.default_rng(seed)
    def sample(T):
        return rng.standard_normal((T, D)), rng.integers(0, N_states, T)
    tr = [sample(T) for _ in range(n_train)]
    te = [sample(T) for _ in range(n_test)]
    return dict(
        sequences_train=[t[0] for t in tr], states_train=[t[1] for t in tr],
        sequences_test =[t[0] for t in te], states_test =[t[1] for t in te],
        N_states=N_states, D=D,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Experiment runner
# ══════════════════════════════════════════════════════════════════════════════

def train_all(data, max_iter=50, manifold_dim=2, lam=0.1):
    """Train all 3 models and return (models_dict, results_dict)."""
    N, D = data['N_states'], data['D']
    tr, te = data['sequences_train'], data['sequences_test']
    models, results = {}, {}
    for name, factory in [
        ('StandardHMM', lambda: StandardHMM(N, D)),
        ('MR-HMM',      lambda: MRHMM(N, D, manifold_dim=manifold_dim, lam=lam)),
        ('NeuralHMM',   lambda: NeuralHMM(N, D, manifold_dim=manifold_dim)),
    ]:
        logger.info(f"  Training {name}...")
        t0 = time.time()
        m = factory()
        try:
            if name == 'MR-HMM':
                lls = m.fit(tr, max_iter=max_iter, lam_start=0.01, lam_end=lam, anneal_iters=30)
            else:
                lls = m.fit(tr, max_iter=max_iter)
            wall = time.time() - t0
            test_ll = m.score(te)
            r = {
                'train_log_likelihood': float(lls[-1]) if lls else float('nan'),
                'test_log_likelihood': float(test_ll),
                'test_log_likelihood_per_sample': float(test_ll / len(te)),
                'convergence_iterations': len(lls),
                'wall_clock_time_s': float(wall),
            }
            if name == 'MR-HMM':
                if 'phi_true' in data:
                    r['procrustes_error'] = float(procrustes_error(m.phi, data['phi_true']))
                if 'D_linguistic' in data:
                    N2 = data['N_states']
                    D_lrn = m.learned_distances()
                    r['spearman_rho'] = float(spearmanr(
                        D_lrn[np.triu_indices(N2, k=1)],
                        data['D_linguistic'][np.triu_indices(N2, k=1)])[0])
            if 'states_test' in data:
                r['accuracy_raw'] = accuracy_viterbi(m, te, data['states_test'])
            models[name] = m
            results[name] = r
            logger.info(f"    {name}: test_ll={test_ll:.1f}, iters={len(lls)}, t={wall:.1f}s")
        except Exception as e:
            import traceback
            logger.error(f"    {name} FAILED: {e}")
            results[name] = {'error': str(e)}
    std_ll = results.get('StandardHMM', {}).get('test_log_likelihood')
    if std_ll and std_ll != 0:
        for nm in ('MR-HMM', 'NeuralHMM'):
            if nm in results and 'test_log_likelihood' in results[nm]:
                results[nm]['likelihood_ratio_vs_standard'] = float(
                    results[nm]['test_log_likelihood'] / abs(std_ll))
    return models, results


def run_task(task_name, data, max_iter=50, manifold_dim=2, lam=0.1):
    N, D = data['N_states'], data['D']
    tr, te = data['sequences_train'], data['sequences_test']
    results = {}
    for name, factory in [
        ('StandardHMM', lambda: StandardHMM(N, D)),
        ('MR-HMM',      lambda: MRHMM(N, D, manifold_dim=manifold_dim, lam=lam)),
        ('NeuralHMM',   lambda: NeuralHMM(N, D, manifold_dim=manifold_dim)),
    ]:
        logger.info(f"  [{task_name}] {name}...")
        t0 = time.time()
        m = factory()
        try:
            if name == 'MR-HMM':
                lls = m.fit(tr, max_iter=max_iter, lam_start=0.01, lam_end=lam, anneal_iters=30)
            else:
                lls = m.fit(tr, max_iter=max_iter)
            wall = time.time() - t0
            test_ll = m.score(te)
            train_ll = lls[-1] if lls else float('nan')
            r = {
                'train_log_likelihood': float(train_ll),
                'test_log_likelihood': float(test_ll),
                'test_log_likelihood_per_sample': float(test_ll / len(te)),
                'convergence_iterations': len(lls),
                'wall_clock_time_s': float(wall),
                'train_lls': [float(x) for x in lls],
                'transition_matrix': m.transition_matrix.tolist(),
            }
            # task-specific
            if name == 'MR-HMM':
                if 'phi_true' in data:
                    r['procrustes_error'] = float(procrustes_error(m.phi, data['phi_true']))
                    r['phi_learned'] = m.phi.tolist()
                    r['g_metric'] = m._g().tolist()
                    r['final_lambda'] = float(m.lam)
                if 'D_linguistic' in data:
                    D_lrn = m.learned_distances()
                    r['spearman_rho'] = float(spearmanr(
                        D_lrn[np.triu_indices(N, k=1)],
                        data['D_linguistic'][np.triu_indices(N, k=1)]
                    )[0])
                    r['phi_learned'] = m.phi.tolist()
                    r['g_metric'] = m._g().tolist()
                    r['final_lambda'] = float(m.lam)
            if 'states_test' in data:
                r['accuracy_raw'] = accuracy_viterbi(m, te, data['states_test'])
            results[name] = r
            logger.info(f"    {name}: train={train_ll:.1f}, test={test_ll:.1f}, iters={len(lls)}, t={wall:.1f}s")
        except Exception as e:
            import traceback
            logger.error(f"    {name} FAILED: {e}")
            results[name] = {'error': str(e), 'traceback': traceback.format_exc()}

    # likelihood ratios
    std_ll = results.get('StandardHMM', {}).get('test_log_likelihood')
    if std_ll and std_ll != 0:
        for nm in ('MR-HMM', 'NeuralHMM'):
            if nm in results and 'test_log_likelihood' in results[nm]:
                results[nm]['likelihood_ratio_vs_standard'] = float(
                    results[nm]['test_log_likelihood'] / abs(std_ll))
    return results


def ablation_lambda(data, lam_vals, manifold_dim=2, max_iter=25):
    out = {}
    for lam in lam_vals:
        logger.info(f"  λ={lam}")
        m = MRHMM(data['N_states'], data['D'], manifold_dim=manifold_dim, lam=lam)
        try:
            lls = m.fit(data['sequences_train'], max_iter=max_iter,
                        lam_start=max(0.001, lam * 0.1), lam_end=lam)
            r = {'test_log_likelihood': float(m.score(data['sequences_test'])),
                 'convergence_iterations': len(lls)}
            if 'phi_true' in data:
                r['procrustes_error'] = float(procrustes_error(m.phi, data['phi_true']))
            out[f'lambda_{lam}'] = r
        except Exception as e:
            out[f'lambda_{lam}'] = {'error': str(e)}
    return out


def ablation_dim(data, dim_vals, lam=0.1, max_iter=25):
    out = {}
    for d in dim_vals:
        logger.info(f"  d={d}")
        m = MRHMM(data['N_states'], data['D'], manifold_dim=d, lam=lam)
        try:
            lls = m.fit(data['sequences_train'], max_iter=max_iter)
            r = {'test_log_likelihood': float(m.score(data['sequences_test'])),
                 'convergence_iterations': len(lls)}
            if 'phi_true' in data and d >= 2:
                phi2 = m.phi[:, :2]
                if phi2.shape[1] == 2:
                    r['procrustes_error'] = float(procrustes_error(phi2, data['phi_true']))
            out[f'dim_{d}'] = r
        except Exception as e:
            out[f'dim_{d}'] = {'error': str(e)}
    return out


def sample_complexity(data, sizes, manifold_dim=2, lam=0.1, max_iter=25):
    te = data['sequences_test']
    N, D = data['N_states'], data['D']
    out = {}
    for n in sizes:
        sub = data['sequences_train'][:n]
        row = {}
        for nm, fac in [('StandardHMM', lambda: StandardHMM(N, D)),
                        ('MR-HMM', lambda: MRHMM(N, D, manifold_dim=manifold_dim, lam=lam))]:
            try:
                m = fac(); m.fit(sub, max_iter=max_iter)
                row[nm] = float(m.score(te))
            except Exception as e:
                row[nm] = f'error:{e}'
        out[f'n_{n}'] = row
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

@logger.catch
def main():
    t_start = time.time()
    logger.info("=" * 60)
    logger.info("MR-HMM Experiment — Manifold-Regularized HMMs")
    logger.info("=" * 60)

    # ── Data ─────────────────────────────────────────────────────────────
    logger.info("Generating Swiss Roll data...")
    swiss = make_swiss_roll_data(N_states=8, T=50, n_train=150, n_test=50)
    logger.info(f"  {len(swiss['sequences_train'])} train / {len(swiss['sequences_test'])} test, D={swiss['D']}")

    logger.info("Loading POS data (reduced scale)...")
    pos = make_pos_data(N_tags=12, obs_dim=50, n_train=300, n_test=100)
    if pos:
        logger.info(f"  {len(pos['sequences_train'])} train / {len(pos['sequences_test'])} test, D={pos['D']}")
    else:
        logger.warning("  POS data unavailable — skipping")

    logger.info("Generating unstructured data...")
    unstruct = make_unstructured_data(N_states=8, T=50, n_train=150, n_test=50, D=3)

    # ── Train models ────────────────────────────────────────────────────────
    logger.info("\n── Swiss Roll ──")
    swiss_models, swiss_res = train_all(swiss, max_iter=50, manifold_dim=2, lam=0.1)

    pos_res = None
    pos_models = None
    if pos:
        logger.info("\n── POS Tagging ──")
        pos_models, pos_res = train_all(pos, max_iter=50, manifold_dim=3, lam=0.1)

    logger.info("\n── Unstructured (negative test) ──")
    uns_models, uns_res = train_all(unstruct, max_iter=50, manifold_dim=2, lam=0.1)

    # ── Ablations (max_iter=25) ─────────────────────────────────────────────
    logger.info("\n── Lambda ablation ──")
    lam_abl = ablation_lambda(swiss, [0.0, 0.01, 0.1, 0.5, 1.0], manifold_dim=2, max_iter=25)

    logger.info("\n── Dimension ablation ──")
    dim_abl = ablation_dim(swiss, [1, 2, 3, 5, 8], lam=0.1, max_iter=25)

    logger.info("\n── Sample complexity ──")
    samp = sample_complexity(swiss, [50, 100, 150], manifold_dim=2, lam=0.1, max_iter=25)

    # ── Build per-sequence examples with predict_* fields ──────────────────
    examples = []

    def seq_examples(task, data, models, res, extra_meta=None):
        """One example per test sequence; predict_* = Viterbi decoding per method."""
        exs = []
        te_seqs = data['sequences_test']
        te_states = data.get('states_test', [None] * len(te_seqs))
        method_names = ['StandardHMM', 'MR-HMM', 'NeuralHMM']
        for i, (obs, true_st) in enumerate(zip(te_seqs, te_states)):
            ex = {
                'input': json.dumps({
                    'task': task,
                    'seq_idx': i,
                    'observations': obs.tolist(),
                    'T': len(obs),
                    'D': obs.shape[1],
                }),
                'output': json.dumps({
                    'true_states': true_st.tolist() if true_st is not None else None,
                    'task_results': res,
                    'ablation_lambda': lam_abl if task == 'SwissRoll' else None,
                    'ablation_dim': dim_abl if task == 'SwissRoll' else None,
                    'sample_complexity': samp if task == 'SwissRoll' else None,
                }),
                'metadata_task': task,
                'metadata_seq_idx': i,
                'metadata_n_states': data['N_states'],
            }
            if extra_meta:
                ex.update({f'metadata_{k}': v for k, v in extra_meta.items()})
            # predict_* fields: Viterbi decoded states as string
            for mname in method_names:
                if mname in models:
                    pred = models[mname].decode(obs)
                    ex[f'predict_{mname.lower().replace("-", "_")}'] = json.dumps(pred.tolist())
            exs.append(ex)
        return exs

    examples += seq_examples('SwissRoll', swiss, swiss_models, swiss_res,
                             {'manifold_dim': 2, 'lambda': 0.1})
    if pos and pos_models:
        examples += seq_examples('POSTagging', pos, pos_models, pos_res,
                                 {'manifold_dim': 3, 'lambda': 0.1})
    examples += seq_examples('Unstructured', unstruct, uns_models, uns_res,
                             {'manifold_dim': 2, 'lambda': 0.1})

    # ── Success summary ────────────────────────────────────────────────────
    ss = {}
    mr_sw = swiss_res.get('MR-HMM', {})
    std_sw = swiss_res.get('StandardHMM', {})
    if mr_sw and std_sw:
        ss['swiss_procrustes_lt_015'] = bool(mr_sw.get('procrustes_error', 1.0) < 0.15)
        ss['swiss_procrustes_error'] = mr_sw.get('procrustes_error')
        ss['swiss_likelihood_ratio'] = mr_sw.get('likelihood_ratio_vs_standard')
    mr_un = uns_res.get('MR-HMM', {})
    if mr_un:
        ss['unstructured_ratio_le_105'] = bool(mr_un.get('likelihood_ratio_vs_standard', 2.0) <= 1.05)
        ss['unstructured_ratio'] = mr_un.get('likelihood_ratio_vs_standard')
    if pos_res:
        mr_pos = pos_res.get('MR-HMM', {})
        ss['pos_spearman_ge_065'] = bool(mr_pos.get('spearman_rho', 0) >= 0.65)
        ss['pos_spearman_rho'] = mr_pos.get('spearman_rho')
    logger.info(f"Total examples: {len(examples)}")

    logger.info(f"\nSuccess summary: {ss}")
    logger.info(f"Total wall time: {time.time()-t_start:.1f}s")

    output = {
        'metadata': {
            'method_name': 'Manifold-Regularized HMM (MR-HMM)',
            'description': (
                'HMM with state embeddings on a learned Riemannian manifold. '
                'Transitions: softmax(-λ d_g(φ_i,φ_j)² + θ_ij). '
                'SPD metric g=LL^T via Cholesky; optimized with gradient ascent.'
            ),
            'timestamp': datetime.datetime.utcnow().isoformat() + 'Z',
            'seed': SEED,
            'wall_clock_total_s': float(time.time() - t_start),
            'success_summary': ss,
            'tasks': ['SwissRoll', 'POSTagging' if pos else 'POSTagging_skipped', 'Unstructured'],
        },
        'datasets': [{'dataset': 'mr_hmm_experiments', 'examples': examples}],
    }

    out_path = WORKSPACE / 'method_out.json'
    out_path.write_text(json.dumps(output, indent=2))
    logger.info(f"Saved → {out_path}")
    return output


if __name__ == '__main__':
    main()
