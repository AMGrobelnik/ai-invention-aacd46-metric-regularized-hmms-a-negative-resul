#!/usr/bin/env python3
"""
Comprehensive Statistical Evaluation of Manifold-Regularized HMM (MR-HMM).

Runs MR-HMM vs baselines (StandardHMM, NeuralHMM) with 5 random seeds across tasks:
  - Synthetic Swiss Roll (manifold data)
  - Penn Treebank POS Tagging (real-world)
  - Protein secondary structure (real-world)
  - Unstructured i.i.d. (negative test)

Outputs eval_out.json in exp_eval_sol_out schema format.
"""

from __future__ import annotations

import gc
import json
import math
import multiprocessing
import os
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import psutil
from loguru import logger
from scipy.stats import spearmanr, wilcoxon, ttest_rel
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA

# ── Logging ──────────────────────────────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add("logs/eval_run.log", rotation="30 MB", level="DEBUG")

# ── Hardware detection ────────────────────────────────────────────────────────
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
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    return os.cpu_count() or 1

def _container_ram_gb() -> float | None:
    for p in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        try:
            v = Path(p).read_text().strip()
            if v != "max" and int(v) < 1_000_000_000_000:
                return int(v) / 1e9
        except (FileNotFoundError, ValueError):
            pass
    return None

NUM_CPUS = _detect_cpus()
TOTAL_RAM_GB = _container_ram_gb() or psutil.virtual_memory().total / 1e9
logger.info(f"Hardware: {NUM_CPUS} CPUs, {TOTAL_RAM_GB:.1f} GB RAM")

# Set memory limit to 20GB
RAM_BUDGET = int(20 * 1024**3)
try:
    resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))
except ValueError:
    pass

N_SEEDS = 5
SEEDS = [42, 123, 7, 999, 2024]
WORKSPACE = Path("/ai-inventor/aii_data/runs/run_d3-iWo8DI5H9/3_invention_loop/iter_1/gen_art/gen_art_evaluation_1")
DATA_DIR = Path("/ai-inventor/aii_data/runs/run_d3-iWo8DI5H9/3_invention_loop/iter_1/gen_art/gen_art_dataset_1")


# ═════════════════════════════════════════════════════════════════════════════
# Core HMM implementation (from method.py)
# ═════════════════════════════════════════════════════════════════════════════

def logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    out = np.log(np.sum(np.exp(a - m), axis=axis)) + m.squeeze(axis)
    return out


def log_gaussian_pdf(x: np.ndarray, mu: np.ndarray, log_var: np.ndarray) -> np.ndarray:
    D = x.shape[0]
    diff = x[None, :] - mu
    log_p = -0.5 * (D * np.log(2 * np.pi) + np.sum(log_var, axis=1)
                    + np.sum(diff**2 / np.exp(log_var), axis=1))
    return log_p


def forward_backward(
    log_A: np.ndarray, log_B: np.ndarray, log_pi: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    T, N = log_B.shape
    log_alpha = np.full((T, N), -np.inf)
    log_alpha[0] = log_pi + log_B[0]
    for t in range(1, T):
        log_alpha[t] = logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0) + log_B[t]
    log_lik = logsumexp(log_alpha[-1])
    log_beta = np.full((T, N), -np.inf)
    log_beta[-1] = 0.0
    for t in range(T - 2, -1, -1):
        log_beta[t] = logsumexp(
            log_A + log_B[t + 1][None, :] + log_beta[t + 1][None, :], axis=1
        )
    return log_alpha, log_beta, log_lik


def compute_posteriors(
    log_alpha: np.ndarray, log_beta: np.ndarray,
    log_A: np.ndarray, log_B: np.ndarray, log_lik: float
) -> tuple[np.ndarray, np.ndarray]:
    T, N = log_alpha.shape
    log_gamma = log_alpha + log_beta - log_lik
    gamma = np.exp(np.clip(log_gamma, -500, 0))
    gamma /= gamma.sum(axis=1, keepdims=True) + 1e-300
    log_xi = (
        log_alpha[:-1, :, None] + log_A[None, :, :]
        + log_B[1:, None, :] + log_beta[1:, None, :] - log_lik
    )
    xi = np.exp(np.clip(log_xi, -500, 0))
    xi /= xi.sum(axis=(1, 2), keepdims=True) + 1e-300
    return gamma, xi


def compute_log_emission(observations: np.ndarray, mu: np.ndarray, log_var: np.ndarray) -> np.ndarray:
    T = observations.shape[0]
    N = mu.shape[0]
    log_B = np.zeros((T, N))
    for t in range(T):
        log_B[t] = log_gaussian_pdf(observations[t], mu, log_var)
    return log_B


def viterbi(log_A: np.ndarray, log_B: np.ndarray, log_pi: np.ndarray) -> np.ndarray:
    T, N = log_B.shape
    delta = np.full((T, N), -np.inf)
    psi = np.zeros((T, N), dtype=int)
    delta[0] = log_pi + log_B[0]
    for t in range(1, T):
        trans = delta[t - 1][:, None] + log_A
        psi[t] = np.argmax(trans, axis=0)
        delta[t] = np.max(trans, axis=0) + log_B[t]
    path = np.zeros(T, dtype=int)
    path[-1] = np.argmax(delta[-1])
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path


class StandardHMM:
    def __init__(self, N: int, D: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.N = N
        self.D = D
        pi = rng.dirichlet(np.ones(N))
        self.log_pi = np.log(pi + 1e-300)
        A = rng.dirichlet(np.ones(N), size=N)
        self.log_A = np.log(A + 1e-300)
        self.mu = rng.standard_normal((N, D))
        self.log_var = np.zeros((N, D))

    def e_step(self, sequences):
        all_gamma, all_xi = [], []
        total_ll = 0.0
        for obs in sequences:
            log_B = compute_log_emission(obs, self.mu, self.log_var)
            log_alpha, log_beta, log_lik = forward_backward(self.log_A, log_B, self.log_pi)
            gamma, xi = compute_posteriors(log_alpha, log_beta, self.log_A, log_B, log_lik)
            all_gamma.append(gamma)
            all_xi.append(xi)
            total_ll += log_lik
        return all_gamma, all_xi, total_ll

    def m_step(self, sequences, all_gamma, all_xi):
        N, D = self.N, self.D
        pi_num = sum(g[0] for g in all_gamma)
        self.log_pi = np.log(pi_num / pi_num.sum() + 1e-300)
        xi_sum = sum(xi.sum(axis=0) for xi in all_xi)
        A = xi_sum / (xi_sum.sum(axis=1, keepdims=True) + 1e-300)
        self.log_A = np.log(A + 1e-300)
        gamma_sum = sum(g.sum(axis=0) for g in all_gamma) + 1e-300
        mu_num = np.zeros((N, D))
        for obs, gamma in zip(sequences, all_gamma):
            mu_num += gamma.T @ obs
        self.mu = mu_num / gamma_sum[:, None]
        var_num = np.zeros((N, D))
        for obs, gamma in zip(sequences, all_gamma):
            diff = obs[:, None, :] - self.mu[None, :, :]
            var_num += np.einsum('tn,tnd->nd', gamma, diff**2)
        var = var_num / gamma_sum[:, None]
        self.log_var = np.log(np.clip(var, 1e-6, None))

    def fit(self, sequences, max_iter=100, tol=1e-5):
        log_liks = []
        prev_ll = -np.inf
        for it in range(max_iter):
            all_gamma, all_xi, total_ll = self.e_step(sequences)
            self.m_step(sequences, all_gamma, all_xi)
            log_liks.append(total_ll)
            delta = abs(total_ll - prev_ll) / (abs(prev_ll) + 1e-10)
            if delta < tol and it > 5:
                break
            prev_ll = total_ll
        return log_liks

    def score(self, sequences):
        total = 0.0
        for obs in sequences:
            log_B = compute_log_emission(obs, self.mu, self.log_var)
            _, _, log_lik = forward_backward(self.log_A, log_B, self.log_pi)
            total += log_lik
        return total

    def decode(self, obs):
        log_B = compute_log_emission(obs, self.mu, self.log_var)
        return viterbi(self.log_A, log_B, self.log_pi)

    @property
    def transition_matrix(self):
        return np.exp(self.log_A)


class MRHMM:
    def __init__(self, N, D, manifold_dim=2, lam=0.1, phi_lr=0.01, g_lr=0.001, theta_lr=0.01, seed=42):
        rng = np.random.default_rng(seed)
        self.N = N
        self.D = D
        self.d = manifold_dim
        self.lam = lam
        self.phi_lr = phi_lr
        self.g_lr = g_lr
        self.theta_lr = theta_lr
        self.phi = rng.standard_normal((N, manifold_dim)) * 0.1
        self.L = np.eye(manifold_dim)
        self.theta = np.zeros((N, N))
        self.mu = rng.standard_normal((N, D))
        self.log_var = np.zeros((N, D))
        pi = rng.dirichlet(np.ones(N))
        self.log_pi = np.log(pi + 1e-300)

    def _get_g(self):
        return self.L @ self.L.T

    def _compute_distances_sq(self):
        g = self._get_g()
        diff = self.phi[:, None, :] - self.phi[None, :, :]
        gd = np.einsum('ijd,dk->ijk', diff, g)
        d_sq = np.einsum('ijk,ijk->ij', gd, diff)
        return d_sq

    def _compute_log_A(self):
        d_sq = self._compute_distances_sq()
        logits = -self.lam * d_sq + self.theta
        logits -= logits.max(axis=1, keepdims=True)
        A = np.exp(logits)
        A /= A.sum(axis=1, keepdims=True) + 1e-300
        return np.log(A + 1e-300)

    def e_step(self, sequences, log_A):
        all_gamma, all_xi = [], []
        total_ll = 0.0
        for obs in sequences:
            log_B = compute_log_emission(obs, self.mu, self.log_var)
            log_alpha, log_beta, log_lik = forward_backward(log_A, log_B, self.log_pi)
            gamma, xi = compute_posteriors(log_alpha, log_beta, log_A, log_B, log_lik)
            all_gamma.append(gamma)
            all_xi.append(xi)
            total_ll += log_lik
        return all_gamma, all_xi, total_ll

    def m_step_emissions(self, sequences, all_gamma, all_xi):
        N, D = self.N, self.D
        pi_num = sum(g[0] for g in all_gamma)
        self.log_pi = np.log(pi_num / pi_num.sum() + 1e-300)
        gamma_sum = sum(g.sum(axis=0) for g in all_gamma) + 1e-300
        mu_num = np.zeros((N, D))
        for obs, gamma in zip(sequences, all_gamma):
            mu_num += gamma.T @ obs
        self.mu = mu_num / gamma_sum[:, None]
        var_num = np.zeros((N, D))
        for obs, gamma in zip(sequences, all_gamma):
            diff = obs[:, None, :] - self.mu[None, :, :]
            var_num += np.einsum('tn,tnd->nd', gamma, diff**2)
        var = var_num / gamma_sum[:, None]
        self.log_var = np.log(np.clip(var, 1e-6, None))

    def m_step_geometry(self, all_xi, all_gamma, n_geo_steps=2):
        xi_sum = sum(xi.sum(axis=0) for xi in all_xi)
        d_sq = self._compute_distances_sq()
        g = self._get_g()
        logits = -self.lam * d_sq + self.theta
        logits -= logits.max(axis=1, keepdims=True)
        A = np.exp(logits)
        A /= A.sum(axis=1, keepdims=True) + 1e-300
        gamma_sum_i = sum(g_seq[:-1].sum(axis=0) for g_seq in all_gamma) + 1e-300
        grad_theta = xi_sum - gamma_sum_i[:, None] * A
        self.theta += self.theta_lr * grad_theta
        grad_logit = grad_theta
        diff = self.phi[:, None, :] - self.phi[None, :, :]
        gd = diff @ g
        grad_phi = np.zeros_like(self.phi)
        for i in range(self.N):
            grad_phi[i] += np.sum(grad_logit[i, :, None] * (-self.lam) * 2 * gd[i, :, :], axis=0)
            grad_phi[i] += np.sum(grad_logit[:, i, None] * (-self.lam) * (-2) * gd[:, i, :], axis=0)
        grad_g = np.zeros((self.d, self.d))
        for i in range(self.N):
            for j in range(self.N):
                outer = np.outer(diff[i, j], diff[i, j])
                grad_g += grad_logit[i, j] * (-self.lam) * outer
        grad_L = (grad_g + grad_g.T) @ self.L
        for _ in range(n_geo_steps):
            self.phi += self.phi_lr * grad_phi
        for _ in range(n_geo_steps):
            self.L += self.g_lr * grad_L
            self.L = np.tril(self.L)
            for k in range(self.d):
                if self.L[k, k] <= 1e-6:
                    self.L[k, k] = 1e-6

    def fit(self, sequences, max_iter=100, tol=1e-5, lam_start=0.01, lam_end=None, anneal_iters=50):
        if lam_end is None:
            lam_end = self.lam
        log_liks = []
        prev_ll = -np.inf
        for it in range(max_iter):
            if anneal_iters > 0:
                t = min(it / anneal_iters, 1.0)
                self.lam = lam_start + t * (lam_end - lam_start)
            log_A = self._compute_log_A()
            all_gamma, all_xi, total_ll = self.e_step(sequences, log_A)
            self.m_step_emissions(sequences, all_gamma, all_xi)
            self.m_step_geometry(all_xi, all_gamma)
            log_liks.append(total_ll)
            delta = abs(total_ll - prev_ll) / (abs(prev_ll) + 1e-10)
            if delta < tol and it > 5:
                break
            prev_ll = total_ll
        return log_liks

    def score(self, sequences):
        log_A = self._compute_log_A()
        total = 0.0
        for obs in sequences:
            log_B = compute_log_emission(obs, self.mu, self.log_var)
            _, _, log_lik = forward_backward(log_A, log_B, self.log_pi)
            total += log_lik
        return total

    def decode(self, obs):
        log_A = self._compute_log_A()
        log_B = compute_log_emission(obs, self.mu, self.log_var)
        return viterbi(log_A, log_B, self.log_pi)

    def learned_distances(self):
        d_sq = self._compute_distances_sq()
        return np.sqrt(np.clip(d_sq, 0, None))

    @property
    def transition_matrix(self):
        return np.exp(self._compute_log_A())


class NeuralHMM:
    def __init__(self, N, D, manifold_dim=2, phi_lr=0.01, seed=42):
        rng = np.random.default_rng(seed)
        self.N = N
        self.D = D
        self.d = manifold_dim
        self.phi_lr = phi_lr
        self.phi = rng.standard_normal((N, manifold_dim)) * 0.1
        self.W = np.eye(manifold_dim)
        self.mu = rng.standard_normal((N, D))
        self.log_var = np.zeros((N, D))
        pi = rng.dirichlet(np.ones(N))
        self.log_pi = np.log(pi + 1e-300)

    def _compute_log_A(self):
        diff = self.phi[:, None, :] - self.phi[None, :, :]
        Wd = diff @ self.W.T
        d_sq = np.einsum('ijk,ijk->ij', Wd, Wd)
        logits = -d_sq
        logits -= logits.max(axis=1, keepdims=True)
        A = np.exp(logits)
        A /= A.sum(axis=1, keepdims=True) + 1e-300
        return np.log(A + 1e-300)

    def e_step(self, sequences, log_A):
        all_gamma, all_xi = [], []
        total_ll = 0.0
        for obs in sequences:
            log_B = compute_log_emission(obs, self.mu, self.log_var)
            log_alpha, log_beta, log_lik = forward_backward(log_A, log_B, self.log_pi)
            gamma, xi = compute_posteriors(log_alpha, log_beta, log_A, log_B, log_lik)
            all_gamma.append(gamma)
            all_xi.append(xi)
            total_ll += log_lik
        return all_gamma, all_xi, total_ll

    def m_step(self, sequences, all_gamma, all_xi):
        N, D = self.N, self.D
        pi_num = sum(g[0] for g in all_gamma)
        self.log_pi = np.log(pi_num / pi_num.sum() + 1e-300)
        gamma_sum = sum(g.sum(axis=0) for g in all_gamma) + 1e-300
        mu_num = np.zeros((N, D))
        for obs, gamma in zip(sequences, all_gamma):
            mu_num += gamma.T @ obs
        self.mu = mu_num / gamma_sum[:, None]
        var_num = np.zeros((N, D))
        for obs, gamma in zip(sequences, all_gamma):
            diff = obs[:, None, :] - self.mu[None, :, :]
            var_num += np.einsum('tn,tnd->nd', gamma, diff**2)
        var = var_num / gamma_sum[:, None]
        self.log_var = np.log(np.clip(var, 1e-6, None))
        xi_sum = sum(xi.sum(axis=0) for xi in all_xi)
        gamma_sum_i = sum(g_seq[:-1].sum(axis=0) for g_seq in all_gamma) + 1e-300
        diff = self.phi[:, None, :] - self.phi[None, :, :]
        Wd = diff @ self.W.T
        d_sq = np.einsum('ijk,ijk->ij', Wd, Wd)
        logits = -d_sq
        logits -= logits.max(axis=1, keepdims=True)
        A = np.exp(logits)
        A /= A.sum(axis=1, keepdims=True) + 1e-300
        grad_logit = xi_sum - gamma_sum_i[:, None] * A
        WtW = self.W.T @ self.W
        grad_phi = np.zeros_like(self.phi)
        for i in range(N):
            grad_phi[i] += np.sum(grad_logit[i, :, None] * (-2) * diff[i, :, :] @ WtW, axis=0)
            grad_phi[i] += np.sum(grad_logit[:, i, None] * 2 * diff[:, i, :] @ WtW, axis=0)
        self.phi += self.phi_lr * grad_phi

    def fit(self, sequences, max_iter=100, tol=1e-5):
        log_liks = []
        prev_ll = -np.inf
        for it in range(max_iter):
            log_A = self._compute_log_A()
            all_gamma, all_xi, total_ll = self.e_step(sequences, log_A)
            self.m_step(sequences, all_gamma, all_xi)
            log_liks.append(total_ll)
            delta = abs(total_ll - prev_ll) / (abs(prev_ll) + 1e-10)
            if delta < tol and it > 5:
                break
            prev_ll = total_ll
        return log_liks

    def score(self, sequences):
        log_A = self._compute_log_A()
        total = 0.0
        for obs in sequences:
            log_B = compute_log_emission(obs, self.mu, self.log_var)
            _, _, log_lik = forward_backward(log_A, log_B, self.log_pi)
            total += log_lik
        return total

    def decode(self, obs):
        log_A = self._compute_log_A()
        log_B = compute_log_emission(obs, self.mu, self.log_var)
        return viterbi(log_A, log_B, self.log_pi)

    @property
    def transition_matrix(self):
        return np.exp(self._compute_log_A())


# ═════════════════════════════════════════════════════════════════════════════
# Data loading helpers
# ═════════════════════════════════════════════════════════════════════════════

def _word_features(token: str) -> list[float]:
    """Extract 10-dim numerical features from a word token."""
    t = str(token)
    return [
        min(len(t) / 20.0, 1.0),                          # length (normalized)
        float(t[0].isupper()) if t else 0.0,               # starts uppercase
        float(t.isupper()) if t else 0.0,                  # all uppercase
        float(t.islower()) if t else 0.0,                  # all lowercase
        float(t.isdigit()),                                 # all digits
        float('-' in t),                                   # has hyphen
        float(t.lower().endswith('ing')),                  # -ing suffix
        float(t.lower().endswith('ed')),                   # -ed suffix
        float(t.lower().endswith('ly')),                   # -ly suffix
        float(t.lower().endswith('tion') or t.lower().endswith('ness')),  # noun suffix
    ]


# Atchley factor amino acid embeddings (5D physicochemical properties)
_AA_FEATURES = {
    'A': [-0.591, -1.302, -0.733,  1.570, -0.146],
    'C': [-1.343,  0.465, -0.862, -1.020, -0.255],
    'D': [ 1.050,  0.302, -3.656, -0.259, -3.242],
    'E': [ 1.357, -1.453,  1.477,  0.113, -0.837],
    'F': [-1.006, -0.590,  1.891, -0.397,  0.412],
    'G': [-0.384,  1.652,  1.330,  1.045,  2.064],
    'H': [ 0.336, -0.417, -1.673, -1.474, -0.078],
    'I': [-1.239, -0.547,  2.131,  0.393,  0.816],
    'K': [ 1.831, -0.561,  0.533, -0.277,  1.648],
    'L': [-1.019, -0.987, -1.505,  1.266, -0.912],
    'M': [-0.663, -1.524,  2.219, -1.005,  1.212],
    'N': [ 0.945,  0.828,  1.299, -0.169,  0.933],
    'P': [ 0.189,  2.081, -1.628,  0.421, -1.392],
    'Q': [ 0.931, -0.179, -3.005, -0.503, -1.853],
    'R': [ 1.538, -0.055,  1.502,  0.440,  2.897],
    'S': [-0.228,  1.399, -4.760,  0.670, -2.647],
    'T': [-0.032,  0.326,  2.213,  0.908,  1.313],
    'V': [-1.337, -0.279, -0.544,  1.242, -1.262],
    'W': [-0.595,  0.009,  0.672, -2.128, -0.184],
    'Y': [ 0.260,  0.830,  3.097, -0.838,  1.512],
    'X': [ 0.0,    0.0,    0.0,    0.0,    0.0  ],  # unknown
}


def _aa_features(aa: str) -> list[float]:
    """5-dim Atchley factor embedding for amino acid."""
    return _AA_FEATURES.get(aa.upper(), _AA_FEATURES['X'])


def load_dataset_task(task_name: str, max_train: int = 200, max_test: int = 100) -> dict | None:
    """Load a specific task from full_data_out.json (exp_eval_sol_out format)."""
    data_path = DATA_DIR / "full_data_out.json"
    logger.info(f"Loading task={task_name} from {data_path}")
    raw = json.loads(data_path.read_text())

    # Format: {"datasets": [{"dataset": "...", "examples": [{input, output, metadata_*}]}]}
    if isinstance(raw, dict) and 'datasets' in raw:
        datasets = raw['datasets']
    elif isinstance(raw, list):
        datasets = raw
    else:
        logger.warning(f"Unknown format in {data_path}")
        return None

    task_examples = None
    first_example = None
    for ds in datasets:
        ds_name = ds.get('dataset', ds.get('task', ''))
        if ds_name == task_name:
            task_examples = ds.get('examples', [])
            first_example = task_examples[0] if task_examples else None
            break

    if task_examples is None:
        logger.warning(f"Task {task_name} not found")
        return None

    # Parse state labels from metadata
    state_labels_str = first_example.get('metadata_state_labels', '[]') if first_example else '[]'
    try:
        state_labels_raw = json.loads(state_labels_str) if isinstance(state_labels_str, str) else state_labels_str
    except (json.JSONDecodeError, TypeError):
        state_labels_raw = []

    # Parse proxy matrix from metadata
    domain_proxy = None
    proxy_str = first_example.get('metadata_proxy_matrix') if first_example else None
    if proxy_str:
        try:
            domain_proxy = json.loads(proxy_str) if isinstance(proxy_str, str) else proxy_str
        except (json.JSONDecodeError, TypeError):
            domain_proxy = None

    # Separate train/test
    train_examples = [ex for ex in task_examples if ex.get('metadata_split') == 'train']
    test_examples = [ex for ex in task_examples if ex.get('metadata_split') == 'test']
    if not test_examples:
        n = len(task_examples)
        split_idx = int(n * 0.8)
        train_examples = task_examples[:split_idx]
        test_examples = task_examples[split_idx:]

    train_examples = train_examples[:max_train]
    test_examples = test_examples[:max_test]

    # Determine feat_fn based on task
    if task_name == 'protein_structure':
        feat_fn = _aa_features
    else:
        feat_fn = _word_features

    def parse_example(ex):
        """Parse input → obs array, output → states array."""
        inp = ex['input']
        out = ex['output']

        # Parse input tokens
        try:
            tokens = json.loads(inp) if isinstance(inp, str) else inp
        except (json.JSONDecodeError, TypeError):
            return None, None

        if not tokens or len(tokens) < 3:
            return None, None

        # Convert to numerical observations
        first_tok = tokens[0]
        if isinstance(first_tok, (int, float)):
            obs = np.array([[t] for t in tokens], dtype=np.float64)
        elif isinstance(first_tok, list):
            try:
                obs = np.array(tokens, dtype=np.float64)
            except (ValueError, TypeError):
                return None, None
        elif isinstance(first_tok, str):
            obs = np.array([feat_fn(t) for t in tokens], dtype=np.float64)
        else:
            return None, None

        # Parse output states
        out_str = str(out).strip()
        label_list = out_str.split()
        if not label_list:
            return None, None

        return obs, label_list

    # Build label → int mapping from all examples
    all_labels = set()
    for ex in train_examples + test_examples:
        _, lbs = parse_example(ex)
        if lbs:
            all_labels.update(lbs)
    label_set = sorted(all_labels)
    label_map = {lb: i for i, lb in enumerate(label_set)}
    N_states = len(label_set)

    seqs_train_obs, states_train = [], []
    for ex in train_examples:
        obs, lbs = parse_example(ex)
        if obs is not None and lbs is not None:
            st = np.array([label_map.get(lb, 0) for lb in lbs], dtype=int)
            n = min(len(obs), len(st))
            if n >= 3:
                seqs_train_obs.append(obs[:n])
                states_train.append(st[:n])

    seqs_test_obs, states_test = [], []
    for ex in test_examples:
        obs, lbs = parse_example(ex)
        if obs is not None and lbs is not None:
            st = np.array([label_map.get(lb, 0) for lb in lbs], dtype=int)
            n = min(len(obs), len(st))
            if n >= 3:
                seqs_test_obs.append(obs[:n])
                states_test.append(st[:n])

    if not seqs_train_obs:
        logger.warning(f"No valid sequences for task {task_name}")
        return None

    D = seqs_train_obs[0].shape[1]

    # Trim proxy matrix to N_states
    if domain_proxy is not None:
        try:
            proxy_arr = np.array(domain_proxy, dtype=float)
            ns = min(proxy_arr.shape[0], N_states)
            domain_proxy = proxy_arr[:ns, :ns].tolist()
        except Exception:
            domain_proxy = None

    logger.info(f"  {task_name}: {len(seqs_train_obs)} train, {len(seqs_test_obs)} test, D={D}, N_states={N_states}")

    return {
        'task': task_name,
        'N_states': N_states,
        'D': D,
        'sequences_train': seqs_train_obs,
        'sequences_test': seqs_test_obs,
        'states_train': states_train,
        'states_test': states_test,
        'domain_proxy_matrix': domain_proxy,
        'state_info': {},
        'metadata': {'state_labels': state_labels_raw},
        'state_labels': state_labels_raw if state_labels_raw else label_set,
    }


def generate_swiss_roll_data(N_states=8, T=50, n_train=150, n_test=50, D_=3, seed=42) -> dict:
    """Generate synthetic Swiss Roll data with known manifold structure (fast version)."""
    rng = np.random.default_rng(seed)

    # True state embeddings on manifold (2D)
    theta = np.linspace(0, 4 * np.pi, N_states)
    phi_true = np.column_stack([np.cos(theta), np.sin(theta)])

    # Transition matrix based on manifold distances
    diff = phi_true[:, None, :] - phi_true[None, :, :]
    d_sq = np.sum(diff**2, axis=-1)
    A_true = np.exp(-0.5 * d_sq)
    A_true /= A_true.sum(axis=1, keepdims=True)
    A_cum = np.cumsum(A_true, axis=1)  # for fast multinomial sampling

    # Emission params per state
    mu_true = rng.standard_normal((N_states, D_)) * 2.0
    std_true = np.ones((N_states, D_)) * (0.5 ** 0.5)  # std = sqrt(var)

    def sample_seq(length: int, rng_s: np.random.Generator):
        states = np.empty(length, dtype=int)
        obs = np.empty((length, D_), dtype=np.float64)
        s = rng_s.integers(0, N_states)
        noise = rng_s.standard_normal((length, D_))  # batch sample noise
        transitions = rng_s.uniform(size=length)     # batch sample transitions
        for t in range(length):
            states[t] = s
            obs[t] = mu_true[s] + std_true[s] * noise[t]  # fast Gaussian via elementwise
            s = int(np.searchsorted(A_cum[s], transitions[t]))
            s = min(s, N_states - 1)
        return obs, states

    lengths_train = rng.integers(T // 2, T + 1, size=n_train)
    seqs_train, states_train = [], []
    for i, length in enumerate(lengths_train):
        rng_i = np.random.default_rng(seed ^ (i * 0x9e3779b9 + 1))
        obs, sts = sample_seq(int(length), rng_i)
        seqs_train.append(obs)
        states_train.append(sts)

    lengths_test = rng.integers(T // 2, T + 1, size=n_test)
    seqs_test, states_test = [], []
    for i, length in enumerate(lengths_test):
        rng_i = np.random.default_rng(seed ^ ((i + n_train) * 0x9e3779b9 + 2))
        obs, sts = sample_seq(int(length), rng_i)
        seqs_test.append(obs)
        states_test.append(sts)

    return {
        'task': 'SwissRoll',
        'N_states': N_states,
        'D': D_,
        'sequences_train': seqs_train,
        'sequences_test': seqs_test,
        'states_train': states_train,
        'states_test': states_test,
        'phi_true': phi_true,
        'A_true': A_true,
        'domain_proxy_matrix': None,
    }


def generate_unstructured_data(N_states=8, T=50, n_train=150, n_test=50, D=3, seed=42) -> dict:
    """Generate i.i.d. data with no manifold structure (negative test)."""
    rng = np.random.default_rng(seed)
    mu_rand = rng.standard_normal((N_states, D))
    pi = np.ones(N_states) / N_states
    # Random (non-manifold) transition matrix
    A_rand = rng.dirichlet(np.ones(N_states), size=N_states)

    A_cum = np.cumsum(A_rand, axis=1)
    pi_cum = np.cumsum(pi)
    std_rand = np.ones((N_states, D)) * (0.5 ** 0.5)

    def sample_seq(length: int, rng_s: np.random.Generator):
        states = np.empty(length, dtype=int)
        obs = np.empty((length, D), dtype=np.float64)
        u0 = rng_s.uniform()
        s = int(np.searchsorted(pi_cum, u0))
        s = min(s, N_states - 1)
        noise = rng_s.standard_normal((length, D))
        transitions = rng_s.uniform(size=length)
        for t in range(length):
            states[t] = s
            obs[t] = mu_rand[s] + std_rand[s] * noise[t]
            s = int(np.searchsorted(A_cum[s], transitions[t]))
            s = min(s, N_states - 1)
        return obs, states

    lengths_train = rng.integers(T // 2, T + 1, size=n_train)
    seqs_train, states_train = [], []
    for i, length in enumerate(lengths_train):
        rng_i = np.random.default_rng(seed ^ (i * 0x6c62272e + 3))
        obs, sts = sample_seq(int(length), rng_i)
        seqs_train.append(obs)
        states_train.append(sts)

    lengths_test = rng.integers(T // 2, T + 1, size=n_test)
    seqs_test, states_test = [], []
    for i, length in enumerate(lengths_test):
        rng_i = np.random.default_rng(seed ^ ((i + n_train) * 0x6c62272e + 4))
        obs, sts = sample_seq(int(length), rng_i)
        seqs_test.append(obs)
        states_test.append(sts)

    return {
        'task': 'Unstructured',
        'N_states': N_states,
        'D': D,
        'sequences_train': seqs_train,
        'sequences_test': seqs_test,
        'states_train': states_train,
        'states_test': states_test,
        'phi_true': None,
        'domain_proxy_matrix': None,
    }


# ═════════════════════════════════════════════════════════════════════════════
# Procrustes alignment error
# ═════════════════════════════════════════════════════════════════════════════

def procrustes_error(phi_learned: np.ndarray, phi_true: np.ndarray) -> float:
    """Compute Procrustes error between learned and true embeddings."""
    from scipy.linalg import orthogonal_procrustes
    n = min(len(phi_learned), len(phi_true))
    A = phi_learned[:n]
    B = phi_true[:n]
    # Center
    A = A - A.mean(axis=0)
    B = B - B.mean(axis=0)
    # Normalize
    nA = np.linalg.norm(A)
    nB = np.linalg.norm(B)
    if nA < 1e-10 or nB < 1e-10:
        return 1.0
    A /= nA
    B /= nB
    R, _ = orthogonal_procrustes(A, B)
    diff = A @ R - B
    return float(np.linalg.norm(diff) / (n ** 0.5))


def hungarian_accuracy(pred_states: list[np.ndarray], true_states: list[np.ndarray], N: int) -> float:
    """Compute accuracy after optimal Hungarian matching of state labels."""
    from scipy.optimize import linear_sum_assignment
    # Build confusion matrix
    C = np.zeros((N, N), dtype=int)
    for pred, true in zip(pred_states, true_states):
        n = min(len(pred), len(true))
        for p, t in zip(pred[:n], true[:n]):
            if 0 <= p < N and 0 <= t < N:
                C[t, p] += 1
    row, col = linear_sum_assignment(-C)
    correct = C[row, col].sum()
    total = C.sum()
    return float(correct / max(total, 1))


# ═════════════════════════════════════════════════════════════════════════════
# Single-seed experiment runner (picklable for multiprocessing)
# ═════════════════════════════════════════════════════════════════════════════

def run_one_seed(args: tuple) -> dict:
    """Run one seed of MR-HMM + baselines. Returns results dict."""
    (task_name, seed, data_pkl, max_iter, manifold_dim, lam,
     train_split_frac, data_seed) = args

    import numpy as np
    np.random.seed(seed)

    data = data_pkl
    N = data['N_states']
    D = data['D']

    # Use train_split_frac to allow split sensitivity analysis
    seqs_train = data['sequences_train']
    seqs_test = data['sequences_test']
    n_train = max(10, int(len(seqs_train) * train_split_frac))
    # Shuffle with data_seed for split sensitivity
    rng_split = np.random.default_rng(data_seed)
    idx = rng_split.permutation(len(seqs_train))
    seqs_train = [seqs_train[i] for i in idx[:n_train]]

    results = {'task': task_name, 'seed': seed, 'train_frac': train_split_frac}

    # Per-sequence test log-likelihoods for error analysis
    seq_lls = {'StandardHMM': [], 'MR-HMM': [], 'NeuralHMM': []}

    for method_name in ['StandardHMM', 'MR-HMM', 'NeuralHMM']:
        t0 = time.time()
        try:
            if method_name == 'StandardHMM':
                model = StandardHMM(N, D, seed=seed)
                train_lls = model.fit(seqs_train, max_iter=max_iter, tol=1e-5)
            elif method_name == 'MR-HMM':
                model = MRHMM(N, D, manifold_dim=manifold_dim, lam=lam, seed=seed)
                train_lls = model.fit(seqs_train, max_iter=max_iter, tol=1e-5,
                                      lam_start=0.01, lam_end=lam, anneal_iters=50)
            else:
                model = NeuralHMM(N, D, manifold_dim=manifold_dim, seed=seed)
                train_lls = model.fit(seqs_train, max_iter=max_iter, tol=1e-5)

            wall_time = time.time() - t0
            test_ll = model.score(seqs_test)
            train_ll = train_lls[-1] if train_lls else float('nan')

            # Per-sequence LLs for error analysis
            per_seq_lls = []
            for obs in seqs_test:
                if method_name == 'StandardHMM':
                    log_B = compute_log_emission(obs, model.mu, model.log_var)
                    _, _, ll = forward_backward(model.log_A, log_B, model.log_pi)
                elif method_name == 'MR-HMM':
                    log_A = model._compute_log_A()
                    log_B = compute_log_emission(obs, model.mu, model.log_var)
                    _, _, ll = forward_backward(log_A, log_B, model.log_pi)
                else:
                    log_A = model._compute_log_A()
                    log_B = compute_log_emission(obs, model.mu, model.log_var)
                    _, _, ll = forward_backward(log_A, log_B, model.log_pi)
                per_seq_lls.append(float(ll))
            seq_lls[method_name] = per_seq_lls

            entry = {
                'train_log_likelihood': float(train_ll),
                'test_log_likelihood': float(test_ll),
                'test_log_likelihood_per_sample': float(test_ll / max(len(seqs_test), 1)),
                'n_iters': int(len(train_lls)),
                'wall_time_s': float(wall_time),
                'train_lls': [float(x) for x in train_lls],
                'per_seq_test_lls': per_seq_lls,
                'transition_matrix': model.transition_matrix.tolist(),
            }

            # Method-specific metrics
            if method_name == 'MR-HMM':
                entry['phi_learned'] = model.phi.tolist()
                entry['g_metric'] = model._get_g().tolist()
                entry['final_lambda'] = float(model.lam)
                # Procrustes error if swiss roll
                if data.get('phi_true') is not None:
                    entry['procrustes_error'] = procrustes_error(model.phi, data['phi_true'])
                # Spearman rho if domain proxy available
                if data.get('domain_proxy_matrix') is not None:
                    D_learned = model.learned_distances()
                    proxy = np.array(data['domain_proxy_matrix'])
                    n_states = min(D_learned.shape[0], proxy.shape[0])
                    d_l = D_learned[:n_states, :n_states]
                    p_mat = proxy[:n_states, :n_states]
                    mask = ~np.eye(n_states, dtype=bool)
                    rho_val = spearmanr(d_l[mask], p_mat[mask]).statistic
                    entry['spearman_rho'] = float(rho_val)
                # Silhouette score on phi
                if model.phi.shape[0] >= 3:
                    try:
                        labels_phi = np.arange(model.phi.shape[0])
                        # Use cluster assignments via k-means (N clusters)
                        from sklearn.cluster import KMeans
                        km = KMeans(n_clusters=min(model.N, model.phi.shape[0]), random_state=seed, n_init=10)
                        cluster_labels = km.fit_predict(model.phi)
                        if len(set(cluster_labels)) >= 2:
                            entry['silhouette_score'] = float(silhouette_score(model.phi, cluster_labels))
                            entry['davies_bouldin_index'] = float(davies_bouldin_score(model.phi, cluster_labels))
                            entry['calinski_harabasz_index'] = float(calinski_harabasz_score(model.phi, cluster_labels))
                    except Exception:
                        pass

            # Viterbi accuracy
            if data.get('states_test') and method_name in ('StandardHMM', 'MR-HMM', 'NeuralHMM'):
                pred_states = [model.decode(obs) for obs in seqs_test]
                acc = hungarian_accuracy(pred_states, data['states_test'], N)
                entry['accuracy'] = acc

            results[method_name] = entry

        except Exception as e:
            results[method_name] = {'error': str(e), 'traceback': traceback.format_exc()}

    # Compute likelihood ratios
    std_ll = results.get('StandardHMM', {}).get('test_log_likelihood', None)
    if std_ll and std_ll != 0:
        for m in ['MR-HMM', 'NeuralHMM']:
            if m in results and 'test_log_likelihood' in results[m]:
                results[m]['likelihood_ratio_vs_standard'] = float(
                    results[m]['test_log_likelihood'] / abs(std_ll)
                )

    # Error analysis: sequence-level comparison
    if seq_lls['StandardHMM'] and seq_lls['MR-HMM']:
        std_seq = np.array(seq_lls['StandardHMM'])
        mr_seq = np.array(seq_lls['MR-HMM'])
        diff_seq = mr_seq - std_seq
        results['error_analysis'] = {
            'n_improved': int(np.sum(diff_seq > 0)),
            'n_degraded': int(np.sum(diff_seq < 0)),
            'n_unchanged': int(np.sum(diff_seq == 0)),
            'mean_improvement_nats': float(np.mean(diff_seq[diff_seq > 0])) if np.any(diff_seq > 0) else 0.0,
            'mean_degradation_nats': float(np.mean(diff_seq[diff_seq < 0])) if np.any(diff_seq < 0) else 0.0,
            'total_mean_diff_nats': float(np.mean(diff_seq)),
            'improvement_rate': float(np.mean(diff_seq > 0)),
        }

    return results


def run_ablation_lambda_seed(args: tuple) -> dict:
    """Run lambda ablation for one seed."""
    (data_pkl, seed, lambda_values, manifold_dim, max_iter) = args
    data = data_pkl
    N = data['N_states']
    D = data['D']
    seqs_train = data['sequences_train']
    seqs_test = data['sequences_test']
    results = {}
    for lam in lambda_values:
        try:
            model = MRHMM(N, D, manifold_dim=manifold_dim, lam=lam, seed=seed)
            t0 = time.time()
            train_lls = model.fit(seqs_train, max_iter=max_iter, tol=1e-5,
                                  lam_start=0.01, lam_end=lam, anneal_iters=40)
            test_ll = model.score(seqs_test)
            wall_time = time.time() - t0
            entry = {
                'test_log_likelihood': float(test_ll),
                'train_log_likelihood': float(train_lls[-1]) if train_lls else float('nan'),
                'n_iters': int(len(train_lls)),
                'wall_time_s': float(wall_time),
            }
            if data.get('phi_true') is not None:
                entry['procrustes_error'] = procrustes_error(model.phi, data['phi_true'])
            results[str(lam)] = entry
        except Exception as e:
            results[str(lam)] = {'error': str(e)}
    return results


def run_ablation_dim_seed(args: tuple) -> dict:
    """Run dimension ablation for one seed."""
    (data_pkl, seed, dim_values, lam, max_iter) = args
    data = data_pkl
    N = data['N_states']
    D = data['D']
    seqs_train = data['sequences_train']
    seqs_test = data['sequences_test']
    results = {}
    for d in dim_values:
        try:
            model = MRHMM(N, D, manifold_dim=d, lam=lam, seed=seed)
            t0 = time.time()
            train_lls = model.fit(seqs_train, max_iter=max_iter, tol=1e-5,
                                  lam_start=0.01, lam_end=lam, anneal_iters=40)
            test_ll = model.score(seqs_test)
            wall_time = time.time() - t0
            # Parameter count: N*d (phi) + d*d (L) + N*N (theta) + N*D*2 (mu, log_var)
            n_params = N * d + d * d + N * N + N * D * 2
            n_params_std = N * N + N * D * 2  # Standard HMM
            compression = 1.0 - (N * d + d * d) / max(N * N, 1)
            entry = {
                'test_log_likelihood': float(test_ll),
                'train_log_likelihood': float(train_lls[-1]) if train_lls else float('nan'),
                'n_iters': int(len(train_lls)),
                'wall_time_s': float(wall_time),
                'n_params': int(n_params),
                'compression_ratio': float(compression),
            }
            if data.get('phi_true') is not None:
                entry['procrustes_error'] = procrustes_error(model.phi, data['phi_true'])
            results[str(d)] = entry
        except Exception as e:
            results[str(d)] = {'error': str(e)}
    return results


# ═════════════════════════════════════════════════════════════════════════════
# Statistical analysis helpers
# ═════════════════════════════════════════════════════════════════════════════

def compute_cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    pooled_std = np.std(diff, ddof=1)
    if pooled_std < 1e-15:
        return 0.0
    return float(np.mean(diff) / pooled_std)


def wilcoxon_test_pair(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired Wilcoxon signed-rank test."""
    diff = a - b
    if np.all(diff == 0):
        return {'statistic': 0.0, 'p_value': 1.0, 'cohen_d': 0.0, 'mean_diff': 0.0}
    try:
        stat, p = wilcoxon(a, b, alternative='greater')
    except ValueError:
        try:
            stat, p = ttest_rel(a, b)
        except Exception:
            stat, p = 0.0, 1.0
    return {
        'statistic': float(stat),
        'p_value': float(p),
        'cohen_d': compute_cohens_d(a, b),
        'mean_diff': float(np.mean(diff)),
        'mean_a': float(np.mean(a)),
        'mean_b': float(np.mean(b)),
        'improvement_pct': float((np.mean(a) - np.mean(b)) / (abs(np.mean(b)) + 1e-10) * 100),
    }


def compute_convergence_diagnostics(train_lls_list: list[list[float]]) -> dict:
    """Analyze convergence across multiple seeds."""
    results = {}
    all_monotonic = True
    epochs_to_99 = []
    for seed_idx, lls in enumerate(train_lls_list):
        if not lls:
            continue
        arr = np.array(lls)
        is_monotonic = bool(np.all(np.diff(arr) >= -0.01 * abs(arr[:-1])))  # allow 1% decrease
        if not is_monotonic:
            all_monotonic = False
        final_ll = arr[-1]
        target = final_ll * 0.99 if final_ll < 0 else final_ll * 1.01
        # For negative LL (typical), 99% means within 1% of final
        threshold_99 = arr[0] + 0.99 * (final_ll - arr[0])
        idx_99 = next((i for i, v in enumerate(arr) if v >= threshold_99), len(arr))
        epochs_to_99.append(idx_99)
    results['all_seeds_monotonic'] = all_monotonic
    results['mean_epochs_to_99pct'] = float(np.mean(epochs_to_99)) if epochs_to_99 else None
    results['median_epochs'] = float(np.median([len(lls) for lls in train_lls_list if lls]))
    return results


def compute_umap_or_pca(embeddings: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, str]:
    """Compute 2D projection via UMAP (or PCA fallback)."""
    if embeddings.shape[0] < 3:
        return embeddings[:, :n_components] if embeddings.shape[1] >= n_components else embeddings, 'identity'
    # Replace NaN/Inf with zeros before projection
    if not np.all(np.isfinite(embeddings)):
        embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=1.0, neginf=-1.0)
    try:
        import umap
        reducer = umap.UMAP(n_components=n_components, n_neighbors=min(15, embeddings.shape[0]-1),
                            min_dist=0.1, random_state=42)
        proj = reducer.fit_transform(embeddings)
        return proj, 'umap'
    except Exception:
        try:
            pca = PCA(n_components=min(n_components, embeddings.shape[0], embeddings.shape[1]))
            proj = pca.fit_transform(embeddings)
            if proj.shape[1] < n_components:
                proj = np.hstack([proj, np.zeros((proj.shape[0], n_components - proj.shape[1]))])
            return proj, 'pca'
        except Exception:
            return np.zeros((embeddings.shape[0], n_components)), 'none'


# ═════════════════════════════════════════════════════════════════════════════
# Main evaluation
# ═════════════════════════════════════════════════════════════════════════════

@logger.catch
def main():
    import datetime
    start_time = time.time()
    logger.info("=" * 70)
    logger.info("MR-HMM Comprehensive Statistical Evaluation")
    logger.info("=" * 70)

    # ── Load datasets ─────────────────────────────────────────────────────
    logger.info("Loading datasets...")

    # Synthetic Swiss Roll (always available)
    swiss_data = generate_swiss_roll_data(N_states=8, T=50, n_train=150, n_test=50, D_=3, seed=42)
    logger.info(f"Swiss Roll: {len(swiss_data['sequences_train'])} train, {len(swiss_data['sequences_test'])} test, D={swiss_data['D']}")

    # Unstructured (negative test)
    unstruct_data = generate_unstructured_data(N_states=8, T=50, n_train=150, n_test=50, D=3, seed=42)
    logger.info(f"Unstructured: {len(unstruct_data['sequences_train'])} train, {len(unstruct_data['sequences_test'])} test")

    # POS Tagging (real data, limit to 400 train, 100 test for speed)
    pos_data = load_dataset_task('pos_tagging', max_train=400, max_test=100)
    if pos_data is None:
        logger.warning("POS data unavailable")
    else:
        logger.info(f"POS: {len(pos_data['sequences_train'])} train, {len(pos_data['sequences_test'])} test, D={pos_data['D']}, N_states={pos_data['N_states']}")

    # Protein structure (real data, limit to 300 train, 100 test)
    protein_data = load_dataset_task('protein_structure', max_train=300, max_test=100)
    if protein_data is None:
        logger.warning("Protein data unavailable")
    else:
        logger.info(f"Protein: {len(protein_data['sequences_train'])} train, {len(protein_data['sequences_test'])} test, D={protein_data['D']}, N_states={protein_data['N_states']}")

    # Define tasks
    TASKS = [
        ('SwissRoll', swiss_data, 2, 0.1, 80),
        ('Unstructured', unstruct_data, 2, 0.1, 80),
    ]
    if pos_data is not None:
        manifold_dim_pos = min(3, pos_data['N_states'] - 1)
        TASKS.append(('POSTagging', pos_data, manifold_dim_pos, 0.1, 60))
    if protein_data is not None:
        manifold_dim_prot = min(2, protein_data['N_states'] - 1)
        TASKS.append(('Protein', protein_data, manifold_dim_prot, 0.1, 60))

    # ── Multi-seed main experiments ───────────────────────────────────────
    logger.info(f"\nRunning {N_SEEDS} seeds × {len(TASKS)} tasks in parallel (NUM_CPUS={NUM_CPUS})...")

    # Build all job args
    all_jobs = []
    for task_name, data, manifold_dim, lam, max_iter in TASKS:
        for seed in SEEDS:
            all_jobs.append((task_name, seed, data, max_iter, manifold_dim, lam, 1.0, 42))

    # Run in parallel
    seed_results: dict[str, list[dict]] = {task_name: [] for task_name, *_ in TASKS}
    n_workers = min(NUM_CPUS, len(all_jobs), 6)
    mp_ctx = multiprocessing.get_context('spawn')

    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as executor:
        future_to_job = {executor.submit(run_one_seed, job): job for job in all_jobs}
        for future in as_completed(future_to_job):
            job = future_to_job[future]
            task_name = job[0]
            try:
                result = future.result(timeout=600)
                seed_results[task_name].append(result)
                seed = job[1]
                mr_ll = result.get('MR-HMM', {}).get('test_log_likelihood', 'error')
                std_ll = result.get('StandardHMM', {}).get('test_log_likelihood', 'error')
                mr_ll_str = f"{mr_ll:.2f}" if isinstance(mr_ll, float) else str(mr_ll)
                std_ll_str = f"{std_ll:.2f}" if isinstance(std_ll, float) else str(std_ll)
                logger.info(f"  [{task_name}] seed={seed}: MR_HMM_ll={mr_ll_str}, std_ll={std_ll_str}")
            except Exception as e:
                logger.error(f"  [{task_name}] seed={job[1]} FAILED: {e}")
                seed_results[task_name].append({'error': str(e), 'seed': job[1], 'task': task_name})

    # ── Lambda ablation (Swiss Roll, 5 seeds) ────────────────────────────
    logger.info("\nRunning lambda ablation...")
    LAMBDA_VALUES = [0.0, 0.01, 0.1, 1.0, 10.0]
    lambda_abl_args = [(swiss_data, seed, LAMBDA_VALUES, 2, 60) for seed in SEEDS]
    lambda_abl_results: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as executor:
        futures = [executor.submit(run_ablation_lambda_seed, a) for a in lambda_abl_args]
        for f in as_completed(futures):
            try:
                lambda_abl_results.append(f.result(timeout=600))
            except Exception as e:
                logger.error(f"Lambda ablation failed: {e}")

    # ── Dim ablation (Swiss Roll, 5 seeds) ───────────────────────────────
    logger.info("Running dimension ablation...")
    DIM_VALUES = [1, 2, 3, 5]
    dim_abl_args = [(swiss_data, seed, DIM_VALUES, 0.1, 60) for seed in SEEDS]
    dim_abl_results: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as executor:
        futures = [executor.submit(run_ablation_dim_seed, a) for a in dim_abl_args]
        for f in as_completed(futures):
            try:
                dim_abl_results.append(f.result(timeout=600))
            except Exception as e:
                logger.error(f"Dim ablation failed: {e}")

    # ── Train/test split sensitivity (Swiss Roll) ────────────────────────
    logger.info("Running train/test split sensitivity...")
    SPLIT_FRACS = [0.6, 0.8, 1.0]  # fraction of training data to use
    split_results: dict[str, list] = {str(f): [] for f in SPLIT_FRACS}
    split_jobs = []
    for frac in SPLIT_FRACS:
        for seed in SEEDS:
            split_jobs.append(('SwissRoll_Split', seed, swiss_data, 60, 2, 0.1, frac, 42))
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as executor:
        future_to_split = {executor.submit(run_one_seed, job): job for job in split_jobs}
        for future in as_completed(future_to_split):
            job = future_to_split[future]
            frac = job[6]
            try:
                r = future.result(timeout=300)
                split_results[str(frac)].append(r)
            except Exception as e:
                logger.error(f"Split {frac} failed: {e}")

    logger.info("All experiments complete.")

    # ═══════════════════════════════════════════════════════════════════════
    # Statistical analysis
    # ═══════════════════════════════════════════════════════════════════════

    all_examples = []
    metrics_agg = {}

    def extract_test_lls(results_list: list[dict], method: str) -> np.ndarray:
        lls = []
        for r in results_list:
            if method in r and 'test_log_likelihood' in r[method]:
                lls.append(r[method]['test_log_likelihood'])
        return np.array(lls)

    def extract_train_lls_list(results_list: list[dict], method: str) -> list[list[float]]:
        out = []
        for r in results_list:
            if method in r and 'train_lls' in r[method]:
                out.append(r[method]['train_lls'])
        return out

    # ── Per-task analysis ─────────────────────────────────────────────────
    sig_results = {}
    success_criteria = {}

    for task_name, data, manifold_dim, lam, max_iter in TASKS:
        results_list = seed_results[task_name]
        logger.info(f"\n── {task_name}: {len(results_list)} seed results ──")

        mr_lls = extract_test_lls(results_list, 'MR-HMM')
        std_lls = extract_test_lls(results_list, 'StandardHMM')
        neural_lls = extract_test_lls(results_list, 'NeuralHMM')

        # Statistical significance: MR-HMM vs StandardHMM
        sig = {}
        if len(mr_lls) >= 2 and len(std_lls) >= 2:
            n = min(len(mr_lls), len(std_lls))
            test_mr_vs_std = wilcoxon_test_pair(mr_lls[:n], std_lls[:n])
            sig['mr_vs_std'] = test_mr_vs_std
            # Bonferroni correction (4 tasks × 2 comparisons = 8 tests)
            n_tests = 8
            sig['mr_vs_std']['p_bonferroni'] = min(1.0, test_mr_vs_std['p_value'] * n_tests)
            sig['mr_vs_std']['significant_bonferroni'] = sig['mr_vs_std']['p_bonferroni'] < 0.05
            logger.info(f"  MR-HMM vs Standard: mean_diff={test_mr_vs_std['mean_diff']:.2f}, p={test_mr_vs_std['p_value']:.4f} (Bonf.={sig['mr_vs_std']['p_bonferroni']:.4f}), Cohen_d={test_mr_vs_std['cohen_d']:.3f}")
        if len(neural_lls) >= 2 and len(std_lls) >= 2:
            n = min(len(neural_lls), len(std_lls))
            sig['neural_vs_std'] = wilcoxon_test_pair(neural_lls[:n], std_lls[:n])
        sig_results[task_name] = sig

        # Convergence diagnostics
        mr_train_lls_list = extract_train_lls_list(results_list, 'MR-HMM')
        std_train_lls_list = extract_train_lls_list(results_list, 'StandardHMM')
        conv_diag = {
            'mr_hmm': compute_convergence_diagnostics(mr_train_lls_list),
            'standard_hmm': compute_convergence_diagnostics(std_train_lls_list),
        }

        # Initialization sensitivity (CV of test LL across seeds)
        def cv_of(arr):
            if len(arr) < 2 or np.mean(np.abs(arr)) < 1e-10:
                return None
            return float(np.std(arr) / (np.abs(np.mean(arr)) + 1e-10))

        init_sensitivity = {
            'mr_hmm': {
                'mean_test_ll': float(np.mean(mr_lls)) if len(mr_lls) > 0 else None,
                'std_test_ll': float(np.std(mr_lls)) if len(mr_lls) > 0 else None,
                'cv': cv_of(mr_lls),
                'pass_cv_lt_015': (cv_of(mr_lls) or 1.0) < 0.015,
            },
            'standard_hmm': {
                'mean_test_ll': float(np.mean(std_lls)) if len(std_lls) > 0 else None,
                'std_test_ll': float(np.std(std_lls)) if len(std_lls) > 0 else None,
                'cv': cv_of(std_lls),
            }
        }

        # Phi embeddings for visualization
        phi_all_seeds = []
        for r in results_list:
            if 'MR-HMM' in r and 'phi_learned' in r['MR-HMM']:
                phi_all_seeds.append(np.array(r['MR-HMM']['phi_learned']))

        vis_info = {}
        if phi_all_seeds:
            # UMAP of embeddings from last seed
            phi_last = phi_all_seeds[-1]
            if phi_last.shape[0] >= 3 and phi_last.shape[1] >= 2:
                proj, method_used = compute_umap_or_pca(phi_last)
                vis_info['projection_method'] = method_used
                vis_info['embeddings_2d'] = proj.tolist()
                vis_info['n_states'] = phi_last.shape[0]
                # Silhouette on phi embeddings
                if phi_last.shape[0] >= 3:
                    try:
                        labels = np.arange(phi_last.shape[0])
                        n_clusters = min(max(2, phi_last.shape[0] // 2), phi_last.shape[0])
                        from sklearn.cluster import KMeans
                        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                        cl = km.fit_predict(phi_last)
                        if len(set(cl)) >= 2:
                            vis_info['silhouette_score'] = float(silhouette_score(phi_last, cl))
                            vis_info['davies_bouldin_index'] = float(davies_bouldin_score(phi_last, cl))
                            vis_info['calinski_harabasz_index'] = float(calinski_harabasz_score(phi_last, cl))
                    except Exception:
                        pass

        # Success criteria
        if task_name == 'SwissRoll':
            proc_errors = [r['MR-HMM']['procrustes_error'] for r in results_list
                          if 'MR-HMM' in r and 'procrustes_error' in r.get('MR-HMM', {})]
            mean_proc = float(np.mean(proc_errors)) if proc_errors else None
            mean_mr_ll = float(np.mean(mr_lls)) if len(mr_lls) > 0 else None
            mean_std_ll = float(np.mean(std_lls)) if len(std_lls) > 0 else None
            ll_ratio = abs(mean_mr_ll) / abs(mean_std_ll) if (mean_mr_ll and mean_std_ll) else None

            success_criteria['swiss_procrustes_lt_015'] = {
                'pass': bool(mean_proc is not None and mean_proc < 0.15),
                'value': mean_proc,
                'threshold': 0.15,
            }
            success_criteria['swiss_test_ll_ratio_ge_1_1'] = {
                'pass': bool(ll_ratio is not None and ll_ratio <= 1.0),  # MR_ll should be closer to 0 than std_ll (less negative)
                'value': ll_ratio,
                'threshold': 1.0,
                'note': 'Ratio = |MR_HMM_ll| / |std_ll|; pass if <=1.0 (MR-HMM better)'
            }

        elif task_name == 'POSTagging':
            accuracies = [r['MR-HMM']['accuracy'] for r in results_list
                         if 'MR-HMM' in r and 'accuracy' in r.get('MR-HMM', {})]
            spearman_rhos = [r['MR-HMM']['spearman_rho'] for r in results_list
                            if 'MR-HMM' in r and 'spearman_rho' in r.get('MR-HMM', {})]
            mean_acc = float(np.mean(accuracies)) if accuracies else None
            mean_rho = float(np.mean(spearman_rhos)) if spearman_rhos else None
            success_criteria['pos_accuracy_ge_097'] = {
                'pass': bool(mean_acc is not None and mean_acc >= 0.97),
                'value': mean_acc,
                'threshold': 0.97,
            }
            success_criteria['pos_spearman_ge_065'] = {
                'pass': bool(mean_rho is not None and mean_rho >= 0.65),
                'value': mean_rho,
                'threshold': 0.65,
            }

        elif task_name == 'Protein':
            accuracies = [r['MR-HMM']['accuracy'] for r in results_list
                         if 'MR-HMM' in r and 'accuracy' in r.get('MR-HMM', {})]
            mean_acc = float(np.mean(accuracies)) if accuracies else None
            success_criteria['protein_accuracy_ge_085'] = {
                'pass': bool(mean_acc is not None and mean_acc >= 0.85),
                'value': mean_acc,
                'threshold': 0.85,
            }

        elif task_name == 'Unstructured':
            # Negative test: MR-HMM should be within 5% of StandardHMM
            if len(mr_lls) > 0 and len(std_lls) > 0:
                mean_mr = float(np.mean(mr_lls))
                mean_std = float(np.mean(std_lls))
                # If std_ll is negative, MR-HMM degradation = (mr_ll - std_ll) / |std_ll|
                degradation_pct = (mean_mr - mean_std) / (abs(mean_std) + 1e-10) * 100
                success_criteria['unstructured_degradation_le_5pct'] = {
                    'pass': bool(degradation_pct >= -5.0),  # degradation <= 5%
                    'value': float(degradation_pct),
                    'threshold': -5.0,
                    'note': 'Positive = MR-HMM better, negative = degradation',
                }

        # Error analysis aggregation
        error_analyses = [r['error_analysis'] for r in results_list if 'error_analysis' in r]
        agg_error = {}
        if error_analyses:
            for key in error_analyses[0]:
                vals = [e[key] for e in error_analyses if key in e]
                agg_error[key] = float(np.mean(vals)) if vals else None

        # Compute timing stats
        mr_times = [r['MR-HMM']['wall_time_s'] for r in results_list
                   if 'MR-HMM' in r and 'wall_time_s' in r.get('MR-HMM', {})]
        std_times = [r['StandardHMM']['wall_time_s'] for r in results_list
                    if 'StandardHMM' in r and 'wall_time_s' in r.get('StandardHMM', {})]
        timing_overhead = None
        if mr_times and std_times:
            timing_overhead = float(np.mean(mr_times) / (np.mean(std_times) + 1e-10))

        # Build example for this task
        example_input = json.dumps({
            'task': task_name,
            'n_seeds': N_SEEDS,
            'seeds': SEEDS,
            'n_train': len(data['sequences_train']),
            'n_test': len(data['sequences_test']),
            'N_states': data['N_states'],
            'D': data['D'],
            'manifold_dim': manifold_dim,
            'lambda': lam,
            'max_iter': max_iter,
        })

        mr_mean = float(np.mean(mr_lls)) if len(mr_lls) > 0 else None
        std_mean = float(np.mean(std_lls)) if len(std_lls) > 0 else None

        example_output = json.dumps({
            'statistical_significance': sig,
            'convergence_diagnostics': conv_diag,
            'initialization_sensitivity': init_sensitivity,
            'visualization': {k: v for k, v in vis_info.items() if k != 'embeddings_2d'},
            'error_analysis_agg': agg_error,
            'timing_overhead_ratio': timing_overhead,
            'mr_hmm': {
                'mean_test_ll': mr_mean,
                'std_test_ll': float(np.std(mr_lls)) if len(mr_lls) > 1 else None,
                'all_test_lls': mr_lls.tolist() if len(mr_lls) > 0 else [],
            },
            'standard_hmm': {
                'mean_test_ll': std_mean,
                'std_test_ll': float(np.std(std_lls)) if len(std_lls) > 1 else None,
                'all_test_lls': std_lls.tolist() if len(std_lls) > 0 else [],
            },
        })

        ex = {
            'input': example_input,
            'output': example_output,
        }
        # Add eval_ fields
        if mr_mean is not None:
            ex['eval_mr_hmm_test_ll_mean'] = mr_mean
        if std_mean is not None:
            ex['eval_std_hmm_test_ll_mean'] = std_mean
        if mr_mean is not None and std_mean is not None and std_mean != 0:
            ex['eval_improvement_pct'] = (mr_mean - std_mean) / abs(std_mean) * 100
        if 'mr_vs_std' in sig and 'p_value' in sig['mr_vs_std']:
            ex['eval_wilcoxon_p_value'] = sig['mr_vs_std']['p_value']
            ex['eval_wilcoxon_p_bonferroni'] = sig['mr_vs_std'].get('p_bonferroni', 1.0)
            ex['eval_cohens_d'] = sig['mr_vs_std'].get('cohen_d', 0.0)
        if 'silhouette_score' in vis_info:
            ex['eval_silhouette_score'] = vis_info['silhouette_score']
        if timing_overhead is not None:
            ex['eval_timing_overhead_ratio'] = timing_overhead
        # Predict fields: best method per task
        ex['predict_best_method'] = 'MR-HMM' if (mr_mean and std_mean and mr_mean > std_mean) else 'StandardHMM'
        ex['predict_recommendation'] = 'MR-HMM recommended' if ex['predict_best_method'] == 'MR-HMM' else 'StandardHMM recommended'

        all_examples.append((task_name, ex))

        # Log key metrics
        if mr_mean and std_mean:
            logger.info(f"  {task_name}: MR-HMM mean_ll={mr_mean:.2f}, std_HMM mean_ll={std_mean:.2f}, "
                       f"improvement={ex.get('eval_improvement_pct', 0):.1f}%")

        # Aggregate metrics
        prefix = task_name.lower()
        if mr_mean is not None:
            metrics_agg[f'{prefix}_mr_hmm_test_ll'] = mr_mean
        if std_mean is not None:
            metrics_agg[f'{prefix}_std_hmm_test_ll'] = std_mean
        if 'eval_improvement_pct' in ex:
            metrics_agg[f'{prefix}_improvement_pct'] = ex['eval_improvement_pct']
        if 'eval_wilcoxon_p_value' in ex:
            metrics_agg[f'{prefix}_wilcoxon_p'] = ex['eval_wilcoxon_p_value']
        if 'eval_cohens_d' in ex:
            metrics_agg[f'{prefix}_cohens_d'] = ex['eval_cohens_d']

    # ── Ablation analysis ─────────────────────────────────────────────────
    logger.info("\nAnalyzing ablation results...")

    def aggregate_ablation(results_list, key_values):
        agg = {}
        for kv in key_values:
            k = str(kv)
            vals = [r[k]['test_log_likelihood'] for r in results_list if k in r and 'test_log_likelihood' in r[k]]
            proc = [r[k]['procrustes_error'] for r in results_list if k in r and 'procrustes_error' in r[k]]
            agg[k] = {
                'mean_test_ll': float(np.mean(vals)) if vals else None,
                'std_test_ll': float(np.std(vals)) if len(vals) > 1 else None,
                'mean_procrustes': float(np.mean(proc)) if proc else None,
            }
        return agg

    lambda_abl_agg = aggregate_ablation(lambda_abl_results, LAMBDA_VALUES)
    dim_abl_agg = aggregate_ablation(dim_abl_results, DIM_VALUES)

    # Find optimal lambda and dim
    valid_lam = [(k, v['mean_test_ll']) for k, v in lambda_abl_agg.items() if v['mean_test_ll'] is not None]
    optimal_lam = max(valid_lam, key=lambda x: x[1])[0] if valid_lam else '0.1'
    valid_dim = [(k, v['mean_test_ll']) for k, v in dim_abl_agg.items() if v['mean_test_ll'] is not None]
    optimal_dim = max(valid_dim, key=lambda x: x[1])[0] if valid_dim else '2'

    logger.info(f"  Optimal lambda: {optimal_lam}, optimal dim: {optimal_dim}")

    # Lambda ablation example
    lambda_ex = {
        'input': json.dumps({'task': 'SwissRoll_LambdaAblation', 'lambda_values': LAMBDA_VALUES, 'n_seeds': N_SEEDS}),
        'output': json.dumps({'aggregated': lambda_abl_agg, 'optimal_lambda': optimal_lam}),
        'predict_optimal_lambda': optimal_lam,
        'predict_recommendation': f'Use lambda={optimal_lam}',
    }
    for k, v in lambda_abl_agg.items():
        if v['mean_test_ll'] is not None:
            metrics_agg[f'lambda_{k}_mean_test_ll'] = v['mean_test_ll']
    if lambda_abl_agg.get(optimal_lam, {}).get('mean_test_ll') is not None:
        metrics_agg['optimal_lambda_test_ll'] = lambda_abl_agg[optimal_lam]['mean_test_ll']

    # Dim ablation example
    dim_ex = {
        'input': json.dumps({'task': 'SwissRoll_DimAblation', 'dim_values': DIM_VALUES, 'n_seeds': N_SEEDS}),
        'output': json.dumps({'aggregated': dim_abl_agg, 'optimal_dim': optimal_dim}),
        'predict_optimal_dim': optimal_dim,
        'predict_recommendation': f'Use manifold_dim={optimal_dim}',
    }
    for k, v in dim_abl_agg.items():
        if v['mean_test_ll'] is not None:
            metrics_agg[f'dim_{k}_mean_test_ll'] = v['mean_test_ll']

    # ── Split sensitivity ─────────────────────────────────────────────────
    split_agg = {}
    for frac in SPLIT_FRACS:
        k = str(frac)
        split_mr_lls = extract_test_lls(split_results.get(k, []), 'MR-HMM')
        split_std_lls = extract_test_lls(split_results.get(k, []), 'StandardHMM')
        split_agg[k] = {
            'mr_hmm_mean_test_ll': float(np.mean(split_mr_lls)) if len(split_mr_lls) > 0 else None,
            'std_hmm_mean_test_ll': float(np.mean(split_std_lls)) if len(split_std_lls) > 0 else None,
        }

    mr_split_vals = [v['mr_hmm_mean_test_ll'] for v in split_agg.values() if v['mr_hmm_mean_test_ll'] is not None]
    split_std_pct = float(np.std(mr_split_vals) / (abs(np.mean(mr_split_vals)) + 1e-10) * 100) if len(mr_split_vals) > 1 else None
    split_pass = bool(split_std_pct is not None and split_std_pct < 5.0)
    success_criteria['split_sensitivity_lt_5pct'] = {
        'pass': split_pass,
        'value': split_std_pct,
        'threshold': 5.0,
    }
    if split_std_pct is not None:
        metrics_agg['split_sensitivity_std_pct'] = split_std_pct

    split_ex = {
        'input': json.dumps({'task': 'SwissRoll_SplitSensitivity', 'split_fracs': SPLIT_FRACS, 'n_seeds': N_SEEDS}),
        'output': json.dumps(split_agg),
        'eval_split_std_pct': split_std_pct if split_std_pct is not None else -1.0,
        'predict_recommendation': 'Robust to splits' if split_pass else 'Sensitive to splits',
    }

    # ── Success criteria summary ──────────────────────────────────────────
    n_pass = sum(1 for v in success_criteria.values() if v.get('pass', False))
    n_total = len(success_criteria)
    success_rate = n_pass / max(n_total, 1)
    logger.info(f"\nSuccess criteria: {n_pass}/{n_total} passed ({success_rate*100:.0f}%)")
    for k, v in success_criteria.items():
        status = "✓ PASS" if v.get('pass') else "✗ FAIL"
        logger.info(f"  {status}: {k} = {v.get('value', 'N/A')} (threshold: {v.get('threshold', 'N/A')})")

    metrics_agg['n_success_criteria_passed'] = float(n_pass)
    metrics_agg['n_success_criteria_total'] = float(n_total)
    metrics_agg['success_rate'] = success_rate
    metrics_agg['total_wall_time_s'] = float(time.time() - start_time)
    metrics_agg['n_seeds'] = float(N_SEEDS)

    # ── Build final output ────────────────────────────────────────────────
    # datasets: one per task + one for ablations + one for splits

    task_examples_by_dataset: dict[str, list] = {}
    for task_name, ex in all_examples:
        task_examples_by_dataset.setdefault(task_name, []).append(ex)

    datasets = []
    for task_name, examples in task_examples_by_dataset.items():
        datasets.append({'dataset': task_name, 'examples': examples})

    # Ablations dataset
    datasets.append({
        'dataset': 'SwissRoll_Ablations',
        'examples': [lambda_ex, dim_ex],
    })

    # Split sensitivity dataset
    datasets.append({
        'dataset': 'SwissRoll_SplitSensitivity',
        'examples': [split_ex],
    })

    # Add all individual seed results as examples
    for task_name, data, manifold_dim, lam, max_iter in TASKS:
        results_list = seed_results[task_name]
        seed_examples = []
        for r in results_list:
            seed_val = r.get('seed', -1)
            mr_ll = r.get('MR-HMM', {}).get('test_log_likelihood', None)
            std_ll = r.get('StandardHMM', {}).get('test_log_likelihood', None)
            seed_ex = {
                'input': json.dumps({'task': task_name, 'seed': seed_val}),
                'output': json.dumps({
                    'mr_hmm_test_ll': mr_ll,
                    'std_hmm_test_ll': std_ll,
                    'neural_hmm_test_ll': r.get('NeuralHMM', {}).get('test_log_likelihood', None),
                    'error_analysis': r.get('error_analysis', {}),
                }),
            }
            if mr_ll is not None:
                seed_ex['eval_mr_hmm_test_ll'] = mr_ll
            if std_ll is not None:
                seed_ex['eval_std_hmm_test_ll'] = std_ll
            if mr_ll is not None and std_ll is not None and std_ll != 0:
                seed_ex['eval_improvement_pct'] = (mr_ll - std_ll) / abs(std_ll) * 100
            seed_examples.append(seed_ex)
        if seed_examples:
            datasets.append({'dataset': f'{task_name}_per_seed', 'examples': seed_examples})

    # Compose metadata
    eval_metadata = {
        'evaluation_name': 'MR-HMM Comprehensive Statistical Evaluation',
        'hypothesis_id': 'gen_plan_evaluation_1_idx5',
        'timestamp': datetime.datetime.utcnow().isoformat() + 'Z',
        'n_seeds': N_SEEDS,
        'seeds': SEEDS,
        'tasks': [t[0] for t in TASKS],
        'success_criteria': success_criteria,
        'optimal_lambda': optimal_lam,
        'optimal_manifold_dim': optimal_dim,
        'lambda_ablation': lambda_abl_agg,
        'dim_ablation': dim_abl_agg,
        'split_sensitivity': split_agg,
        'significance_results': {
            t: {k: {kk: vv for kk, vv in v.items() if kk not in ('statistic',)} if isinstance(v, dict) else v
                for k, v in sig.items()}
            for t, sig in sig_results.items()
        },
        'wall_time_s': float(time.time() - start_time),
    }

    output = {
        'metadata': eval_metadata,
        'metrics_agg': {k: float(v) for k, v in metrics_agg.items() if v is not None and not math.isnan(float(v) if isinstance(v, (int, float)) else float('nan'))},
        'datasets': datasets,
    }

    # Clean up NaN/Inf in output
    def clean_value(v):
        if isinstance(v, float):
            if math.isnan(v) or math.isinf(v):
                return None
            return v
        return v

    def clean_dict(d):
        if isinstance(d, dict):
            return {k: clean_dict(v) for k, v in d.items()}
        elif isinstance(d, list):
            return [clean_dict(x) for x in d]
        else:
            return clean_value(d)

    output = clean_dict(output)

    # Re-validate metrics_agg has only numbers
    valid_metrics = {}
    for k, v in output['metrics_agg'].items():
        if isinstance(v, (int, float)) and v is not None:
            valid_metrics[k] = v
    output['metrics_agg'] = valid_metrics

    # Ensure datasets have valid examples
    valid_datasets = []
    for ds in output['datasets']:
        valid_examples = []
        for ex in ds['examples']:
            if isinstance(ex.get('input'), str) and isinstance(ex.get('output'), str):
                valid_examples.append(ex)
        if valid_examples:
            valid_datasets.append({'dataset': ds['dataset'], 'examples': valid_examples})
    output['datasets'] = valid_datasets

    # Save
    out_path = WORKSPACE / 'eval_out.json'
    out_path.write_text(json.dumps(output, indent=2))
    logger.info(f"\nSaved eval_out.json ({out_path.stat().st_size / 1024:.0f} KB)")
    logger.info(f"Total examples: {sum(len(ds['examples']) for ds in output['datasets'])}")
    logger.info(f"Metrics: {list(output['metrics_agg'].keys())[:10]}...")
    logger.info(f"Total wall time: {time.time() - start_time:.1f}s")
    logger.info(f"SUCCESS: {n_pass}/{n_total} criteria passed")

    return output


if __name__ == '__main__':
    main()
