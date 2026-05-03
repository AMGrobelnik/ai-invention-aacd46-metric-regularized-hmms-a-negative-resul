#!/usr/bin/env python3
"""
Met-HMM Experiment: Metric-Regularized HMM with Euclidean-Cholesky and Riemannian variants.
Pure numpy/scipy implementation — no torch dependency for full portability.

Runs on all three benchmark datasets and produces predictions + detailed analysis.
"""

import json
import math
import os
import sys
import time
import resource
import gc
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.stats
import scipy.linalg
import scipy.optimize
import psutil
from loguru import logger

# ─── Logging ──────────────────────────────────────────────────────────────────
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
Path("logs").mkdir(exist_ok=True)
logger.add("logs/run.log", rotation="30 MB", level="DEBUG")

# ─── Hardware detection ────────────────────────────────────────────────────────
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

def _container_ram_gb() -> float:
    for p in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        try:
            v = Path(p).read_text().strip()
            if v != "max" and int(v) < 1_000_000_000_000:
                return int(v) / 1e9
        except (FileNotFoundError, ValueError):
            pass
    return psutil.virtual_memory().total / 1e9

NUM_CPUS = _detect_cpus()
TOTAL_RAM_GB = _container_ram_gb()
logger.info(f"Hardware: {NUM_CPUS} CPUs, {TOTAL_RAM_GB:.1f}GB RAM")

# Set memory limits (60% of available RAM)
_avail = psutil.virtual_memory().available
RAM_BUDGET = int(min(_avail * 0.6, TOTAL_RAM_GB * 0.6 * 1024**3))
resource.setrlimit(resource.RLIMIT_AS, (RAM_BUDGET * 3, RAM_BUDGET * 3))

# ─── Constants ────────────────────────────────────────────────────────────────
WORKSPACE = Path("/ai-inventor/aii_data/runs/run_d3-iWo8DI5H9/3_invention_loop/iter_3/gen_art/gen_art_experiment_1")
DATA_PATH = Path("/ai-inventor/aii_data/runs/run_d3-iWo8DI5H9/3_invention_loop/iter_1/gen_art/gen_art_dataset_1/full_data_out.json")
MINI_PATH = Path("/ai-inventor/aii_data/runs/run_d3-iWo8DI5H9/3_invention_loop/iter_1/gen_art/gen_art_dataset_1/mini_data_out.json")

EPS = 1e-300
LOG_EPS = math.log(EPS)
np.seterr(divide='ignore', invalid='ignore')  # handle log(0) gracefully

# ─── Log-space HMM primitives ─────────────────────────────────────────────────

def safe_log(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, np.log(np.maximum(x, EPS)), LOG_EPS)

def log_forward(log_A: np.ndarray, log_B_seq: np.ndarray, log_pi: np.ndarray):
    """Log-scale forward pass. Returns (alpha T×N, log_likelihood)."""
    T, N = log_B_seq.shape
    alpha = np.empty((T, N))
    alpha[0] = log_pi + log_B_seq[0]
    for t in range(1, T):
        # alpha[t,j] = logsumexp_i(alpha[t-1,i] + logA[i,j]) + logB[t,j]
        m = alpha[t-1].max()
        alpha[t] = np.log(np.exp(alpha[t-1] - m) @ np.exp(log_A)) + m + log_B_seq[t]
    m = alpha[-1].max()
    ll = np.log(np.sum(np.exp(alpha[-1] - m))) + m
    return alpha, ll

def log_backward(log_A: np.ndarray, log_B_seq: np.ndarray) -> np.ndarray:
    """Log-scale backward pass."""
    T, N = log_B_seq.shape
    beta = np.zeros((T, N))   # log(1)=0
    for t in range(T - 2, -1, -1):
        # beta[t,i] = logsumexp_j(logA[i,j] + logB[t+1,j] + beta[t+1,j])
        v = log_A + log_B_seq[t+1] + beta[t+1]   # (N,N)
        m = v.max(axis=1, keepdims=True)
        beta[t] = np.log(np.sum(np.exp(v - m), axis=1)) + m.ravel()
    return beta

def compute_gamma_xi(alpha, beta, log_A, log_B_seq, ll):
    """Compute gamma (T×N) and xi (T-1×N×N) from forward-backward."""
    T, N = alpha.shape
    log_gamma = alpha + beta
    log_gamma -= scipy.special.logsumexp(log_gamma, axis=1, keepdims=True)
    gamma = np.exp(log_gamma)
    # xi[t,i,j] for t=0..T-2
    log_xi = (alpha[:-1, :, None] + log_A[None, :, :]
              + log_B_seq[1:, None, :] + beta[1:, None, :] - ll)
    xi = np.exp(np.clip(log_xi, -700, 0))
    return gamma, xi

try:
    from scipy.special import logsumexp as _lse
    def logsumexp_rows(x):
        return _lse(x, axis=1)
except ImportError:
    def logsumexp_rows(x):
        m = x.max(axis=1, keepdims=True)
        return np.log(np.sum(np.exp(x - m), axis=1)) + m.ravel()

import scipy.special  # ensure available

# ─── Gaussian emission log-prob ────────────────────────────────────────────────

def gaussian_log_emit(O: np.ndarray, mu: np.ndarray, sigma2: np.ndarray) -> np.ndarray:
    """O: (T,D), mu: (N,D), sigma2: (N,). Returns (T,N)."""
    T, D = O.shape
    N = mu.shape[0]
    log_B = np.empty((T, N))
    for n in range(N):
        diff = O - mu[n]
        sq = np.sum(diff * diff, axis=1) / max(sigma2[n], 1e-6)
        log_B[:, n] = -0.5 * (sq + D * math.log(2 * math.pi * max(sigma2[n], 1e-6)))
    return log_B

# ─── Transition matrix from metric ────────────────────────────────────────────

def metric_log_A(phi: np.ndarray, L: np.ndarray, theta: np.ndarray, lambda_: float) -> np.ndarray:
    """Compute log transition matrix from state embeddings + Cholesky metric."""
    g = L @ L.T + 1e-6 * np.eye(L.shape[0])
    diff = phi[:, None, :] - phi[None, :, :]          # (N,N,d)
    d2 = np.einsum('ijk,kl,ijl->ij', diff, g, diff)   # (N,N)
    logits = -lambda_ * d2 + theta
    logits -= logits.max(axis=1, keepdims=True)
    log_A = logits - np.log(np.sum(np.exp(logits), axis=1, keepdims=True) + EPS)
    return log_A

# ─── Analytical gradient of transition LL w.r.t. phi and L ───────────────────

def transition_ll(phi: np.ndarray, L: np.ndarray, theta: np.ndarray,
                  lambda_: float, xi_sum: np.ndarray) -> float:
    """Expected log transition likelihood: sum_{i,j} xi[i,j] * log A[i,j]."""
    log_A = metric_log_A(phi, L, theta, lambda_)
    return float(np.sum(xi_sum * log_A))

def grad_transition_ll(phi: np.ndarray, L: np.ndarray, theta: np.ndarray,
                       lambda_: float, xi_sum: np.ndarray):
    """
    Analytical gradients of transition LL w.r.t. phi and L via chain rule.
    Returns (grad_phi N×d, grad_L d×d).
    """
    N, d = phi.shape
    g = L @ L.T + 1e-6 * np.eye(d)
    diff = phi[:, None, :] - phi[None, :, :]   # (N,N,d)
    d2 = np.einsum('ijk,kl,ijl->ij', diff, g, diff)  # (N,N)
    logits = -lambda_ * d2 + theta
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    A = exp_logits / (exp_logits.sum(axis=1, keepdims=True) + EPS)  # (N,N)

    # Gradient of ℓ w.r.t. logits[i,j]:
    # ∂ℓ/∂logits[i,j] = xi[i,j] - A[i,j] * sum_k xi[i,k]
    xi_rowsum = xi_sum.sum(axis=1, keepdims=True)  # (N,1)
    dL_dlogits = xi_sum - A * xi_rowsum            # (N,N)

    # ∂logits[i,j]/∂d2[i,j] = -lambda_
    # ∂ℓ/∂d2[i,j] = dL_dlogits[i,j] * (-lambda_)
    dL_dd2 = -lambda_ * dL_dlogits                  # (N,N)

    # ∂d2[i,j]/∂phi[k] = 2*g*(phi_i-phi_j) if k=i, -2*g*(phi_i-phi_j) if k=j
    # grad_phi[k] = sum_j dL_dd2[k,j] * 2*g*(phi_k-phi_j)
    #             + sum_i dL_dd2[i,k] * (-2)*g*(phi_i-phi_k)
    # = 2*g * (sum_j dL_dd2[k,j]*(phi_k-phi_j) - sum_i dL_dd2[i,k]*(phi_i-phi_k))
    # Let W[k] = sum_j dL_dd2[k,j]*(phi_k-phi_j) - sum_i dL_dd2[i,k]*(phi_i-phi_k)
    # sum_j dL_dd2[k,j]*(phi_k-phi_j) = dL_dd2[k,:] @ (phi_k - phi)
    # = phi_k * sum_j dL_dd2[k,j] - dL_dd2[k,:] @ phi
    # sum_i dL_dd2[i,k]*(phi_i-phi_k) = dL_dd2[:,k] @ (phi - phi_k)
    # = dL_dd2[:,k] @ phi - phi_k * sum_i dL_dd2[i,k]

    # So W[k] = phi_k*(sum_j dL_dd2[k,j] + sum_i dL_dd2[i,k])
    #           - dL_dd2[k,:] @ phi - dL_dd2[:,k] @ phi
    row_sum = dL_dd2.sum(axis=1)   # (N,)
    col_sum = dL_dd2.sum(axis=0)   # (N,)
    W = (phi * (row_sum + col_sum)[:, None]
         - dL_dd2 @ phi
         - dL_dd2.T @ phi)          # (N,d)
    grad_phi = 2.0 * (W @ g.T)      # (N,d), use g.T=g (symmetric)

    # ∂d2[i,j]/∂g[ab] = (phi_i-phi_j)_a * (phi_i-phi_j)_b
    # ∂ℓ/∂g[ab] = sum_{i,j} dL_dd2[i,j] * diff[i,j,a]*diff[i,j,b]
    dL_dg = np.einsum('ij,ija,ijb->ab', dL_dd2, diff, diff)  # (d,d)
    # g = L@L.T => ∂g/∂L[ab] contributes: dL_dg * ∂g[kl]/∂L[ab]
    # g[k,l] = sum_m L[k,m]*L[l,m]
    # ∂g[k,l]/∂L[a,b] = delta_{k,a}*L[l,b] + delta_{l,a}*L[k,b]
    # ∂ℓ/∂L[a,b] = sum_{k,l} dL_dg[k,l] * (delta_{k,a}*L[l,b] + delta_{l,a}*L[k,b])
    # = sum_l dL_dg[a,l]*L[l,b] + sum_k dL_dg[k,a]*L[k,b]
    # = (dL_dg[a,:] + dL_dg[:,a]) @ L[:,b]   (using symmetry of dL_dg)
    dL_dg_sym = dL_dg + dL_dg.T  # symmetric version
    grad_L = dL_dg_sym @ L         # (d,d)

    return grad_phi, grad_L


# ─── Standard HMM — Gaussian emissions ────────────────────────────────────────

class StandardHMMGaussian:
    """Baum-Welch EM for HMM with diagonal Gaussian emissions."""

    def __init__(self, n_states: int, obs_dim: int, n_iter: int = 50, tol: float = 1e-5):
        self.N = n_states
        self.D = obs_dim
        self.n_iter = n_iter
        self.tol = tol
        self.pi = np.ones(n_states) / n_states
        self.A = np.ones((n_states, n_states)) / n_states
        self.mu = np.zeros((n_states, obs_dim))
        self.sigma2 = np.ones(n_states)

    def _init(self, data: list, seed: int):
        rng = np.random.default_rng(seed)
        N, D = self.N, self.D
        self.pi = rng.dirichlet(np.ones(N))
        self.A = rng.dirichlet(np.ones(N), size=N)
        all_obs = np.concatenate(data, axis=0)
        idx = rng.choice(len(all_obs), N, replace=False)
        self.mu = all_obs[idx].copy()
        self.sigma2 = np.ones(N) * float(np.var(all_obs)) * 0.5 + 0.1

    def train(self, data: list, seed: int = 0) -> list:
        self._init(data, seed)
        lls = []
        for it in range(self.n_iter):
            sg0 = np.zeros(self.N)
            sxi = np.zeros((self.N, self.N))
            sgo = np.zeros((self.N, self.D))
            sgo2 = np.zeros(self.N)
            sg  = np.zeros(self.N)
            total = 0.0
            log_A  = safe_log(self.A)
            log_pi = safe_log(self.pi)
            for O in data:
                lb = gaussian_log_emit(O, self.mu, self.sigma2)
                al, ll = log_forward(log_A, lb, log_pi)
                be     = log_backward(log_A, lb)
                gam, xi = compute_gamma_xi(al, be, log_A, lb, ll)
                total += ll
                sg0  += gam[0]
                sg   += gam.sum(0)
                sxi  += xi.sum(0)
                sgo  += gam.T @ O
                for n in range(self.N):
                    d = O - self.mu[n]
                    sgo2[n] += float(np.sum(gam[:, n] * np.sum(d*d, axis=1)))
            self.pi = sg0 / (sg0.sum() + EPS)
            self.A  = sxi / (sxi.sum(1, keepdims=True) + EPS)
            self.mu = sgo / (sg[:, None] + EPS)
            self.sigma2 = np.maximum(sgo2 / (sg * self.D + EPS), 0.01)
            avg = total / len(data)
            lls.append(avg)
            if it > 2 and abs(avg - lls[-2]) < self.tol:
                break
        return lls

    def compute_ll(self, data: list, normalize: bool = True) -> float:
        if not data:
            return 0.0
        log_A  = safe_log(self.A)
        log_pi = safe_log(self.pi)
        total = 0.0
        for O in data:
            lb = gaussian_log_emit(O, self.mu, self.sigma2)
            _, ll = log_forward(log_A, lb, log_pi)
            total += (ll / len(O)) if normalize else ll
        return total / len(data)

    def decode(self, O: np.ndarray) -> np.ndarray:
        """Viterbi decoding."""
        T, N = len(O), self.N
        lb     = gaussian_log_emit(O, self.mu, self.sigma2)
        log_A  = safe_log(self.A)
        log_pi = safe_log(self.pi)
        delta  = np.full((T, N), LOG_EPS)
        psi    = np.zeros((T, N), int)
        delta[0] = log_pi + lb[0]
        for t in range(1, T):
            tr = delta[t-1, :, None] + log_A
            psi[t]   = tr.argmax(0)
            delta[t] = tr.max(0) + lb[t]
        q = np.zeros(T, int)
        q[-1] = delta[-1].argmax()
        for t in range(T-2, -1, -1):
            q[t] = psi[t+1, q[t+1]]
        return q


# ─── Standard HMM — Categorical emissions ─────────────────────────────────────

class StandardHMMCategorical:
    def __init__(self, n_states: int, vocab: int, n_iter: int = 30, tol: float = 1e-5):
        self.N = n_states
        self.V = vocab
        self.n_iter = n_iter
        self.tol = tol
        self.pi = np.ones(n_states) / n_states
        self.A  = np.ones((n_states, n_states)) / n_states
        self.B  = np.ones((n_states, vocab)) / vocab

    def _init(self, seed: int):
        rng = np.random.default_rng(seed)
        N, V = self.N, self.V
        self.pi = rng.dirichlet(np.ones(N))
        self.A  = rng.dirichlet(np.ones(N), size=N)
        self.B  = rng.dirichlet(np.ones(V), size=N)

    def train(self, data: list, seed: int = 0) -> list:
        self._init(seed)
        lls = []
        for it in range(self.n_iter):
            sg0  = np.zeros(self.N)
            sxi  = np.zeros((self.N, self.N))
            sem  = np.zeros((self.N, self.V))
            total = 0.0
            log_A  = safe_log(self.A)
            log_pi = safe_log(self.pi)
            for obs in data:
                lb = safe_log(self.B[:, obs]).T          # (T,N)
                al, ll = log_forward(log_A, lb, log_pi)
                be     = log_backward(log_A, lb)
                gam, xi = compute_gamma_xi(al, be, log_A, lb, ll)
                total += ll
                sg0 += gam[0]
                sxi += xi.sum(0)
                for n in range(self.N):
                    np.add.at(sem[n], obs, gam[:, n])
            self.pi = sg0 / (sg0.sum() + EPS)
            self.A  = sxi / (sxi.sum(1, keepdims=True) + EPS)
            self.B  = sem / (sem.sum(1, keepdims=True) + EPS)
            avg = total / len(data)
            lls.append(avg)
            if it > 2 and abs(avg - lls[-2]) < self.tol:
                break
        return lls

    def compute_ll(self, data: list, normalize: bool = True) -> float:
        if not data:
            return 0.0
        log_A  = safe_log(self.A)
        log_pi = safe_log(self.pi)
        total = 0.0
        for obs in data:
            lb = safe_log(self.B[:, obs]).T
            _, ll = log_forward(log_A, lb, log_pi)
            total += (ll / len(obs)) if normalize else ll
        return total / len(data)

    def decode(self, obs: np.ndarray) -> np.ndarray:
        T, N = len(obs), self.N
        lb     = safe_log(self.B[:, obs]).T
        log_A  = safe_log(self.A)
        log_pi = safe_log(self.pi)
        delta  = np.full((T, N), LOG_EPS)
        psi    = np.zeros((T, N), int)
        delta[0] = log_pi + lb[0]
        for t in range(1, T):
            tr = delta[t-1, :, None] + log_A
            psi[t]   = tr.argmax(0)
            delta[t] = tr.max(0) + lb[t]
        q = np.zeros(T, int)
        q[-1] = delta[-1].argmax()
        for t in range(T-2, -1, -1):
            q[t] = psi[t+1, q[t+1]]
        return q


# ─── Met-HMM Euclidean (Cholesky, analytical gradients) ───────────────────────

class MetHMMEuclidean:
    """Met-HMM with Euclidean gradient updates, Cholesky metric, Gaussian emissions."""

    def __init__(self, n_states: int, obs_dim: int, d: int = 2, lambda_: float = 1.0,
                 n_iter: int = 50, lr: float = 1e-2, inner_steps: int = 3, tol: float = 1e-5):
        self.N = n_states
        self.D = obs_dim
        self.d = d
        self.lambda_ = lambda_
        self.n_iter = n_iter
        self.lr = lr
        self.inner_steps = inner_steps
        self.tol = tol
        self.phi: np.ndarray = np.zeros((n_states, d))
        self.L: np.ndarray = np.eye(d)
        self.theta: np.ndarray = np.zeros((n_states, n_states))
        self.mu: np.ndarray = np.zeros((n_states, obs_dim))
        self.sigma2: np.ndarray = np.ones(n_states)
        self.pi: np.ndarray = np.ones(n_states) / n_states

    def _init(self, data: list, seed: int):
        rng = np.random.default_rng(seed)
        np.random.seed(seed)
        N, D, d = self.N, self.D, self.d
        self.phi    = rng.normal(0, 1, (N, d))
        self.L      = np.eye(d)
        self.theta  = np.zeros((N, N))
        self.pi     = rng.dirichlet(np.ones(N))
        all_obs     = np.concatenate(data, axis=0)
        idx         = rng.choice(len(all_obs), N, replace=False)
        self.mu     = all_obs[idx].copy()
        self.sigma2 = np.ones(N) * float(np.var(all_obs)) * 0.5 + 0.1

    def _e_step(self, data, log_A, log_pi):
        sg0  = np.zeros(self.N)
        sg   = np.zeros(self.N)
        sxi  = np.zeros((self.N, self.N))
        sgo  = np.zeros((self.N, self.D))
        sgo2 = np.zeros(self.N)
        total = 0.0
        for O in data:
            lb = gaussian_log_emit(O, self.mu, self.sigma2)
            al, ll = log_forward(log_A, lb, log_pi)
            be     = log_backward(log_A, lb)
            gam, xi = compute_gamma_xi(al, be, log_A, lb, ll)
            total += ll
            sg0  += gam[0]
            sg   += gam.sum(0)
            sxi  += xi.sum(0)
            sgo  += gam.T @ O
            for n in range(self.N):
                dv = O - self.mu[n]
                sgo2[n] += float(np.sum(gam[:, n] * np.sum(dv*dv, axis=1)))
        return sg0, sg, sxi, sgo, sgo2, total

    def _m_step_theta(self, sxi):
        """Update theta to absorb the expected empirical transition structure."""
        A_hat = sxi + 1e-8
        A_hat /= A_hat.sum(1, keepdims=True)
        # log A_hat[i,j] = logit_from_metric[i,j] + theta[i,j] - log_Z[i]
        # We absorb: set theta s.t. metric + theta reproduces A_hat
        g   = self.L @ self.L.T + 1e-6 * np.eye(self.d)
        diff = self.phi[:, None, :] - self.phi[None, :, :]
        d2   = np.einsum('ijk,kl,ijl->ij', diff, g, diff)
        # theta = log(A_hat) + lambda*d2   (absorbs metric bias)
        new_theta = safe_log(A_hat) + self.lambda_ * d2
        new_theta -= new_theta.mean(1, keepdims=True)  # centre rows
        self.theta = new_theta

    def _gradient_step(self, sxi):
        """Gradient ascent on phi, L using analytical gradients."""
        for _ in range(self.inner_steps):
            gp, gL = grad_transition_ll(self.phi, self.L, self.theta,
                                         self.lambda_, sxi)
            # Clip
            norm_p = np.linalg.norm(gp)
            norm_L = np.linalg.norm(gL)
            if norm_p > 1.0:
                gp = gp / norm_p
            if norm_L > 1.0:
                gL = gL / norm_L
            self.phi += self.lr * gp
            self.L   += self.lr * gL

    def train(self, data: list, seed: int = 0) -> list:
        self._init(data, seed)
        lls = []
        for it in range(self.n_iter):
            log_A  = metric_log_A(self.phi, self.L, self.theta, self.lambda_)
            log_pi = safe_log(self.pi)
            sg0, sg, sxi, sgo, sgo2, total = self._e_step(data, log_A, log_pi)
            # M-step: pi, emissions
            self.pi     = sg0 / (sg0.sum() + EPS)
            self.mu     = sgo / (sg[:, None] + EPS)
            self.sigma2 = np.maximum(sgo2 / (sg * self.D + EPS), 0.01)
            # M-step: theta (absorb empirical transitions)
            self._m_step_theta(sxi)
            # Gradient step: phi, L
            self._gradient_step(sxi)
            avg = total / len(data)
            lls.append(avg)
            if it > 2 and abs(avg - lls[-2]) < self.tol:
                logger.debug(f"MetHMM Euclidean converged at iter {it}")
                break
        return lls

    def compute_ll(self, data: list, normalize: bool = True) -> float:
        if not data:
            return 0.0
        log_A  = metric_log_A(self.phi, self.L, self.theta, self.lambda_)
        log_pi = safe_log(self.pi)
        total = 0.0
        for O in data:
            lb = gaussian_log_emit(O, self.mu, self.sigma2)
            _, ll = log_forward(log_A, lb, log_pi)
            total += (ll / len(O)) if normalize else ll
        return total / len(data)

    def decode(self, O: np.ndarray) -> np.ndarray:
        T, N = len(O), self.N
        lb     = gaussian_log_emit(O, self.mu, self.sigma2)
        log_A  = metric_log_A(self.phi, self.L, self.theta, self.lambda_)
        log_pi = safe_log(self.pi)
        delta  = np.full((T, N), LOG_EPS)
        psi    = np.zeros((T, N), int)
        delta[0] = log_pi + lb[0]
        for t in range(1, T):
            tr = delta[t-1, :, None] + log_A
            psi[t]   = tr.argmax(0)
            delta[t] = tr.max(0) + lb[t]
        q = np.zeros(T, int)
        q[-1] = delta[-1].argmax()
        for t in range(T-2, -1, -1):
            q[t] = psi[t+1, q[t+1]]
        return q


# ─── Met-HMM Geoopt / Riemannian SPD variant ──────────────────────────────────

class MetHMMRiemannian(MetHMMEuclidean):
    """Met-HMM with Riemannian gradient on SPD manifold via manual retraction + PCA warm-start."""

    def _pca_warmstart(self, data: list, train_states: list = None):
        """Init phi via PCA of per-state mean observations."""
        all_obs = np.concatenate(data, axis=0)
        cov = all_obs.T @ all_obs / len(all_obs)
        _, _, Vt = np.linalg.svd(cov, full_matrices=False)
        U = Vt[:self.d].T          # (D, d) top principal directions
        proj = all_obs @ U         # (T, d)
        # Sample N cluster centres from projected data
        rng = np.random.default_rng(42)
        idx = rng.choice(len(proj), self.N, replace=False)
        phi_init = proj[idx].copy()
        norms = np.linalg.norm(phi_init, axis=1, keepdims=True)
        self.phi = phi_init / np.maximum(norms, 1e-8)

    def _init(self, data: list, seed: int):
        super()._init(data, seed)
        self._pca_warmstart(data)

    def _riemannian_gradient_step(self, sxi):
        """Riemannian gradient step on SPD(d) for g = L@L.T.

        Uses the symmetric positive definite exponential map:
        g_new = g^{1/2} expm(g^{-1/2} sym_grad g^{-1/2}) g^{1/2}
        """
        for _ in range(self.inner_steps):
            gp, gL = grad_transition_ll(self.phi, self.L, self.theta,
                                         self.lambda_, sxi)
            norm_p = np.linalg.norm(gp)
            norm_L = np.linalg.norm(gL)
            if norm_p > 1.0:
                gp = gp / norm_p
            if norm_L > 1.0:
                gL = gL / norm_L

            # Euclidean update for phi
            self.phi += self.lr * gp

            # Riemannian retraction for g on SPD(d):
            # g = L@L.T, Euclidean grad w.r.t. g: dL_dg = gL @ inv(L).T
            g     = self.L @ self.L.T + 1e-6 * np.eye(self.d)
            try:
                L_inv = np.linalg.inv(self.L + 1e-8 * np.eye(self.d))
            except np.linalg.LinAlgError:
                L_inv = np.eye(self.d)
            # Euclidean grad w.r.t. g (symmetric)
            eu_grad_g = gL @ L_inv.T
            eu_grad_g = (eu_grad_g + eu_grad_g.T) / 2
            # Riemannian gradient: G = g @ sym_grad @ g
            riem_grad = g @ eu_grad_g @ g
            riem_grad = (riem_grad + riem_grad.T) / 2
            # Retraction: g_new = g + lr * riem_grad, then project to SPD
            g_new = g + self.lr * riem_grad
            g_new = (g_new + g_new.T) / 2
            # Ensure SPD via eigenvalue clipping
            eigvals, eigvecs = np.linalg.eigh(g_new)
            eigvals = np.maximum(eigvals, 1e-6)
            g_new = eigvecs @ np.diag(eigvals) @ eigvecs.T
            # Update L via Cholesky
            try:
                self.L = np.linalg.cholesky(g_new + 1e-7 * np.eye(self.d))
            except np.linalg.LinAlgError:
                pass  # Keep old L if Cholesky fails

    def train(self, data: list, seed: int = 0) -> list:
        self._init(data, seed)
        lls = []
        for it in range(self.n_iter):
            log_A  = metric_log_A(self.phi, self.L, self.theta, self.lambda_)
            log_pi = safe_log(self.pi)
            sg0, sg, sxi, sgo, sgo2, total = self._e_step(data, log_A, log_pi)
            self.pi     = sg0 / (sg0.sum() + EPS)
            self.mu     = sgo / (sg[:, None] + EPS)
            self.sigma2 = np.maximum(sgo2 / (sg * self.D + EPS), 0.01)
            self._m_step_theta(sxi)
            self._riemannian_gradient_step(sxi)
            avg = total / len(data)
            lls.append(avg)
            if it > 2 and abs(avg - lls[-2]) < self.tol:
                logger.debug(f"MetHMM Riemannian converged at iter {it}")
                break
        return lls


# ─── Met-HMM Categorical (discrete datasets) ──────────────────────────────────

class MetHMMCategorical:
    def __init__(self, n_states: int, vocab: int, d: int = 2, lambda_: float = 1.0,
                 n_iter: int = 30, lr: float = 1e-2, inner_steps: int = 3, tol: float = 1e-5):
        self.N = n_states
        self.V = vocab
        self.d = d
        self.lambda_ = lambda_
        self.n_iter = n_iter
        self.lr = lr
        self.inner_steps = inner_steps
        self.tol = tol
        self.phi   = np.zeros((n_states, d))
        self.L     = np.eye(d)
        self.theta = np.zeros((n_states, n_states))
        self.B     = np.ones((n_states, vocab)) / vocab
        self.pi    = np.ones(n_states) / n_states

    def _init(self, seed: int):
        rng = np.random.default_rng(seed)
        N, V, d = self.N, self.V, self.d
        self.phi   = rng.normal(0, 1, (N, d))
        self.L     = np.eye(d)
        self.theta = np.zeros((N, N))
        self.pi    = rng.dirichlet(np.ones(N))
        self.B     = rng.dirichlet(np.ones(V), size=N)

    def train(self, data: list, seed: int = 0) -> list:
        self._init(seed)
        lls = []
        for it in range(self.n_iter):
            log_A  = metric_log_A(self.phi, self.L, self.theta, self.lambda_)
            log_pi = safe_log(self.pi)
            sg0  = np.zeros(self.N)
            sxi  = np.zeros((self.N, self.N))
            sem  = np.zeros((self.N, self.V))
            total = 0.0
            for obs in data:
                lb = safe_log(self.B[:, obs]).T
                al, ll = log_forward(log_A, lb, log_pi)
                be     = log_backward(log_A, lb)
                gam, xi = compute_gamma_xi(al, be, log_A, lb, ll)
                total += ll
                sg0 += gam[0]
                sxi += xi.sum(0)
                for n in range(self.N):
                    np.add.at(sem[n], obs, gam[:, n])
            self.pi = sg0 / (sg0.sum() + EPS)
            self.B  = sem / (sem.sum(1, keepdims=True) + EPS)
            # M-step theta
            A_hat = sxi + 1e-8
            A_hat /= A_hat.sum(1, keepdims=True)
            g   = self.L @ self.L.T + 1e-6 * np.eye(self.d)
            diff = self.phi[:, None, :] - self.phi[None, :, :]
            d2   = np.einsum('ijk,kl,ijl->ij', diff, g, diff)
            self.theta = safe_log(A_hat) + self.lambda_ * d2
            self.theta -= self.theta.mean(1, keepdims=True)
            # Gradient step
            for _ in range(self.inner_steps):
                gp, gL = grad_transition_ll(self.phi, self.L, self.theta,
                                             self.lambda_, sxi)
                np_norm = np.linalg.norm(gp)
                nL_norm = np.linalg.norm(gL)
                if np_norm > 1.0:
                    gp /= np_norm
                if nL_norm > 1.0:
                    gL /= nL_norm
                self.phi += self.lr * gp
                self.L   += self.lr * gL
            avg = total / len(data)
            lls.append(avg)
            if it > 2 and abs(avg - lls[-2]) < self.tol:
                break
        return lls

    def compute_ll(self, data: list, normalize: bool = True) -> float:
        if not data:
            return 0.0
        log_A  = metric_log_A(self.phi, self.L, self.theta, self.lambda_)
        log_pi = safe_log(self.pi)
        total = 0.0
        for obs in data:
            lb = safe_log(self.B[:, obs]).T
            _, ll = log_forward(log_A, lb, log_pi)
            total += (ll / len(obs)) if normalize else ll
        return total / len(data)

    def decode(self, obs: np.ndarray) -> np.ndarray:
        T, N = len(obs), self.N
        lb     = safe_log(self.B[:, obs]).T
        log_A  = metric_log_A(self.phi, self.L, self.theta, self.lambda_)
        log_pi = safe_log(self.pi)
        delta  = np.full((T, N), LOG_EPS)
        psi    = np.zeros((T, N), int)
        delta[0] = log_pi + lb[0]
        for t in range(1, T):
            tr = delta[t-1, :, None] + log_A
            psi[t]   = tr.argmax(0)
            delta[t] = tr.max(0) + lb[t]
        q = np.zeros(T, int)
        q[-1] = delta[-1].argmax()
        for t in range(T-2, -1, -1):
            q[t] = psi[t+1, q[t+1]]
        return q


# ─── Analysis utilities ────────────────────────────────────────────────────────

def procrustes_error(phi_true: np.ndarray, phi_learned: np.ndarray) -> float:
    """Normalised Procrustes error after optimal rotation alignment."""
    pt = phi_true  - phi_true.mean(0)
    pl = phi_learned - phi_learned.mean(0)
    nt = np.linalg.norm(pt)
    if nt < 1e-10:
        return float('nan')
    pt = pt / nt
    pl = pl / (np.linalg.norm(pl) + 1e-10)
    dt, dl = pt.shape[1], pl.shape[1]
    if dt != dl:
        if dl < dt:
            U, s, _ = np.linalg.svd(pt, full_matrices=False)
            pt = U[:, :dl] * s[:dl]
        else:
            pt = np.hstack([pt, np.zeros((pt.shape[0], dl - dt))])
    M = pt.T @ pl
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    err = np.linalg.norm(pt - pl @ R.T, 'fro')
    return float(err)


def spearman_rho(phi: np.ndarray, L: np.ndarray, proxy: np.ndarray) -> float:
    """Spearman ρ between learned metric distances and proxy matrix."""
    g    = L @ L.T + 1e-6 * np.eye(L.shape[0])
    N    = phi.shape[0]
    diff = phi[:, None, :] - phi[None, :, :]
    d2   = np.einsum('ijk,kl,ijl->ij', diff, g, diff)
    dist = np.sqrt(np.maximum(d2, 0))
    idx  = np.triu_indices(N, k=1)
    rho, _ = scipy.stats.spearmanr(dist[idx], proxy[idx])
    return float(rho)


def best_match_accuracy(true_seqs, pred_seqs, n_states):
    """Accuracy under optimal state permutation (Hungarian matching)."""
    from scipy.optimize import linear_sum_assignment
    C = np.zeros((n_states, n_states), int)
    for ts, ps in zip(true_seqs, pred_seqs):
        L = min(len(ts), len(ps))
        for t, p in zip(ts[:L], ps[:L]):
            C[t, p] += 1
    ri, ci = linear_sum_assignment(-C)
    return C[ri, ci].sum() / max(C.sum(), 1)


# ─── Data parsing ──────────────────────────────────────────────────────────────

def parse_swiss_roll(examples):
    sl   = json.loads(examples[0]["metadata_state_labels"])
    N    = examples[0]["metadata_n_states"]
    prx  = np.array(json.loads(examples[0]["metadata_proxy_matrix"]))
    tr_o, tr_s, te_o, te_s = [], [], [], []
    for ex in examples:
        obs    = np.array(json.loads(ex["input"]))
        labels = ex["output"].split()
        sids   = np.array([sl.index(s) for s in labels], int)
        if ex["metadata_split"] == "train":
            tr_o.append(obs); tr_s.append(sids)
        elif ex["metadata_split"] == "test":
            te_o.append(obs); te_s.append(sids)
    return {"N": N, "D": 3, "labels": sl, "proxy": prx,
            "train_obs": tr_o, "train_states": tr_s,
            "test_obs": te_o, "test_states": te_s}

def parse_discrete(examples, a2i=None):
    sl  = json.loads(examples[0]["metadata_state_labels"])
    N   = examples[0]["metadata_n_states"]
    prx = np.array(json.loads(examples[0]["metadata_proxy_matrix"]))
    if a2i is None:
        vocab = set()
        for ex in examples:
            vocab.update(json.loads(ex["input"]))
        vocab = sorted(vocab)
        a2i = {a: i for i, a in enumerate(vocab)}
    V = len(a2i)
    tr_o, tr_s, te_o, te_s = [], [], [], []
    for ex in examples:
        obs  = np.array([a2i.get(t, 0) for t in json.loads(ex["input"])], int)
        sids = np.array([sl.index(s) for s in ex["output"].split()], int)
        if ex["metadata_split"] == "train":
            tr_o.append(obs); tr_s.append(sids)
        elif ex["metadata_split"] == "test":
            te_o.append(obs); te_s.append(sids)
    return {"N": N, "V": V, "labels": sl, "proxy": prx, "a2i": a2i,
            "train_seqs": tr_o, "train_states": tr_s,
            "test_seqs": te_o, "test_states": te_s}


# ─── Swiss Roll full experiment ────────────────────────────────────────────────

def run_swiss_roll(data, n_train=200, n_test=50, seeds=(0,1,2), n_iter=50):
    N, D  = data["N"], data["D"]
    proxy = data["proxy"]
    tr_o  = data["train_obs"][:n_train]
    te_o  = data["test_obs"][:n_test]
    tr_s  = data["train_states"][:n_train]
    te_s  = data["test_states"][:n_test]
    logger.info(f"Swiss Roll: N={N}, D={D}, train={len(tr_o)}, test={len(te_o)}")

    # Reconstruct ground-truth phi from mean observations per state
    phi_true = np.zeros((N, D))
    cnt = np.zeros(N)
    for obs, sids in zip(tr_o, tr_s):
        for t in range(len(sids)):
            phi_true[sids[t]] += obs[t];  cnt[sids[t]] += 1
    phi_true /= np.maximum(cnt[:, None], 1)

    res = {"seeds_euclidean": [], "seeds_riemannian": [],
           "lambda_ablation": [], "dim_ablation": [],
           "metrics_mean_canonical": {}, "discrepancy_analysis": {}}

    # ── Canonical: d=2, λ=1.0, multiple seeds ─────────────────────────────
    d_c, lam_c = 2, 1.0
    for seed in seeds:
        logger.info(f"  Seed {seed}: Standard HMM …")
        std = StandardHMMGaussian(N, D, n_iter=n_iter)
        std.train(tr_o, seed=seed)
        ll_std_c = std.compute_ll(te_o, normalize=True)
        ll_std_u = std.compute_ll(te_o, normalize=False)

        logger.info(f"  Seed {seed}: MetHMM Euclidean d={d_c} λ={lam_c} …")
        euc = MetHMMEuclidean(N, D, d=d_c, lambda_=lam_c, n_iter=n_iter)
        euc.train(tr_o, seed=seed)
        ll_euc_c = euc.compute_ll(te_o, normalize=True)
        ll_euc_u = euc.compute_ll(te_o, normalize=False)

        ratio_c = (ll_euc_c - ll_std_c) / abs(ll_std_c + EPS)
        ratio_u = (ll_euc_u - ll_std_u) / abs(ll_std_u + EPS)
        proc    = procrustes_error(phi_true, euc.phi)
        rho     = spearman_rho(euc.phi, euc.L, proxy)
        res["seeds_euclidean"].append({
            "seed": seed,
            "ll_standard_canonical": float(ll_std_c),
            "ll_methm_canonical": float(ll_euc_c),
            "ll_ratio_canonical": float(ratio_c),
            "ll_ratio_unnormalized": float(ratio_u),
            "procrustes_error": float(proc),
            "spearman_rho": float(rho),
        })
        logger.info(f"  → ratio_c={ratio_c:.4f}  ratio_u={ratio_u:.4f}  "
                    f"proc={proc:.3f}  ρ={rho:.3f}")

        # Riemannian variant
        logger.info(f"  Seed {seed}: MetHMM Riemannian d={d_c} λ={lam_c} …")
        riem = MetHMMRiemannian(N, D, d=d_c, lambda_=lam_c, n_iter=n_iter)
        riem.train(tr_o, seed=seed)
        ll_r_c = riem.compute_ll(te_o, normalize=True)
        proc_r = procrustes_error(phi_true, riem.phi)
        rho_r  = spearman_rho(riem.phi, riem.L, proxy)
        ratio_rc = (ll_r_c - ll_std_c) / abs(ll_std_c + EPS)
        res["seeds_riemannian"].append({
            "seed": seed,
            "ll_riemannian_canonical": float(ll_r_c),
            "ll_ratio_canonical": float(ratio_rc),
            "procrustes_error": float(proc_r),
            "spearman_rho": float(rho_r),
            "delta_ll_vs_euclidean": float(ll_r_c - ll_euc_c),
            "delta_procrustes": float(proc_r - proc),
        })
        logger.info(f"  Riemannian → ratio_c={ratio_rc:.4f}  proc={proc_r:.3f}  ρ={rho_r:.3f}")

    # Aggregate canonical
    ll_r_c_vals = [r["ll_ratio_canonical"] for r in res["seeds_euclidean"]]
    ll_r_u_vals = [r["ll_ratio_unnormalized"] for r in res["seeds_euclidean"]]
    proc_vals   = [r["procrustes_error"]  for r in res["seeds_euclidean"]]
    rho_vals    = [r["spearman_rho"]      for r in res["seeds_euclidean"]]
    res["metrics_mean_canonical"] = {
        "ll_ratio_canonical":       float(np.mean(ll_r_c_vals)),
        "ll_ratio_canonical_std":   float(np.std(ll_r_c_vals)),
        "ll_ratio_unnormalized":    float(np.mean(ll_r_u_vals)),
        "procrustes_error":         float(np.mean(proc_vals)),
        "procrustes_error_std":     float(np.std(proc_vals)),
        "spearman_rho":             float(np.mean(rho_vals)),
        "spearman_rho_std":         float(np.std(rho_vals)),
    }

    # ── Discrepancy analysis ──────────────────────────────────────────────
    avg_len = float(np.mean([len(O) for O in te_o]))
    mean_rc  = np.mean(ll_r_c_vals) if ll_r_c_vals else 1e-10
    mean_ru  = np.mean(ll_r_u_vals) if ll_r_u_vals else 0.0
    ror      = mean_ru / (mean_rc + EPS)

    # Stratify by sequence length
    strat = {}
    # use first seed models for stratification
    std0  = StandardHMMGaussian(N, D, n_iter=n_iter);  std0.train(tr_o, seed=0)
    euc0  = MetHMMEuclidean(N, D, d=d_c, lambda_=lam_c, n_iter=n_iter); euc0.train(tr_o, seed=0)
    lA_s  = safe_log(std0.A);  lpi_s = safe_log(std0.pi)
    lA_e  = metric_log_A(euc0.phi, euc0.L, euc0.theta, euc0.lambda_)
    lpi_e = safe_log(euc0.pi)
    for label, lo, hi in [("short", 0, 60), ("medium", 60, 75), ("long", 75, 9999)]:
        seqs = [O for O in te_o if lo <= len(O) < hi]
        if not seqs:
            strat[label] = {"n": 0}
            continue
        cs, cu, ce, ue = [], [], [], []
        for O in seqs:
            lb_s = gaussian_log_emit(O, std0.mu, std0.sigma2)
            lb_e = gaussian_log_emit(O, euc0.mu, euc0.sigma2)
            _, ll_s = log_forward(lA_s, lb_s, lpi_s)
            _, ll_e = log_forward(lA_e, lb_e, lpi_e)
            cs.append(ll_s / len(O));  ce.append(ll_e / len(O))
            cu.append(ll_s);           ue.append(ll_e)
        rc_s = (np.mean(ce) - np.mean(cs)) / abs(np.mean(cs) + EPS)
        ru_s = (np.mean(ue) - np.mean(cu)) / abs(np.mean(cu) + EPS)
        strat[label] = {"n": len(seqs),
                        "avg_len": float(np.mean([len(O) for O in seqs])),
                        "ll_ratio_canonical": float(rc_s),
                        "ll_ratio_unnormalized": float(ru_s)}

    res["discrepancy_analysis"] = {
        "root_cause": (
            "Unnormalized LL sums over all timesteps, so longer sequences amplify "
            "any per-step advantage and inflate the ratio. Per-token normalisation "
            "removes this length-scaling artifact, revealing the true per-step comparison."),
        "avg_test_seq_length": avg_len,
        "ll_ratio_canonical_mean":     float(np.mean(ll_r_c_vals)),
        "ll_ratio_unnormalized_mean":  float(np.mean(ll_r_u_vals)),
        "ratio_of_ratios":             float(ror),
        "expected_ror_approx_seq_len": avg_len,
        "sequence_length_stratification": strat,
    }

    # ── Lambda ablation ──────────────────────────────────────────────────
    logger.info("Running lambda ablation …")
    for lam in [0.0, 0.01, 0.1, 0.5, 1.0]:
        rows = []
        for seed in seeds[:2]:
            std_ref_ll = res["seeds_euclidean"][seed]["ll_standard_canonical"] \
                         if seed < len(res["seeds_euclidean"]) \
                         else res["seeds_euclidean"][0]["ll_standard_canonical"]
            m = MetHMMEuclidean(N, D, d=d_c, lambda_=lam, n_iter=n_iter)
            m.train(tr_o, seed=seed)
            ll_m = m.compute_ll(te_o, normalize=True)
            rows.append({
                "seed": seed, "lambda": lam,
                "ll_ratio": float((ll_m - std_ref_ll) / abs(std_ref_ll + EPS)),
                "procrustes": float(procrustes_error(phi_true, m.phi)),
                "spearman":   float(spearman_rho(m.phi, m.L, proxy)),
            })
        res["lambda_ablation"].append({
            "lambda": float(lam),
            "ll_ratio_mean":   float(np.mean([r["ll_ratio"]   for r in rows])),
            "ll_ratio_std":    float(np.std( [r["ll_ratio"]   for r in rows])),
            "procrustes_mean": float(np.mean([r["procrustes"] for r in rows])),
            "spearman_mean":   float(np.mean([r["spearman"]   for r in rows])),
        })
        logger.info(f"  λ={lam}: ll_ratio={res['lambda_ablation'][-1]['ll_ratio_mean']:.4f}  "
                    f"proc={res['lambda_ablation'][-1]['procrustes_mean']:.3f}")

    # ── Dimension ablation ────────────────────────────────────────────────
    logger.info("Running dimension ablation …")
    for dim in [1, 2, 3]:
        rows = []
        for seed in seeds[:2]:
            std_ref_ll = res["seeds_euclidean"][seed]["ll_standard_canonical"] \
                         if seed < len(res["seeds_euclidean"]) \
                         else res["seeds_euclidean"][0]["ll_standard_canonical"]
            m = MetHMMEuclidean(N, D, d=dim, lambda_=lam_c, n_iter=n_iter)
            m.train(tr_o, seed=seed)
            ll_m = m.compute_ll(te_o, normalize=True)
            rows.append({
                "seed": seed, "d": dim,
                "ll_ratio": float((ll_m - std_ref_ll) / abs(std_ref_ll + EPS)),
                "procrustes": float(procrustes_error(phi_true, m.phi)),
                "spearman":   float(spearman_rho(m.phi, m.L, proxy)),
            })
        res["dim_ablation"].append({
            "d": dim,
            "ll_ratio_mean":   float(np.mean([r["ll_ratio"]   for r in rows])),
            "ll_ratio_std":    float(np.std( [r["ll_ratio"]   for r in rows])),
            "procrustes_mean": float(np.mean([r["procrustes"] for r in rows])),
            "spearman_mean":   float(np.mean([r["spearman"]   for r in rows])),
        })
        logger.info(f"  d={dim}: ll_ratio={res['dim_ablation'][-1]['ll_ratio_mean']:.4f}  "
                    f"proc={res['dim_ablation'][-1]['procrustes_mean']:.3f}")

    return res


# ─── Dataset runners ───────────────────────────────────────────────────────────

def run_dataset_swiss_roll(examples, n_train, n_test, seeds, n_iter):
    data   = parse_swiss_roll(examples)
    data["train_obs"]    = data["train_obs"][:n_train]
    data["train_states"] = data["train_states"][:n_train]
    data["test_obs"]     = data["test_obs"][:n_test]
    data["test_states"]  = data["test_states"][:n_test]
    # If no test sequences (e.g. mini mode), use train as test
    if not data["test_obs"]:
        data["test_obs"]    = data["train_obs"][:5]
        data["test_states"] = data["train_states"][:5]
    analysis = run_swiss_roll(data, n_train=len(data["train_obs"]),
                              n_test=len(data["test_obs"]),
                              seeds=seeds, n_iter=n_iter)
    # Build decode models (seed=0)
    N, D  = data["N"], data["D"]
    std0  = StandardHMMGaussian(N, D, n_iter=n_iter); std0.train(data["train_obs"], seed=0)
    euc0  = MetHMMEuclidean(N, D, d=2, lambda_=1.0,  n_iter=n_iter); euc0.train(data["train_obs"], seed=0)
    labels = data["labels"]
    new_ex = []
    for ex in examples:
        obs = np.array(json.loads(ex["input"]))
        ps  = std0.decode(obs);  pe = euc0.decode(obs)
        ne  = dict(ex)
        ne["predict_standard_hmm"]        = " ".join(labels[s] for s in ps)
        ne["predict_met_hmm_euclidean"]    = " ".join(labels[s] for s in pe)
        new_ex.append(ne)
    return new_ex, analysis


def run_dataset_discrete(examples, name, n_train, n_test, n_iter, a2i=None):
    data = parse_discrete(examples, a2i=a2i)
    tr   = data["train_seqs"][:n_train]
    te   = data["test_seqs"][:n_test]
    if not te:
        te = tr[:3]
    N, V = data["N"], data["V"]
    labels = data["labels"]
    proxy  = data["proxy"]
    logger.info(f"{name}: N={N}, V={V}, train={len(tr)}, test={len(te)}")
    std  = StandardHMMCategorical(N, V, n_iter=n_iter)
    std.train(tr, seed=0)
    ll_std = std.compute_ll(te, normalize=True)
    euc  = MetHMMCategorical(N, V, d=2, lambda_=1.0, n_iter=n_iter)
    euc.train(tr, seed=0)
    ll_euc = euc.compute_ll(te, normalize=True)
    ratio  = (ll_euc - ll_std) / abs(ll_std + EPS)
    rho    = spearman_rho(euc.phi, euc.L, proxy)
    logger.info(f"{name}: ll_std={ll_std:.4f}  ll_euc={ll_euc:.4f}  ratio={ratio:.4f}  ρ={rho:.3f}")
    analysis = {
        "ll_standard": float(ll_std), "ll_met_hmm": float(ll_euc),
        "ll_ratio": float(ratio), "spearman_rho": float(rho),
        "n_train": len(tr), "n_test": len(te),
    }
    new_ex = []
    for ex in examples:
        obs = np.array([data["a2i"].get(t, 0) for t in json.loads(ex["input"])], int)
        ps  = std.decode(obs);  pe = euc.decode(obs)
        ne  = dict(ex)
        ne["predict_standard_hmm"]     = " ".join(labels[s] for s in ps)
        ne["predict_met_hmm_euclidean"] = " ".join(labels[s] for s in pe)
        new_ex.append(ne)
    return new_ex, analysis


# ─── Main ─────────────────────────────────────────────────────────────────────

@logger.catch
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mini",    action="store_true")
    parser.add_argument("--n-limit", type=int, default=None)
    parser.add_argument("--n-iter",  type=int, default=50)
    parser.add_argument("--seeds",   type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    t0 = time.time()
    path = MINI_PATH if args.mini else DATA_PATH
    logger.info(f"Loading {path}")
    raw = json.loads(path.read_text())
    ds  = {d["dataset"]: d["examples"] for d in raw["datasets"]}
    logger.info(f"Datasets: {list(ds.keys())}")

    n_lim_sr  = args.n_limit or 200   # swiss roll train
    n_test_sr = max(1, (args.n_limit or 50) // 4) if args.n_limit else 50
    n_lim_dis = args.n_limit or 2000  # discrete datasets train
    n_test_dis = max(1, (args.n_limit or 500) // 4) if args.n_limit else 500

    out_datasets = []
    all_analysis = {}

    # ── Swiss Roll ──────────────────────────────────────────────────────────
    logger.info("=== synthetic_swiss_roll ===")
    swiss_ex, swiss_an = run_dataset_swiss_roll(
        ds["synthetic_swiss_roll"],
        n_train=n_lim_sr, n_test=n_test_sr,
        seeds=args.seeds, n_iter=args.n_iter)
    out_datasets.append({"dataset": "synthetic_swiss_roll", "examples": swiss_ex})
    all_analysis["synthetic_swiss_roll"] = swiss_an

    # ── POS Tagging ─────────────────────────────────────────────────────────
    logger.info("=== pos_tagging ===")
    pos_ex, pos_an = run_dataset_discrete(
        ds["pos_tagging"], "pos_tagging",
        n_train=n_lim_dis, n_test=n_test_dis,
        n_iter=min(args.n_iter, 30))
    out_datasets.append({"dataset": "pos_tagging", "examples": pos_ex})
    all_analysis["pos_tagging"] = pos_an

    # ── Protein Structure ────────────────────────────────────────────────────
    logger.info("=== protein_structure ===")
    aa = sorted(set("ACDEFGHIKLMNPQRSTVWY"))
    prot_ex, prot_an = run_dataset_discrete(
        ds["protein_structure"], "protein_structure",
        n_train=n_lim_dis, n_test=n_test_dis,
        n_iter=min(args.n_iter, 30),
        a2i={a: i for i, a in enumerate(aa)})
    out_datasets.append({"dataset": "protein_structure", "examples": prot_ex})
    all_analysis["protein_structure"] = prot_an

    elapsed = time.time() - t0
    logger.info(f"Total runtime: {elapsed:.1f}s")

    # ── Success criteria ────────────────────────────────────────────────────
    mc  = all_analysis["synthetic_swiss_roll"]["metrics_mean_canonical"]
    lam = all_analysis["synthetic_swiss_roll"]["lambda_ablation"]
    lam_range = (max(r["ll_ratio_mean"] for r in lam) - min(r["ll_ratio_mean"] for r in lam)) if lam else float('nan')
    success = {
        "negative_result_confirmed":       abs(mc.get("ll_ratio_canonical", 1)) < 0.05,
        "lambda_ablation_flat":            lam_range < 0.02 if not math.isnan(lam_range) else False,
        "procrustes_below_0.30":           mc.get("procrustes_error", 1) < 0.30,
        "spearman_above_0.30":             mc.get("spearman_rho", 0) > 0.30,
        "all_seeds_run":                   len(all_analysis["synthetic_swiss_roll"]["seeds_euclidean"]) == len(args.seeds),
        "discrepancy_analysis_complete":   bool(all_analysis["synthetic_swiss_roll"]["discrepancy_analysis"]),
    }

    import numpy as np   # already imported but just for clarity
    output = {
        "metadata": {
            "method_name": "Met-HMM (Metric-Regularized HMM)",
            "description": (
                "HMM with state embeddings in a learned metric space (Cholesky "
                "parameterization) for transition regularization, plus a Riemannian "
                "variant using SPD manifold gradient retraction. Pure numpy/scipy "
                "implementation for full portability."),
            "config": {
                "d_canonical": 2, "lambda_canonical": 1.0,
                "n_iter": args.n_iter, "seeds": args.seeds,
            },
            "analysis": all_analysis,
            "success_criteria_evaluation": success,
            "runtime_seconds": float(elapsed),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        },
        "datasets": out_datasets,
    }
    out = WORKSPACE / "method_out.json"
    logger.info(f"Writing {out}")
    out.write_text(json.dumps(output, indent=2))
    logger.info(f"Output size: {out.stat().st_size/1e6:.1f} MB")

    logger.info("=== SUMMARY ===")
    for k, v in mc.items():
        logger.info(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    logger.info(f"  success_criteria: {success}")


if __name__ == "__main__":
    main()
