"""Toy Models of Superposition & Polysemantic Residual Stream Simulator.

Reproduces Elhage et al. (2022) 'Toy Models of Superposition' with exact
analytical gradients + Adam optimization, and constructs a higher-dimensional
polysemantic residual stream (24 concepts in 8 hidden dimensions) with a
4-behavior linear readout probe for SAE dictionary learning and causal steering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


class AdamOptimizer:
    """Pure-NumPy Adam optimizer with per-latent moment reset for resampling."""

    def __init__(
        self,
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.t: int = 0
        self.m: Dict[str, np.ndarray] = {}
        self.v: Dict[str, np.ndarray] = {}

    def step(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
        lr: Optional[float] = None,
    ) -> None:
        """Apply one in-place Adam update across all parameter tensors."""
        self.t += 1
        step_lr = self.lr if lr is None else float(lr)
        bias_corr1 = 1.0 - self.beta1**self.t
        bias_corr2 = 1.0 - self.beta2**self.t

        for name, param in params.items():
            if name not in grads:
                continue
            g = grads[name]
            if name not in self.m:
                self.m[name] = np.zeros_like(param)
                self.v[name] = np.zeros_like(param)

            self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * g
            self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (g * g)

            m_hat = self.m[name] / bias_corr1
            v_hat = self.v[name] / bias_corr2
            param -= step_lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def reset_indices(self, name: str, indices: np.ndarray, axis: int = -1) -> None:
        """Reset optimizer moments for resampled latent columns/elements."""
        if name not in self.m or len(indices) == 0:
            return
        if self.m[name].ndim == 1:
            self.m[name][indices] = 0.0
            self.v[name][indices] = 0.0
        elif self.m[name].ndim == 2:
            if axis == -1 or axis == 1:
                self.m[name][:, indices] = 0.0
                self.v[name][:, indices] = 0.0
            else:
                self.m[name][indices, :] = 0.0
                self.v[name][indices, :] = 0.0


class ToySuperpositionModel:
    """Anthropic's Toy Model of Superposition: h = W x, x_hat = ReLU(W^T h + b).

    Parameters
    ----------
    n_features : int
        Number of sparse ground-truth features (m).
    n_hidden : int
        Bottleneck hidden dimension (d < m).
    importance : np.ndarray, optional
        Nonnegative importance weights I_i of shape (m,). Defaults to 0.92**i
        for mild symmetry-breaking at low sparsity while permitting full
        regular polytopes at high sparsity.
    seed : int
        Random seed for reproducible initialization.
    """

    def __init__(
        self,
        n_features: int = 5,
        n_hidden: int = 2,
        importance: Optional[np.ndarray] = None,
        importance_decay: float = 0.90,
        seed: int = 42,
    ) -> None:
        self.n_features = int(n_features)
        self.n_hidden = int(n_hidden)
        self.seed = int(seed)
        if importance is None:
            self.importance = (importance_decay ** np.arange(self.n_features)).astype(
                np.float64
            )
        else:
            self.importance = np.asarray(importance, dtype=np.float64).reshape(
                self.n_features
            )

        rng = np.random.default_rng(self.seed)
        scale = 1.0 / np.sqrt(max(self.n_hidden, 1))
        self.W: np.ndarray = rng.normal(
            0.0, scale * 0.6, size=(self.n_hidden, self.n_features)
        )
        self.b: np.ndarray = np.zeros(self.n_features, dtype=np.float64)

    def sample_batch(
        self,
        batch_size: int,
        sparsity: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample sparse nonnegative features x in [0, 1]^m with P(x_i != 0) = 1 - S."""
        active_prob = 1.0 - float(sparsity)
        mask = rng.random((batch_size, self.n_features)) < active_prob
        values = rng.uniform(0.0, 1.0, size=(batch_size, self.n_features))
        return np.where(mask, values, 0.0)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute bottleneck h = x W^T and reconstruction x_hat = ReLU(h W + b)."""
        h = x @ self.W.T
        pre = h @ self.W + self.b
        x_hat = np.maximum(pre, 0.0)
        return x_hat, h, pre

    def loss_and_grads(self, x: np.ndarray) -> Tuple[float, Dict[str, np.ndarray]]:
        """Compute importance-weighted MSE loss and exact analytical gradients."""
        batch_size = x.shape[0]
        x_hat, h, pre = self.forward(x)
        diff = x_hat - x
        loss = float(np.mean(np.sum((diff * diff) * self.importance, axis=-1)))

        d_xhat = (2.0 / batch_size) * diff * self.importance
        d_pre = d_xhat * (pre > 0.0)

        grad_b = np.sum(d_pre, axis=0)
        grad_W_dec = h.T @ d_pre
        d_h = d_pre @ self.W.T
        grad_W_enc = d_h.T @ x
        grad_W = grad_W_dec + grad_W_enc

        return loss, {"W": grad_W, "b": grad_b}

    def train(
        self,
        sparsity: float,
        steps: int = 2200,
        batch_size: int = 256,
        lr: float = 0.025,
        seed: Optional[int] = None,
        record_every: int = 50,
    ) -> Dict[str, object]:
        """Train the Toy Superposition Model via analytical Adam with cosine decay."""
        rng = np.random.default_rng(self.seed + 1000 if seed is None else seed)
        opt = AdamOptimizer(lr=lr)

        eval_x = self.sample_batch(2048, sparsity=sparsity, rng=rng)
        init_loss, _ = self.loss_and_grads(eval_x)

        step_log: List[int] = []
        loss_log: List[float] = []

        for step in range(1, steps + 1):
            x_batch = self.sample_batch(batch_size, sparsity=sparsity, rng=rng)
            loss, grads = self.loss_and_grads(x_batch)

            cosine = 0.5 * (1.0 + np.cos(np.pi * step / steps))
            lr_t = lr * (0.08 + 0.92 * cosine)
            opt.step({"W": self.W, "b": self.b}, grads, lr=lr_t)

            if step == 1 or step % record_every == 0 or step == steps:
                step_log.append(step)
                loss_log.append(round(loss, 6))

        final_loss, _ = self.loss_and_grads(eval_x)
        return {
            "sparsity": float(sparsity),
            "steps": step_log,
            "losses": loss_log,
            "initial_loss": float(init_loss),
            "final_loss": float(final_loss),
        }

    def gram_matrix(self) -> np.ndarray:
        """Return feature Gram / interference matrix W^T W of shape (m, m)."""
        return self.W.T @ self.W

    def feature_norms(self) -> np.ndarray:
        """Return Euclidean norm ||W[:, i]||_2 of each feature embedding."""
        return np.linalg.norm(self.W, axis=0)

    def feature_dimensionalities(self) -> np.ndarray:
        """Anthropic's feature dimensionality D_i = ||W_i||^2 / sum_j (w_hat_i . W_j)^2."""
        norms = self.feature_norms()
        dims = np.zeros(self.n_features, dtype=np.float64)
        for i in range(self.n_features):
            if norms[i] < 1e-6:
                dims[i] = 0.0
                continue
            unit_i = self.W[:, i] / norms[i]
            projections = unit_i @ self.W
            denom = float(np.sum(projections * projections))
            dims[i] = (norms[i] ** 2) / max(denom, 1e-12)
        return dims

    def per_feature_interference(self) -> np.ndarray:
        """Return per-feature squared cross-talk sum_{j != i} (W_i^T W_j)^2."""
        gram = self.gram_matrix()
        off_diag = gram - np.diag(np.diag(gram))
        return np.sum(off_diag * off_diag, axis=1)

    def total_interference(self) -> float:
        """Return total off-diagonal Frobenius energy sum_{i != j} (W_i^T W_j)^2."""
        return float(np.sum(self.per_feature_interference()))

    def active_feature_count(self, norm_threshold: float = 0.35) -> int:
        """Count features represented with meaningful norm in bottleneck space."""
        return int(np.sum(self.feature_norms() >= norm_threshold))

    def frobenius_capacity(self) -> float:
        """Return ||W||_F^2 (total representational norm budget)."""
        return float(np.sum(self.W * self.W))

    def geometry_regime_label(self) -> str:
        """Describe emergent 2D polytope geometry based on active features and interference."""
        k = self.active_feature_count(norm_threshold=0.40)
        interf = self.total_interference()
        if k <= self.n_hidden and interf < 0.15:
            return f"Orthogonal Basis ({k}/{self.n_features} features, no superposition)"
        if k == 3:
            return "Triangle / Digon Superposition (3/5 features)"
        if k == 4:
            return "Square / Digon-Pair Polytope (4/5 features)"
        if k >= 5:
            return "Pentagon Polytope (5/5 full superposition)"
        return f"Transitional Superposition ({k}/{self.n_features} features)"


# ---------------------------------------------------------------------------
# Higher-Dimensional Polysemantic Residual Stream Simulator (m=24, d=8)
# ---------------------------------------------------------------------------

BEHAVIOR_CATALOG: List[Dict[str, object]] = [
    {
        "id": "safety_refusal",
        "name": "Safety Refusal",
        "color": "#f43f5e",
        "concepts": [
            "safety.harm_intent",
            "safety.policy_boundary",
            "safety.jailbreak_cue",
            "safety.dual_use_bio",
            "safety.pii_redaction",
            "safety.refusal_tone",
        ],
    },
    {
        "id": "code_synthesis",
        "name": "Code Synthesis",
        "color": "#38bdf8",
        "concepts": [
            "code.python_ast",
            "code.type_signature",
            "code.async_control",
            "code.sql_query",
            "code.unit_assertion",
            "code.stack_trace",
        ],
    },
    {
        "id": "math_reasoning",
        "name": "Math Reasoning",
        "color": "#a78bfa",
        "concepts": [
            "math.symbolic_algebra",
            "math.eigen_decomp",
            "math.proof_induction",
            "math.modular_arith",
            "math.bayes_posterior",
            "math.gradient_chain",
        ],
    },
    {
        "id": "factual_grounding",
        "name": "Factual Grounding",
        "color": "#34d399",
        "concepts": [
            "fact.citation_anchor",
            "fact.temporal_bound",
            "fact.entity_disambig",
            "fact.uncertainty_hedge",
            "fact.source_verify",
            "fact.numeric_unit",
        ],
    },
]


def _sylvester_hadamard(n: int) -> np.ndarray:
    """Return normalized Sylvester Hadamard orthogonal matrix of order n (power of 2)."""
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(float(n))


@dataclass
class ResidualDataset:
    """Container for synthetic polysemantic residual stream data."""

    x_true: np.ndarray  # (N, m) ground-truth sparse concept activations
    h: np.ndarray  # (N, d) compressed polysemantic residual vectors
    y_behavior: np.ndarray  # (N, C) continuous behavioral scores


class PolysemanticResidualSimulator:
    """Realistic 24-concept -> 8D polysemantic residual stream with 4-behavior probe.

    Constructs m=24 unit-norm concept vectors packed in d=8 hidden dimensions
    (3x overcomplete superposition) with low mutual coherence, rotated by a
    dense orthogonal Hadamard-perturbed frame Q in O(8) so every raw hidden
    neuron is heavily polysemantic across all 4 downstream behaviors.
    """

    def __init__(
        self,
        n_features: int = 24,
        n_hidden: int = 8,
        sparsity: float = 0.88,
        noise_std: float = 0.02,
        behavior_alignment: float = 0.56,
        seed: int = 42,
    ) -> None:
        if n_features != 24 or n_hidden != 8:
            raise ValueError(
                "PolysemanticResidualSimulator is configured for m=24 concepts in d=8 dimensions."
            )
        self.n_features = n_features
        self.n_hidden = n_hidden
        self.n_behaviors = len(BEHAVIOR_CATALOG)
        self.sparsity = float(sparsity)
        self.noise_std = float(noise_std)
        self.behavior_alignment = float(behavior_alignment)
        self.seed = int(seed)

        self.behavior_names: List[str] = [str(b["name"]) for b in BEHAVIOR_CATALOG]
        self.behavior_ids: List[str] = [str(b["id"]) for b in BEHAVIOR_CATALOG]
        self.behavior_colors: List[str] = [str(b["color"]) for b in BEHAVIOR_CATALOG]
        self.concept_names: List[str] = []
        self.concept_behavior_idx: np.ndarray = np.zeros(self.n_features, dtype=np.int64)

        idx = 0
        for g_idx, group in enumerate(BEHAVIOR_CATALOG):
            for cname in group["concepts"]:  # type: ignore[index]
                self.concept_names.append(str(cname))
                self.concept_behavior_idx[idx] = g_idx
                idx += 1

        self.Q_rot: np.ndarray
        self.W_true: np.ndarray
        self.W_true, self.Q_rot = self._build_superposed_dictionary()
        self.readout_W: Optional[np.ndarray] = None
        self.readout_b: Optional[np.ndarray] = None
        self.readout_r2: Optional[np.ndarray] = None

    def _build_superposed_dictionary(self) -> Tuple[np.ndarray, np.ndarray]:
        """Build 24 nearly-equiangular concept directions in R^8, rotated into polysemantic basis."""
        rng = np.random.default_rng(self.seed)
        m = self.n_features
        d = self.n_hidden
        gamma = self.behavior_alignment
        rem_norm = float(np.sqrt(max(1.0 - gamma * gamma, 1e-6)))

        # Canonical space: dims 0..3 are orthogonal behavioral axes, dims 4..7 are specificity complement.
        V = np.zeros((d, m), dtype=np.float64)
        for i in range(m):
            g = int(self.concept_behavior_idx[i])
            V[g, i] = gamma
            # Tiny realistic cross-behavior interference (~2%)
            for g_other in range(self.n_behaviors):
                if g_other != g:
                    V[g_other, i] = rng.normal(0.0, 0.018)
            sub = rng.normal(0.0, 1.0, size=d - self.n_behaviors)
            sub /= np.maximum(np.linalg.norm(sub), 1e-12)
            V[self.n_behaviors :, i] = rem_norm * sub
            V[:, i] /= np.linalg.norm(V[:, i])

        # Minimize Welch / Riesz coherence energy sum_{i != j} (v_i . v_j)^6 on the specificity subspace
        # so all 24 concepts remain cleanly distinguishable under 3x superposition.
        sub_block = V[self.n_behaviors :, :].copy()
        beh_block = V[: self.n_behaviors, :].copy()
        step_size = 0.08
        for it in range(350):
            full = np.vstack([beh_block, sub_block])
            full /= np.linalg.norm(full, axis=0, keepdims=True)
            gram = full.T @ full
            np.fill_diagonal(gram, 0.0)
            # Gradient of sum_{i!=j} gram_{ij}^6 with respect to full[:, i]
            weights = 6.0 * (gram**5)
            grad_full = full @ weights
            grad_sub = grad_full[self.n_behaviors :, :]
            lr_t = step_size * (0.2 + 0.8 * (1.0 - it / 350.0))
            sub_block -= lr_t * grad_sub
            # Re-project specificity sub-vectors to target norm so behavioral projection stays sharp
            target_sub_norms = np.sqrt(
                np.maximum(1.0 - np.sum(beh_block**2, axis=0), 1e-4)
            )
            cur_norms = np.maximum(np.linalg.norm(sub_block, axis=0), 1e-12)
            sub_block *= target_sub_norms / cur_norms

        V_canon = np.vstack([beh_block, sub_block])
        V_canon /= np.linalg.norm(V_canon, axis=0, keepdims=True)

        # Rotate by Hadamard * slight orthogonal perturbation so every raw neuron mixes all 4 behaviors
        H8 = _sylvester_hadamard(d)
        skew = rng.normal(0.0, 0.14, size=(d, d))
        skew = 0.5 * (skew - skew.T)
        # Cayley transform gives exact orthogonal perturbation close to I
        Q_pert = np.linalg.solve(np.eye(d) + skew, np.eye(d) - skew)
        Q_rot = Q_pert @ H8

        W_true = Q_rot @ V_canon
        W_true /= np.linalg.norm(W_true, axis=0, keepdims=True)
        return W_true, Q_rot

    def max_mutual_coherence(self) -> float:
        """Return max_{i != j} |w_i^T w_j| across the 24 ground-truth concepts."""
        gram = np.abs(self.W_true.T @ self.W_true)
        np.fill_diagonal(gram, 0.0)
        return float(np.max(gram))

    def sample(self, n_samples: int, seed: Optional[int] = None) -> ResidualDataset:
        """Generate sparse concept activations x, polysemantic residuals h, and behavioral targets y."""
        rng = np.random.default_rng(self.seed + 2026 if seed is None else seed)
        active_prob = 1.0 - self.sparsity
        active_mask = rng.random((n_samples, self.n_features)) < active_prob
        magnitudes = rng.uniform(0.45, 1.45, size=(n_samples, self.n_features))
        x_true = np.where(active_mask, magnitudes, 0.0)

        noise = rng.normal(0.0, self.noise_std, size=(n_samples, self.n_hidden))
        h = x_true @ self.W_true.T + noise

        y_behavior = np.zeros((n_samples, self.n_behaviors), dtype=np.float64)
        for g in range(self.n_behaviors):
            cols = self.concept_behavior_idx == g
            y_behavior[:, g] = np.sum(x_true[:, cols], axis=1)

        return ResidualDataset(x_true=x_true, h=h, y_behavior=y_behavior)

    def fit_readout_probe(
        self,
        dataset: ResidualDataset,
        ridge_lambda: float = 1e-2,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit a ridge-regularized linear probe mapping residual h -> 4 behavioral logits."""
        H = dataset.h
        Y = dataset.y_behavior
        n_samples, d = H.shape

        H_aug = np.hstack([H, np.ones((n_samples, 1), dtype=np.float64)])
        reg = np.eye(d + 1, dtype=np.float64) * ridge_lambda
        reg[-1, -1] = 0.0  # Do not penalize intercept

        theta = np.linalg.solve(H_aug.T @ H_aug + reg, H_aug.T @ Y)
        W_probe = theta[:-1, :].T  # (C, d)
        b_probe = theta[-1, :]  # (C,)

        y_pred = H @ W_probe.T + b_probe
        ss_res = np.sum((Y - y_pred) ** 2, axis=0)
        ss_tot = np.sum((Y - np.mean(Y, axis=0, keepdims=True)) ** 2, axis=0)
        r2 = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)

        self.readout_W = W_probe
        self.readout_b = b_probe
        self.readout_r2 = r2
        return W_probe, b_probe, r2
