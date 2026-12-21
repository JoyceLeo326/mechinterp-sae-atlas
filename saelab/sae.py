"""Sparse Autoencoder Architectures in Pure NumPy.

Implements three analytically trained Sparse Autoencoder (SAE) architectures
with strict column unit-norm decoder constraints (||W_dec[:, j]||_2 = 1 after
every Adam step), tangent decoder gradient projection, and Anthropic-style
dead-latent resampling:

1. L1SparseAutoencoder: Standard ReLU SAE with L1 latent sparsity penalty.
2. TopKSparseAutoencoder: Hard k-sparse TopK bottleneck (exact L0 == k, zero shrinkage bias).
3. JumpReLUSparseAutoencoder: DeepMind-style JumpReLU (a * 1[a > theta]) with
   learnable per-latent thresholds trained via smooth Gaussian-kernel STE.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .superposition import AdamOptimizer


class BaseSparseAutoencoder(ABC):
    """Base class for Sparse Autoencoders with unit-norm decoder columns."""

    arch_name: str = "BaseSAE"

    def __init__(self, d_in: int, n_latents: int, seed: int = 42) -> None:
        self.d_in = int(d_in)
        self.n_latents = int(n_latents)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        W_dec = rng.normal(0.0, 1.0, size=(self.d_in, self.n_latents))
        W_dec /= np.maximum(np.linalg.norm(W_dec, axis=0, keepdims=True), 1e-12)

        self.W_dec: np.ndarray = W_dec
        self.W_enc: np.ndarray = W_dec.copy()
        self.b_enc: np.ndarray = np.zeros(self.n_latents, dtype=np.float64)
        self.b_dec: np.ndarray = np.zeros(self.d_in, dtype=np.float64)

    def normalize_decoder(self) -> None:
        """Project every decoder column onto the unit sphere ||W_dec[:, j]||_2 = 1."""
        norms = np.linalg.norm(self.W_dec, axis=0, keepdims=True)
        zero_cols = norms[0] < 1e-12
        if np.any(zero_cols):
            rng = np.random.default_rng(self.seed + 777)
            self.W_dec[:, zero_cols] = rng.normal(
                0.0, 1.0, size=(self.d_in, int(np.sum(zero_cols)))
            )
            norms = np.linalg.norm(self.W_dec, axis=0, keepdims=True)
        self.W_dec /= norms

    def remove_parallel_decoder_grad(self, grad_W_dec: np.ndarray) -> np.ndarray:
        """Project decoder gradient onto the tangent space of the unit-norm sphere."""
        parallel = np.sum(grad_W_dec * self.W_dec, axis=0, keepdims=True)
        return grad_W_dec - parallel * self.W_dec

    def params_dict(self) -> Dict[str, np.ndarray]:
        """Return mapping of learnable parameter names to NumPy arrays."""
        return {
            "W_enc": self.W_enc,
            "b_enc": self.b_enc,
            "W_dec": self.W_dec,
            "b_dec": self.b_dec,
        }

    def pre_activations(self, h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute centered input h_bar = h - b_dec and encoder pre-activations a."""
        h_bar = h - self.b_dec
        a = h_bar @ self.W_enc + self.b_enc
        return h_bar, a

    @abstractmethod
    def encode_with_cache(self, h: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Encode inputs h -> latent codes z plus cache needed for backward pass."""

    def encode(self, h: np.ndarray) -> np.ndarray:
        """Encode residual stream activations h into sparse latent codes z."""
        z, _ = self.encode_with_cache(h)
        return z

    def decode(self, z: np.ndarray) -> np.ndarray:
        """Decode sparse latent codes z back to residual stream space."""
        return z @ self.W_dec.T + self.b_dec

    def forward(self, h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run full autoencoder pass returning (h_hat, z)."""
        z = self.encode(h)
        h_hat = self.decode(z)
        return h_hat, z

    @abstractmethod
    def loss_and_grads(
        self, h: np.ndarray
    ) -> Tuple[float, Dict[str, float], Dict[str, np.ndarray], np.ndarray]:
        """Compute (total_loss, loss_components, raw_analytical_grads, z)."""

    def _on_resample_dead(self, dead_idx: np.ndarray, opt: AdamOptimizer) -> None:
        """Hook for subclasses to reset extra per-latent parameters on resampling."""
        _ = (dead_idx, opt)

    def _post_step_constraints(self) -> None:
        """Hook for subclasses to enforce parameter constraints after Adam step."""
        self.normalize_decoder()

    def resample_dead_latents(
        self,
        h_pool: np.ndarray,
        dead_idx: np.ndarray,
        opt: AdamOptimizer,
        rng: np.random.Generator,
    ) -> int:
        """Re-initialize dead latents toward high-reconstruction-error inputs."""
        if len(dead_idx) == 0:
            return 0

        h_hat, _ = self.forward(h_pool)
        sq_err = np.sum((h_pool - h_hat) ** 2, axis=-1)
        probs = sq_err + 1e-8
        probs /= np.sum(probs)

        chosen = rng.choice(h_pool.shape[0], size=len(dead_idx), replace=True, p=probs)
        dirs = h_pool[chosen] - self.b_dec
        dir_norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        bad = dir_norms[:, 0] < 1e-10
        if np.any(bad):
            dirs[bad] = rng.normal(0.0, 1.0, size=(int(np.sum(bad)), self.d_in))
            dir_norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        dirs /= dir_norms  # (n_dead, d_in)

        alive_mask = np.ones(self.n_latents, dtype=bool)
        alive_mask[dead_idx] = False
        if np.any(alive_mask):
            mean_enc_norm = float(
                np.mean(np.linalg.norm(self.W_enc[:, alive_mask], axis=0))
            )
        else:
            mean_enc_norm = 1.0

        self.W_dec[:, dead_idx] = dirs.T
        self.W_enc[:, dead_idx] = 0.25 * max(mean_enc_norm, 0.5) * dirs.T
        self.b_enc[dead_idx] = 0.0
        self.normalize_decoder()

        opt.reset_indices("W_dec", dead_idx, axis=1)
        opt.reset_indices("W_enc", dead_idx, axis=1)
        opt.reset_indices("b_enc", dead_idx, axis=0)
        self._on_resample_dead(dead_idx, opt)
        return int(len(dead_idx))

    def _set_sparsity_scale(self, scale: float) -> None:
        """Optionally scale sparsity regularization coefficient during warmup."""
        _ = scale

    def fit(
        self,
        h_train: np.ndarray,
        steps: int = 1000,
        batch_size: int = 256,
        lr: float = 4e-3,
        resample_steps: Iterable[int] = (250, 550),
        seed: Optional[int] = None,
        init_b_dec_to_mean: bool = False,
        sparsity_warmup_frac: float = 0.20,
        dead_fire_rate_threshold: float = 1e-3,
    ) -> Dict[str, object]:
        """Train the SAE via mini-batch Adam, unit-norm projection, and dead resampling."""
        rng = np.random.default_rng(self.seed + 5000 if seed is None else seed)
        n_samples = h_train.shape[0]
        if init_b_dec_to_mean:
            self.b_dec = np.mean(h_train, axis=0).astype(np.float64)

        self.normalize_decoder()
        opt = AdamOptimizer(lr=lr)
        resample_set = set(int(s) for s in resample_steps)
        warmup_steps = max(1, int(steps * sparsity_warmup_frac))

        fire_counts = np.zeros(self.n_latents, dtype=np.int64)
        samples_since_resample = 0
        loss_history: List[float] = []
        rec_history: List[float] = []
        l0_history: List[float] = []
        resampled_log: Dict[int, int] = {}

        try:
            for step in range(1, steps + 1):
                warmup_scale = min(1.0, step / warmup_steps) if sparsity_warmup_frac > 0 else 1.0
                self._set_sparsity_scale(warmup_scale)

                idx = rng.integers(0, n_samples, size=min(batch_size, n_samples))
                h_batch = h_train[idx]

                total_loss, comps, grads, z = self.loss_and_grads(h_batch)
                fire_counts += np.sum(np.abs(z) > 1e-8, axis=0)
                samples_since_resample += h_batch.shape[0]

                # Tangent projection on decoder gradient before Adam update
                grads["W_dec"] = self.remove_parallel_decoder_grad(grads["W_dec"])

                cosine = 0.5 * (1.0 + np.cos(np.pi * step / steps))
                lr_t = lr * (0.08 + 0.92 * cosine)
                opt.step(self.params_dict(), grads, lr=lr_t)
                self._post_step_constraints()

                if step in resample_set and samples_since_resample > 0:
                    rates = fire_counts / float(samples_since_resample)
                    dead_idx = np.where(rates < dead_fire_rate_threshold)[0]
                    if len(dead_idx) > 0:
                        pool_idx = rng.integers(0, n_samples, size=min(1024, n_samples))
                        n_res = self.resample_dead_latents(
                            h_train[pool_idx], dead_idx, opt, rng
                        )
                        resampled_log[step] = n_res
                    fire_counts.fill(0)
                    samples_since_resample = 0

                if step == 1 or step % 50 == 0 or step == steps:
                    loss_history.append(round(total_loss, 6))
                    rec_history.append(round(comps["rec_loss"], 6))
                    l0_history.append(
                        round(float(np.mean(np.sum(np.abs(z) > 1e-8, axis=-1))), 4)
                    )
        finally:
            self._set_sparsity_scale(1.0)

        return {
            "arch": self.arch_name,
            "steps": steps,
            "loss_history": loss_history,
            "rec_history": rec_history,
            "l0_history": l0_history,
            "resampled_log": resampled_log,
        }


class L1SparseAutoencoder(BaseSparseAutoencoder):
    """Standard ReLU Sparse Autoencoder with L1 penalty: L = ||h - h_hat||^2 + lambda ||z||_1."""

    arch_name = "L1-SAE"

    def __init__(
        self,
        d_in: int,
        n_latents: int,
        l1_coeff: float = 0.1,
        seed: int = 42,
    ) -> None:
        super().__init__(d_in=d_in, n_latents=n_latents, seed=seed)
        self.l1_coeff = float(l1_coeff)
        self._sparsity_scale: float = 1.0

    def _set_sparsity_scale(self, scale: float) -> None:
        self._sparsity_scale = float(scale)

    def encode_with_cache(self, h: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        h_bar, a = self.pre_activations(h)
        mask = a > 0.0
        z = np.where(mask, a, 0.0)
        return z, {"h_bar": h_bar, "a": a, "mask": mask}

    def loss_and_grads(
        self, h: np.ndarray
    ) -> Tuple[float, Dict[str, float], Dict[str, np.ndarray], np.ndarray]:
        batch_size = h.shape[0]
        z, cache = self.encode_with_cache(h)
        h_hat = self.decode(z)

        eff_l1 = self.l1_coeff * self._sparsity_scale
        resid = h_hat - h
        rec_loss = float(np.mean(np.sum(resid * resid, axis=-1)))
        l1_loss = float(np.mean(np.sum(z, axis=-1)))
        total_loss = rec_loss + eff_l1 * l1_loss

        g_h_hat = (2.0 / batch_size) * resid
        grad_W_dec = g_h_hat.T @ z
        grad_b_dec_dec = np.sum(g_h_hat, axis=0)

        g_z = g_h_hat @ self.W_dec + (eff_l1 / batch_size)
        g_a = g_z * cache["mask"]

        grad_W_enc = cache["h_bar"].T @ g_a
        grad_b_enc = np.sum(g_a, axis=0)
        grad_b_dec_enc = -np.sum(g_a @ self.W_enc.T, axis=0)
        grad_b_dec = grad_b_dec_dec + grad_b_dec_enc

        grads = {
            "W_enc": grad_W_enc,
            "b_enc": grad_b_enc,
            "W_dec": grad_W_dec,
            "b_dec": grad_b_dec,
        }
        comps = {
            "rec_loss": rec_loss,
            "sparsity_loss": l1_loss,
            "total_loss": total_loss,
        }
        return total_loss, comps, grads, z


class TopKSparseAutoencoder(BaseSparseAutoencoder):
    """Hard k-sparse TopK SAE enforcing exact L0 == k with zero L1 shrinkage bias."""

    arch_name = "TopK-SAE"

    def __init__(
        self,
        d_in: int,
        n_latents: int,
        k: int = 4,
        seed: int = 42,
    ) -> None:
        if not (1 <= k <= n_latents):
            raise ValueError(f"k must satisfy 1 <= k <= n_latents ({n_latents}), got {k}.")
        super().__init__(d_in=d_in, n_latents=n_latents, seed=seed)
        self.k = int(k)

    def encode_with_cache(self, h: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        h_bar, a = self.pre_activations(h)
        batch_size = a.shape[0]
        top_idx = np.argsort(-a, axis=-1, kind="stable")[:, : self.k]
        mask = np.zeros_like(a, dtype=bool)
        row_idx = np.arange(batch_size)[:, None]
        mask[row_idx, top_idx] = True
        z = np.where(mask, a, 0.0)
        return z, {"h_bar": h_bar, "a": a, "mask": mask}

    def loss_and_grads(
        self, h: np.ndarray
    ) -> Tuple[float, Dict[str, float], Dict[str, np.ndarray], np.ndarray]:
        batch_size = h.shape[0]
        z, cache = self.encode_with_cache(h)
        h_hat = self.decode(z)

        resid = h_hat - h
        rec_loss = float(np.mean(np.sum(resid * resid, axis=-1)))
        total_loss = rec_loss

        g_h_hat = (2.0 / batch_size) * resid
        grad_W_dec = g_h_hat.T @ z
        grad_b_dec_dec = np.sum(g_h_hat, axis=0)

        g_z = g_h_hat @ self.W_dec
        g_a = g_z * cache["mask"]

        grad_W_enc = cache["h_bar"].T @ g_a
        grad_b_enc = np.sum(g_a, axis=0)
        grad_b_dec_enc = -np.sum(g_a @ self.W_enc.T, axis=0)
        grad_b_dec = grad_b_dec_dec + grad_b_dec_enc

        grads = {
            "W_enc": grad_W_enc,
            "b_enc": grad_b_enc,
            "W_dec": grad_W_dec,
            "b_dec": grad_b_dec,
        }
        comps = {
            "rec_loss": rec_loss,
            "sparsity_loss": float(self.k),
            "total_loss": total_loss,
        }
        return total_loss, comps, grads, z


class JumpReLUSparseAutoencoder(BaseSparseAutoencoder):
    """DeepMind-style JumpReLU SAE: z = a * 1[a > theta] with Gaussian-kernel STE.

    Each latent j learns a positive threshold theta_j = exp(log_threshold_j).
    Both the threshold jump discontinuity and the L0 sparsity penalty are
    differentiated via a smooth Gaussian kernel K_eps(a - theta) straight-through
    pseudo-derivative (Rajamanoharan et al., 2024).
    """

    arch_name = "JumpReLU-SAE"

    def __init__(
        self,
        d_in: int,
        n_latents: int,
        l0_coeff: float = 0.03,
        bandwidth: float = 0.08,
        init_threshold: float = 0.15,
        min_threshold: float = 1e-3,
        seed: int = 42,
    ) -> None:
        super().__init__(d_in=d_in, n_latents=n_latents, seed=seed)
        self.l0_coeff = float(l0_coeff)
        self._sparsity_scale: float = 1.0
        self.bandwidth = float(bandwidth)
        self.init_threshold = float(init_threshold)
        self.min_threshold = float(min_threshold)
        self.log_threshold: np.ndarray = np.full(
            self.n_latents, np.log(self.init_threshold), dtype=np.float64
        )

    def _set_sparsity_scale(self, scale: float) -> None:
        self._sparsity_scale = float(scale)

    @property
    def threshold(self) -> np.ndarray:
        """Return strictly positive per-latent threshold vector theta."""
        return np.exp(self.log_threshold)

    def params_dict(self) -> Dict[str, np.ndarray]:
        params = super().params_dict()
        params["log_threshold"] = self.log_threshold
        return params

    def _on_resample_dead(self, dead_idx: np.ndarray, opt: AdamOptimizer) -> None:
        self.log_threshold[dead_idx] = np.log(self.init_threshold)
        opt.reset_indices("log_threshold", dead_idx, axis=0)

    def _post_step_constraints(self) -> None:
        super()._post_step_constraints()
        np.clip(
            self.log_threshold,
            np.log(self.min_threshold),
            np.log(5.0),
            out=self.log_threshold,
        )

    def encode_with_cache(self, h: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        h_bar, a = self.pre_activations(h)
        theta = self.threshold
        mask = a > theta
        z = np.where(mask, a, 0.0)
        return z, {"h_bar": h_bar, "a": a, "theta": theta, "mask": mask}

    def _gaussian_kernel(self, diff: np.ndarray) -> np.ndarray:
        """Smooth Gaussian kernel K_eps(u) = (1 / (eps * sqrt(2*pi))) * exp(-u^2 / (2*eps^2))."""
        eps = self.bandwidth
        return (1.0 / (eps * np.sqrt(2.0 * np.pi))) * np.exp(
            -0.5 * (diff / eps) ** 2
        )

    def loss_and_grads(
        self, h: np.ndarray
    ) -> Tuple[float, Dict[str, float], Dict[str, np.ndarray], np.ndarray]:
        batch_size = h.shape[0]
        z, cache = self.encode_with_cache(h)
        h_hat = self.decode(z)

        eff_l0 = self.l0_coeff * self._sparsity_scale
        resid = h_hat - h
        rec_loss = float(np.mean(np.sum(resid * resid, axis=-1)))
        l0_loss = float(np.mean(np.sum(cache["mask"], axis=-1)))
        total_loss = rec_loss + eff_l0 * l0_loss

        g_h_hat = (2.0 / batch_size) * resid
        grad_W_dec = g_h_hat.T @ z
        grad_b_dec_dec = np.sum(g_h_hat, axis=0)

        g_z_rec = g_h_hat @ self.W_dec
        theta = cache["theta"]
        kernel = self._gaussian_kernel(cache["a"] - theta)

        # Straight-through pseudo-derivatives (Rajamanoharan et al., 2024):
        # d(JumpReLU)/da = 1[a > theta]; d(H)/da ~= +K_eps(a - theta)
        g_a = g_z_rec * cache["mask"] + (eff_l0 / batch_size) * kernel
        # d(JumpReLU)/dtheta ~= -theta * K_eps(a - theta); d(H)/dtheta ~= -K_eps(a - theta)
        g_theta = np.sum(
            (-g_z_rec * theta - (eff_l0 / batch_size)) * kernel, axis=0
        )
        grad_log_threshold = g_theta * theta

        grad_W_enc = cache["h_bar"].T @ g_a
        grad_b_enc = np.sum(g_a, axis=0)
        grad_b_dec_enc = -np.sum(g_a @ self.W_enc.T, axis=0)
        grad_b_dec = grad_b_dec_dec + grad_b_dec_enc

        grads = {
            "W_enc": grad_W_enc,
            "b_enc": grad_b_enc,
            "W_dec": grad_W_dec,
            "b_dec": grad_b_dec,
            "log_threshold": grad_log_threshold,
        }
        comps = {
            "rec_loss": rec_loss,
            "sparsity_loss": l0_loss,
            "total_loss": total_loss,
        }
        return total_loss, comps, grads, z

    def fit(
        self,
        h_train: np.ndarray,
        steps: int = 1000,
        batch_size: int = 256,
        lr: float = 5e-3,
        resample_steps: Iterable[int] = (450, 1000, 1500),
        seed: Optional[int] = None,
        init_b_dec_to_mean: bool = False,
        sparsity_warmup_frac: float = 0.20,
        dead_fire_rate_threshold: float = 1e-3,
        l1_prealign_frac: float = 0.38,
        l1_prealign_coeff: float = 1.05,
    ) -> Dict[str, object]:
        """Train JumpReLU-SAE with optional L1 dictionary pre-alignment + pure L0 STE phase.

        When `l1_prealign_frac > 0`, the initial fraction of steps warms up encoder/decoder
        directions with a smooth ReLU+L1 surrogate to escape the flat-L0 dense-basis plateau,
        then resets Adam and trains purely with exact JumpReLU thresholds and Gaussian-kernel
        L0 straight-through gradients to eliminate L1 activation shrinkage bias.
        """
        if l1_prealign_frac <= 0.0:
            return super().fit(
                h_train=h_train,
                steps=steps,
                batch_size=batch_size,
                lr=lr,
                resample_steps=resample_steps,
                seed=seed,
                init_b_dec_to_mean=init_b_dec_to_mean,
                sparsity_warmup_frac=sparsity_warmup_frac,
                dead_fire_rate_threshold=dead_fire_rate_threshold,
            )

        rng = np.random.default_rng(self.seed + 5000 if seed is None else seed)
        n_samples = h_train.shape[0]
        if init_b_dec_to_mean:
            self.b_dec = np.mean(h_train, axis=0).astype(np.float64)

        self.normalize_decoder()
        p1_steps = max(1, int(steps * l1_prealign_frac))
        p2_steps = max(1, steps - p1_steps)
        p2_warmup = max(1, int(p2_steps * sparsity_warmup_frac))

        opt = AdamOptimizer(lr=lr)
        resample_set = set(int(s) for s in resample_steps)
        fire_counts = np.zeros(self.n_latents, dtype=np.int64)
        samples_since_resample = 0
        loss_history: List[float] = []
        rec_history: List[float] = []
        l0_history: List[float] = []
        resampled_log: Dict[int, int] = {}

        try:
            for step in range(1, steps + 1):
                idx = rng.integers(0, n_samples, size=min(batch_size, n_samples))
                h_batch = h_train[idx]
                bsz = h_batch.shape[0]

                if step <= p1_steps:
                    # Stage 1: smooth ReLU + L1 pre-alignment to discover superposed rays
                    h_bar, a = self.pre_activations(h_batch)
                    mask = a > 0.0
                    z = np.where(mask, a, 0.0)
                    h_hat = self.decode(z)
                    resid = h_hat - h_batch
                    rec_loss = float(np.mean(np.sum(resid * resid, axis=-1)))
                    eff_l1 = l1_prealign_coeff * min(1.0, step / max(1, int(p1_steps * 0.25)))
                    l1_val = float(np.mean(np.sum(z, axis=-1)))
                    total_loss = rec_loss + eff_l1 * l1_val

                    g_h = (2.0 / bsz) * resid
                    g_W_dec = self.remove_parallel_decoder_grad(g_h.T @ z)
                    g_z = g_h @ self.W_dec + (eff_l1 / bsz)
                    g_a = g_z * mask
                    grads = {
                        "W_enc": h_bar.T @ g_a,
                        "b_enc": np.sum(g_a, axis=0),
                        "W_dec": g_W_dec,
                        "b_dec": np.sum(g_h, axis=0) - np.sum(g_a @ self.W_enc.T, axis=0),
                    }
                    opt.step(self.params_dict(), grads, lr=lr)
                    self.normalize_decoder()
                    comps = {"rec_loss": rec_loss}

                    if step == p1_steps:
                        # Transition to pure JumpReLU L0 STE phase
                        opt = AdamOptimizer(lr=lr * 0.75)
                        self.log_threshold[:] = np.log(max(self.init_threshold, 0.18))
                        fire_counts.fill(0)
                        samples_since_resample = 0
                else:
                    # Stage 2: pure JumpReLU with learnable thresholds & Gaussian-kernel STE
                    s2 = step - p1_steps
                    self._set_sparsity_scale(min(1.0, s2 / p2_warmup))
                    total_loss, comps, grads, z = self.loss_and_grads(h_batch)
                    grads["W_dec"] = self.remove_parallel_decoder_grad(grads["W_dec"])

                    cosine = 0.5 * (1.0 + np.cos(np.pi * s2 / p2_steps))
                    lr_t = (lr * 0.75) * (0.08 + 0.92 * cosine)
                    opt.step(self.params_dict(), grads, lr=lr_t)
                    self._post_step_constraints()

                fire_counts += np.sum(np.abs(z) > 1e-8, axis=0)
                samples_since_resample += bsz

                if step in resample_set and step < p1_steps and samples_since_resample > 0:
                    rates = fire_counts / float(samples_since_resample)
                    dead_idx = np.where(rates < dead_fire_rate_threshold)[0]
                    if len(dead_idx) > 0:
                        pool_idx = rng.integers(0, n_samples, size=min(1024, n_samples))
                        n_res = self.resample_dead_latents(
                            h_train[pool_idx], dead_idx, opt, rng
                        )
                        resampled_log[step] = n_res
                    fire_counts.fill(0)
                    samples_since_resample = 0

                if step == 1 or step % 50 == 0 or step == steps:
                    loss_history.append(round(total_loss, 6))
                    rec_history.append(round(comps["rec_loss"], 6))
                    l0_history.append(
                        round(float(np.mean(np.sum(np.abs(z) > 1e-8, axis=-1))), 4)
                    )
        finally:
            self._set_sparsity_scale(1.0)

        return {
            "arch": self.arch_name,
            "steps": steps,
            "loss_history": loss_history,
            "rec_history": rec_history,
            "l0_history": l0_history,
            "resampled_log": resampled_log,
        }


def numerical_gradient_check(
    sae: BaseSparseAutoencoder,
    h: np.ndarray,
    eps: float = 1e-6,
    tol: float = 1e-5,
    params_to_check: Optional[Iterable[str]] = None,
) -> Dict[str, object]:
    """Verify exact analytical encoder/decoder gradients against central finite differences.

    For smooth piecewise-differentiable SAEs (L1-SAE and TopK-SAE), verifies all
    parameters (W_enc, b_enc, W_dec, b_dec) on the full objective.
    For JumpReLU-SAE, verifies the exact reconstruction gradients away from the
    step discontinuity (setting l0_coeff=0 temporarily so the Heaviside STE
    pseudo-derivative is isolated cleanly) and verifies the Gaussian-kernel
    L0 surrogate derivative against the exact Gaussian CDF.
    """
    from scipy.special import erf

    params = sae.params_dict()
    if params_to_check is None:
        if isinstance(sae, JumpReLUSparseAutoencoder):
            check_names = ["W_enc", "b_enc", "W_dec", "b_dec"]
        else:
            check_names = list(params.keys())
    else:
        check_names = list(params_to_check)

    saved_l0_coeff: Optional[float] = None
    if isinstance(sae, JumpReLUSparseAutoencoder):
        saved_l0_coeff = sae.l0_coeff
        sae.l0_coeff = 0.0

    try:
        _, _, analytical_grads, _ = sae.loss_and_grads(h)
        per_param: Dict[str, Dict[str, float]] = {}
        max_abs_err = 0.0
        max_rel_err = 0.0

        for name in check_names:
            arr = params[name]
            ana = analytical_grads[name]
            num = np.zeros_like(arr)

            it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = float(arr[idx])

                arr[idx] = orig + eps
                loss_plus, _, _, _ = sae.loss_and_grads(h)

                arr[idx] = orig - eps
                loss_minus, _, _, _ = sae.loss_and_grads(h)

                arr[idx] = orig
                num[idx] = (loss_plus - loss_minus) / (2.0 * eps)
                it.iternext()

            abs_err = float(np.max(np.abs(ana - num)))
            denom = np.maximum(np.abs(ana) + np.abs(num), 1e-8)
            rel_err = float(np.max(np.abs(ana - num) / denom))
            per_param[name] = {"max_abs_err": abs_err, "max_rel_err": rel_err}
            max_abs_err = max(max_abs_err, abs_err)
            max_rel_err = max(max_rel_err, rel_err)

        # Additionally check JumpReLU Gaussian kernel STE matches d/d(log_theta) of smooth CDF L0
        if isinstance(sae, JumpReLUSparseAutoencoder) and saved_l0_coeff is not None:
            sae.l0_coeff = saved_l0_coeff
            _, a = sae.pre_activations(h)
            theta = sae.threshold
            kernel = sae._gaussian_kernel(a - theta)
            ana_ste = -np.mean(kernel, axis=0) * theta

            def smooth_l0(log_th: np.ndarray) -> float:
                th = np.exp(log_th)
                cdf = 0.5 * (1.0 + erf((a - th) / (sae.bandwidth * np.sqrt(2.0))))
                return float(np.mean(np.sum(cdf, axis=-1)))

            num_ste = np.zeros_like(sae.log_threshold)
            for j in range(sae.n_latents):
                orig = float(sae.log_threshold[j])
                sae.log_threshold[j] = orig + eps
                lp = smooth_l0(sae.log_threshold)
                sae.log_threshold[j] = orig - eps
                lm = smooth_l0(sae.log_threshold)
                sae.log_threshold[j] = orig
                num_ste[j] = (lp - lm) / (2.0 * eps)

            ste_abs = float(np.max(np.abs(ana_ste - num_ste)))
            ste_rel = float(
                np.max(np.abs(ana_ste - num_ste) / np.maximum(np.abs(ana_ste) + np.abs(num_ste), 1e-8))
            )
            per_param["log_threshold_ste_cdf"] = {
                "max_abs_err": ste_abs,
                "max_rel_err": ste_rel,
            }
            max_abs_err = max(max_abs_err, ste_abs)
            max_rel_err = max(max_rel_err, ste_rel)
    finally:
        if isinstance(sae, JumpReLUSparseAutoencoder) and saved_l0_coeff is not None:
            sae.l0_coeff = saved_l0_coeff

    return {
        "arch": sae.arch_name,
        "passed": bool(max_abs_err < tol and max_rel_err < tol),
        "tolerance": float(tol),
        "max_abs_err": float(max_abs_err),
        "max_rel_err": float(max_rel_err),
        "per_param": per_param,
    }
