"""Mechanistic Interpretability Evaluation Metrics & Causal Steering Suite."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .sae import BaseSparseAutoencoder


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def fraction_variance_explained(h: np.ndarray, h_hat: np.ndarray) -> float:
    """Compute Fraction of Variance Explained (FVE / R^2) in residual space."""
    mse = float(np.sum((h - h_hat) ** 2))
    mean_h = np.mean(h, axis=0, keepdims=True)
    total_var = float(np.sum((h - mean_h) ** 2))
    return float(1.0 - mse / max(total_var, 1e-12))


def l0_sparsity(z: np.ndarray, eps: float = 1e-8) -> float:
    """Compute mean number of active latents per sample (L0)."""
    return float(np.mean(np.sum(np.abs(z) > eps, axis=-1)))


def dead_latent_fraction(
    z: np.ndarray,
    eps: float = 1e-8,
    min_fire_rate: float = 1e-4,
) -> float:
    """Return fraction of latents whose firing rate falls below min_fire_rate."""
    fire_rates = np.mean(np.abs(z) > eps, axis=0)
    return float(np.mean(fire_rates < min_fire_rate))


def activation_shrinkage_ratio(h: np.ndarray, h_hat: np.ndarray) -> float:
    """Measure global RMS norm ratio ||h_hat||_F / ||h||_F (< 1 reflects L1 shrinkage bias)."""
    norm_true = float(np.linalg.norm(h))
    norm_hat = float(np.linalg.norm(h_hat))
    if norm_true < 1e-12:
        return 1.0
    return float(norm_hat / norm_true)


def match_dictionary_atoms(
    W_dec: np.ndarray,
    W_true: np.ndarray,
    signed: bool = False,
) -> Dict[str, object]:
    """Align learned SAE decoder atoms (d, n) to ground-truth directions W_true (d, m).

    Computes both greedy Mean Max Cosine Similarity (MMCS) and optimal 1-to-1
    Hungarian-matched MMCS using `scipy.optimize.linear_sum_assignment`.
    """
    W_dec_u = W_dec / np.maximum(np.linalg.norm(W_dec, axis=0, keepdims=True), 1e-12)
    W_true_u = W_true / np.maximum(np.linalg.norm(W_true, axis=0, keepdims=True), 1e-12)

    raw_cos = W_true_u.T @ W_dec_u  # (m, n)
    sim = np.maximum(raw_cos, 0.0) if signed else np.abs(raw_cos)

    greedy_max = np.max(sim, axis=1)
    mmcs = float(np.mean(greedy_max))

    row_ind, col_ind = linear_sum_assignment(-sim)
    hungarian_sims = sim[row_ind, col_ind]
    hungarian_mmcs = float(np.mean(hungarian_sims))
    hungarian_signs = np.sign(raw_cos[row_ind, col_ind])
    hungarian_signs = np.where(hungarian_signs == 0.0, 1.0, hungarian_signs)

    matched_pairs: List[Dict[str, object]] = []
    for r, c, s, sgn in zip(row_ind, col_ind, hungarian_sims, hungarian_signs):
        matched_pairs.append(
            {
                "concept_idx": int(r),
                "latent_idx": int(c),
                "cosine": float(s),
                "sign": float(sgn),
            }
        )

    return {
        "mmcs": mmcs,
        "hungarian_mmcs": hungarian_mmcs,
        "recovered_above_90": int(np.sum(hungarian_sims >= 0.90)),
        "recovered_above_95": int(np.sum(hungarian_sims >= 0.95)),
        "matched_pairs": matched_pairs,
        "cosine_matrix": sim,
    }


def mean_max_cosine_similarity(
    W_dec: np.ndarray,
    W_true: np.ndarray,
    use_hungarian: bool = True,
) -> float:
    """Return Mean Max Cosine Similarity (MMCS) between learned decoder and true features."""
    res = match_dictionary_atoms(W_dec, W_true, signed=False)
    return float(res["hungarian_mmcs"] if use_hungarian else res["mmcs"])


def monosemanticity_purity(
    activations: np.ndarray,
    x_true: np.ndarray,
    eps: float = 1e-8,
    min_fire_rate: float = 1e-4,
) -> Dict[str, object]:
    """Audit monosemanticity purity of neural units vs ground-truth concepts.

    For each active unit j, computes Pearson correlation r_{j,i} with every
    ground-truth concept i. Purity is the dominant concept's share of total
    explained squared correlation:
        purity_j = max_i(r_{j,i}^2) / sum_i(r_{j,i}^2) in [1/m, 1.0].

    A strictly monosemantic latent approaches 1.0; a polysemantic neuron spread
    across m concepts lies near 1/m - 0.25.
    """
    n_samples, n_units = activations.shape
    n_concepts = x_true.shape[1]

    a_center = activations - np.mean(activations, axis=0, keepdims=True)
    x_center = x_true - np.mean(x_true, axis=0, keepdims=True)

    a_std = np.sqrt(np.sum(a_center * a_center, axis=0))
    x_std = np.sqrt(np.sum(x_center * x_center, axis=0))

    cov = a_center.T @ x_center  # (n_units, n_concepts)
    denom = np.outer(np.maximum(a_std, 1e-12), np.maximum(x_std, 1e-12))
    corr = cov / denom
    corr = np.where(np.outer(a_std > 1e-9, x_std > 1e-9), corr, 0.0)

    r2 = corr * corr
    fire_rates = np.mean(np.abs(activations) > eps, axis=0)
    active_mask = (fire_rates >= min_fire_rate) & (a_std > 1e-9)

    per_unit: List[Dict[str, object]] = []
    active_purities: List[float] = []
    active_top_corrs: List[float] = []

    log_m = float(np.log(max(n_concepts, 2)))
    for j in range(n_units):
        row_r2 = r2[j]
        total_r2 = float(np.sum(row_r2))
        if not active_mask[j] or total_r2 < 1e-12:
            per_unit.append(
                {
                    "unit_idx": int(j),
                    "active": False,
                    "fire_rate": float(fire_rates[j]),
                    "purity": 0.0,
                    "top_concept_idx": -1,
                    "top_corr": 0.0,
                    "top_signed_corr": 0.0,
                    "selectivity_entropy": 0.0,
                }
            )
            continue

        top_i = int(np.argmax(row_r2))
        purity_j = float(row_r2[top_i] / total_r2)
        probs = row_r2 / total_r2
        ent = -float(np.sum(np.where(probs > 1e-12, probs * np.log(np.maximum(probs, 1e-12)), 0.0)))
        norm_spec = float(1.0 - ent / log_m)

        top_corr = float(abs(corr[j, top_i]))
        active_purities.append(purity_j)
        active_top_corrs.append(top_corr)
        per_unit.append(
            {
                "unit_idx": int(j),
                "active": True,
                "fire_rate": float(fire_rates[j]),
                "purity": purity_j,
                "top_concept_idx": top_i,
                "top_corr": top_corr,
                "top_signed_corr": float(corr[j, top_i]),
                "selectivity_entropy": norm_spec,
            }
        )

    return {
        "mean_purity": float(np.mean(active_purities)) if active_purities else 0.0,
        "median_purity": float(np.median(active_purities)) if active_purities else 0.0,
        "mean_top_corr": float(np.mean(active_top_corrs)) if active_top_corrs else 0.0,
        "n_active_units": int(len(active_purities)),
        "per_unit": per_unit,
        "corr_matrix": corr,
    }


def _evaluate_vector_steering(
    direction: np.ndarray,
    h_batch: np.ndarray,
    readout_W: np.ndarray,
    readout_b: Optional[np.ndarray],
    alpha: float,
    target_behavior_idx: Optional[int] = None,
) -> Dict[str, object]:
    """Apply linear activation steering h' = h + alpha * v and measure target vs bleed."""
    v = np.asarray(direction, dtype=np.float64).reshape(-1)
    v_norm = float(np.linalg.norm(v))
    if v_norm > 1e-12:
        v = v / v_norm

    b = np.zeros(readout_W.shape[0], dtype=np.float64) if readout_b is None else readout_b
    base_logits = h_batch @ readout_W.T + b
    h_steered = h_batch + float(alpha) * v[None, :]
    steered_logits = h_steered @ readout_W.T + b

    base_probs = _softmax(base_logits)
    steered_probs = _softmax(steered_logits)

    delta_logits = np.mean(steered_logits - base_logits, axis=0)
    delta_probs = np.mean(steered_probs - base_probs, axis=0)

    kl = np.sum(
        steered_probs
        * (np.log(np.maximum(steered_probs, 1e-12)) - np.log(np.maximum(base_probs, 1e-12))),
        axis=-1,
    )
    mean_kl = float(np.mean(kl))

    if target_behavior_idx is None:
        target_idx = int(np.argmax(np.abs(readout_W @ v)))
    else:
        target_idx = int(target_behavior_idx)

    target_shift = float(delta_logits[target_idx])
    off_mask = np.ones(readout_W.shape[0], dtype=bool)
    off_mask[target_idx] = False
    off_bleed_l2 = float(np.linalg.norm(delta_logits[off_mask]))
    selectivity = float(abs(target_shift) / (off_bleed_l2 + 1e-8))

    return {
        "alpha": float(alpha),
        "target_behavior_idx": target_idx,
        "baseline_logits": np.mean(base_logits, axis=0).tolist(),
        "steered_logits": np.mean(steered_logits, axis=0).tolist(),
        "delta_logits": delta_logits.tolist(),
        "baseline_probs": np.mean(base_probs, axis=0).tolist(),
        "steered_probs": np.mean(steered_probs, axis=0).tolist(),
        "delta_probs": delta_probs.tolist(),
        "target_shift": target_shift,
        "off_target_bleed_l2": off_bleed_l2,
        "selectivity_ratio": selectivity,
        "mean_kl_divergence": mean_kl,
    }


def causal_steering_intervention(
    sae: BaseSparseAutoencoder,
    h_batch: np.ndarray,
    readout_W: np.ndarray,
    latent_idx: int,
    alpha: float,
    readout_b: Optional[np.ndarray] = None,
    target_behavior_idx: Optional[int] = None,
    sign: float = 1.0,
) -> Dict[str, object]:
    """Steer residual stream along SAE decoder atom W_dec[:, latent_idx] * sign."""
    direction = float(sign) * sae.W_dec[:, int(latent_idx)]
    result = _evaluate_vector_steering(
        direction=direction,
        h_batch=h_batch,
        readout_W=readout_W,
        readout_b=readout_b,
        alpha=alpha,
        target_behavior_idx=target_behavior_idx,
    )
    result["latent_idx"] = int(latent_idx)
    result["mode"] = "sae_latent"
    return result


def raw_neuron_steering_intervention(
    h_batch: np.ndarray,
    readout_W: np.ndarray,
    neuron_idx: int,
    alpha: float,
    readout_b: Optional[np.ndarray] = None,
    target_behavior_idx: Optional[int] = None,
    sign: float = 1.0,
) -> Dict[str, object]:
    """Steer residual stream along raw coordinate basis vector e_{neuron_idx}."""
    d = h_batch.shape[1]
    e_vec = np.zeros(d, dtype=np.float64)
    e_vec[int(neuron_idx)] = float(sign)
    result = _evaluate_vector_steering(
        direction=e_vec,
        h_batch=h_batch,
        readout_W=readout_W,
        readout_b=readout_b,
        alpha=alpha,
        target_behavior_idx=target_behavior_idx,
    )
    result["neuron_idx"] = int(neuron_idx)
    result["mode"] = "raw_neuron"
    return result


def zero_ablation_intervention(
    sae: BaseSparseAutoencoder,
    h_batch: np.ndarray,
    readout_W: np.ndarray,
    latent_idx: int,
    readout_b: Optional[np.ndarray] = None,
    target_behavior_idx: Optional[int] = None,
) -> Dict[str, object]:
    """Zero-ablate SAE latent j on active samples while preserving reconstruction residual."""
    b = np.zeros(readout_W.shape[0], dtype=np.float64) if readout_b is None else readout_b
    z = sae.encode(h_batch)
    zj = z[:, int(latent_idx)]
    active = np.abs(zj) > 1e-6

    if not np.any(active):
        return {
            "latent_idx": int(latent_idx),
            "n_active_samples": 0,
            "target_behavior_idx": int(target_behavior_idx or 0),
            "delta_logits_active": [0.0] * readout_W.shape[0],
            "target_drop_active": 0.0,
            "off_target_shift_l2": 0.0,
        }

    h_act = h_batch[active]
    zj_act = zj[active]
    v = sae.W_dec[:, int(latent_idx)]

    # Residual-preserving zero ablation: remove only z_j * W_dec[:, j]
    h_abl = h_act - zj_act[:, None] * v[None, :]

    base_logits = h_act @ readout_W.T + b
    abl_logits = h_abl @ readout_W.T + b
    delta = np.mean(abl_logits - base_logits, axis=0)

    if target_behavior_idx is None:
        target_idx = int(np.argmax(np.abs(delta)))
    else:
        target_idx = int(target_behavior_idx)

    off_mask = np.ones(readout_W.shape[0], dtype=bool)
    off_mask[target_idx] = False

    return {
        "latent_idx": int(latent_idx),
        "n_active_samples": int(np.sum(active)),
        "target_behavior_idx": target_idx,
        "delta_logits_active": delta.tolist(),
        "target_drop_active": float(delta[target_idx]),
        "off_target_shift_l2": float(np.linalg.norm(delta[off_mask])),
    }
