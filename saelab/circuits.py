"""2-Layer Causal Feature Circuit Attribution, Path Patching & Dictionary-Width Splitting.

Implements:
1. TwoLayerPolysemanticNet: Analytical NumPy 2-layer residual MLP trained on the
   24-concept -> 8D polysemantic residual stream with 4 behavioral output logits.
2. Exact Jacobian-based Layer-1 SAE -> Layer-2 SAE -> Output Behavior causal
   attribution graphs and mean-ablation causal path patching faithfulness curves.
3. Dictionary-Width Feature Splitting & Absorption Sweep across n in {16, 24, 36, 48, 72}.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .metrics import (
    activation_shrinkage_ratio,
    dead_latent_fraction,
    fraction_variance_explained,
    l0_sparsity,
    match_dictionary_atoms,
    monosemanticity_purity,
)
from .sae import BaseSparseAutoencoder, TopKSparseAutoencoder
from .superposition import AdamOptimizer, PolysemanticResidualSimulator, ResidualDataset


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _mean_kl(p_approx: np.ndarray, p_true: np.ndarray) -> float:
    """Compute mean KL(p_true || p_approx) in nats."""
    p_t = np.maximum(p_true, 1e-12)
    p_a = np.maximum(p_approx, 1e-12)
    return float(np.mean(np.sum(p_t * (np.log(p_t) - np.log(p_a)), axis=-1)))


class TwoLayerPolysemanticNet:
    """2-layer residual MLP: h_1 (8) -> h_2 = h_1 + ReLU(h_1 W1 + b1) W2 + b2 -> logits (4).

    Trained with exact analytical gradients + Adam to predict nonlinearly
    sharpened behavioral logits from the 8D polysemantic residual stream.
    """

    def __init__(
        self,
        d_in: int = 8,
        d_mlp: int = 16,
        n_outputs: int = 4,
        seed: int = 42,
    ) -> None:
        self.d_in = int(d_in)
        self.d_mlp = int(d_mlp)
        self.n_outputs = int(n_outputs)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        self.W1: np.ndarray = rng.normal(
            0.0, np.sqrt(2.0 / self.d_in), size=(self.d_in, self.d_mlp)
        )
        self.b1: np.ndarray = np.zeros(self.d_mlp, dtype=np.float64)
        self.W2: np.ndarray = rng.normal(
            0.0, 0.35 / np.sqrt(self.d_mlp), size=(self.d_mlp, self.d_in)
        )
        self.b2: np.ndarray = np.zeros(self.d_in, dtype=np.float64)
        self.W_out: np.ndarray = rng.normal(
            0.0, 1.0 / np.sqrt(self.d_in), size=(self.n_outputs, self.d_in)
        )
        self.b_out: np.ndarray = np.zeros(self.n_outputs, dtype=np.float64)

    def params_dict(self) -> Dict[str, np.ndarray]:
        return {
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
            "W_out": self.W_out,
            "b_out": self.b_out,
        }

    def forward_with_cache(self, h1: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Run forward pass returning (logits, cache) including Layer-2 residual h2."""
        pre_mlp = h1 @ self.W1 + self.b1  # (B, d_mlp)
        gate = pre_mlp > 0.0
        mlp_act = np.where(gate, pre_mlp, 0.0)
        h2 = h1 + mlp_act @ self.W2 + self.b2  # (B, d_in)
        logits = h2 @ self.W_out.T + self.b_out  # (B, n_outputs)
        return logits, {
            "h1": h1,
            "pre_mlp": pre_mlp,
            "gate": gate,
            "mlp_act": mlp_act,
            "h2": h2,
            "logits": logits,
        }

    def forward(self, h1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (logits, h2) for input residual stream activations h1."""
        logits, cache = self.forward_with_cache(h1)
        return logits, cache["h2"]

    def local_jacobian_l2_wrt_l1(self, h1: np.ndarray) -> np.ndarray:
        """Return exact per-sample Jacobian J[n] = d(h2[n])/d(h1[n]) of shape (B, d, d).

        For h2 = h1 + ReLU(h1 W1 + b1) W2 + b2, on each sample's active ReLU piece:
            dh2/dh1 = I_d + W2^T diag(gate_n) W1^T.
        """
        _, cache = self.forward_with_cache(h1)
        gate = cache["gate"].astype(np.float64)  # (B, d_mlp)
        # J[n, o, i] = delta_{oi} + sum_k W2[k, o] * gate[n, k] * W1[i, k]
        eye = np.eye(self.d_in, dtype=np.float64)[None, :, :]
        mlp_jac = np.einsum("ko,nk,ik->noi", self.W2, gate, self.W1)
        return eye + mlp_jac

    def loss_and_grads(
        self, h1: np.ndarray, y_target: np.ndarray, weight_decay: float = 1e-4
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """Compute MSE loss + L2 weight decay and exact analytical gradients."""
        batch_size = h1.shape[0]
        logits, cache = self.forward_with_cache(h1)
        diff = logits - y_target
        mse = float(np.mean(np.sum(diff * diff, axis=-1)))
        reg = 0.5 * weight_decay * (
            float(np.sum(self.W1 * self.W1))
            + float(np.sum(self.W2 * self.W2))
            + float(np.sum(self.W_out * self.W_out))
        )
        loss = mse + reg

        g_logits = (2.0 / batch_size) * diff  # (B, C)
        grad_W_out = g_logits.T @ cache["h2"] + weight_decay * self.W_out
        grad_b_out = np.sum(g_logits, axis=0)

        g_h2 = g_logits @ self.W_out  # (B, d)
        grad_W2 = cache["mlp_act"].T @ g_h2 + weight_decay * self.W2
        grad_b2 = np.sum(g_h2, axis=0)

        g_mlp = g_h2 @ self.W2.T
        g_pre = g_mlp * cache["gate"]
        grad_W1 = h1.T @ g_pre + weight_decay * self.W1
        grad_b1 = np.sum(g_pre, axis=0)

        return loss, {
            "W1": grad_W1,
            "b1": grad_b1,
            "W2": grad_W2,
            "b2": grad_b2,
            "W_out": grad_W_out,
            "b_out": grad_b_out,
        }

    @staticmethod
    def build_compositional_targets(y_behavior: np.ndarray) -> np.ndarray:
        """Construct nonlinear compositional behavioral targets for the 2-layer network."""
        # Linear group strength + nonlinear threshold sharpening + mild cross-domain contrast
        sharpened = 1.35 * y_behavior + 0.45 * np.maximum(y_behavior - 0.65, 0.0)
        mean_other = (np.sum(y_behavior, axis=1, keepdims=True) - y_behavior) / 3.0
        return sharpened - 0.12 * mean_other

    def fit(
        self,
        h1_train: np.ndarray,
        y_target_train: np.ndarray,
        steps: int = 1000,
        batch_size: int = 256,
        lr: float = 8e-3,
        seed: Optional[int] = None,
    ) -> Dict[str, float]:
        """Train the 2-layer network with mini-batch Adam and cosine decay."""
        rng = np.random.default_rng(self.seed + 300 if seed is None else seed)
        opt = AdamOptimizer(lr=lr)
        n_samples = h1_train.shape[0]

        init_loss, _ = self.loss_and_grads(h1_train[:512], y_target_train[:512])
        for step in range(1, steps + 1):
            idx = rng.integers(0, n_samples, size=min(batch_size, n_samples))
            _, grads = self.loss_and_grads(h1_train[idx], y_target_train[idx])
            cosine = 0.5 * (1.0 + np.cos(np.pi * step / steps))
            lr_t = lr * (0.08 + 0.92 * cosine)
            opt.step(self.params_dict(), grads, lr=lr_t)

        final_loss, _ = self.loss_and_grads(h1_train[:512], y_target_train[:512])
        return {"initial_loss": float(init_loss), "final_loss": float(final_loss)}


def compute_causal_feature_circuit(
    net: TwoLayerPolysemanticNet,
    sae_l1: BaseSparseAutoencoder,
    sae_l2: BaseSparseAutoencoder,
    sim: PolysemanticResidualSimulator,
    eval_ds: ResidualDataset,
    keep_fractions: Iterable[float] = (0.05, 0.10, 0.15, 0.25, 0.40, 0.60, 0.80, 1.00),
    n_random_trials: int = 5,
    seed: int = 42,
) -> Dict[str, object]:
    """Extract exact Layer-1 SAE -> Layer-2 SAE -> Output Behavior causal attribution graph
    and evaluate circuit faithfulness via causal mean-ablation path patching.
    """
    h1 = eval_ds.h
    x_true = eval_ds.x_true
    n_samples = h1.shape[0]

    # Forward pass through 2-layer net + both SAEs
    logits_full, h2 = net.forward(h1)
    y_eval_target = net.build_compositional_targets(eval_ds.y_behavior)
    net_r2 = fraction_variance_explained(y_eval_target, logits_full)

    h1_hat, z1 = sae_l1.forward(h1)
    h2_hat, z2 = sae_l2.forward(h2)
    l1_fve = fraction_variance_explained(h1, h1_hat)
    l2_fve = fraction_variance_explained(h2, h2_hat)

    # Identify active SAE latents at Layer 1 and Layer 2 to form a compact circuit graph
    # Layer 1: use the 24 Hungarian-matched monosemantic latents (clean semantic labels)
    l1_match = match_dictionary_atoms(sae_l1.W_dec, sim.W_true)
    l1_pairs: List[Dict[str, object]] = sorted(
        l1_match["matched_pairs"], key=lambda p: int(p["concept_idx"])  # type: ignore[arg-type]
    )
    l1_indices = np.array([int(p["latent_idx"]) for p in l1_pairs], dtype=np.int64)
    l1_signs = np.array([float(p["sign"]) for p in l1_pairs], dtype=np.float64)

    # Layer 2: select all active Layer-2 latents (firing rate >= 1%)
    l2_fire_rates = np.mean(np.abs(z2) > 1e-8, axis=0)
    l2_active_idx = np.where(l2_fire_rates >= 0.01)[0]
    if len(l2_active_idx) == 0:
        l2_active_idx = np.arange(sae_l2.n_latents)

    # Exact per-sample Jacobian J[n] = dh2/dh1 of shape (N, d, d)
    J = net.local_jacobian_l2_wrt_l1(h1)  # (N, 8, 8)
    mask2 = (np.abs(z2) > 1e-8).astype(np.float64)  # (N, n2)

    # Compute exact per-sample edge attribution tensor A12[n, i_slot, j_slot]
    # Virtual weight gain: g_{i->j}(n) = mask2[n, j] * (W_enc2[:, j]^T @ J[n] @ W_dec1[:, i])
    # Notice W_dec1_sub = (d, n1_all), W_enc2_sub = (d, n2_all) -> compute across ALL latents
    # for exact completeness at 100% edges!
    n1_all = sae_l1.n_latents
    n2_all = sae_l2.n_latents
    n_out = net.n_outputs

    # Vectorized virtual gain:
    # JW1[n, o, i] = sum_k J[n, o, k] * W_dec1[k, i] -> (N, d, n1_all)
    JW1 = np.einsum("nok,ki->noi", J, sae_l1.W_dec)
    # gain12[n, i, j] = mask2[n, j] * sum_o W_enc2[o, j] * JW1[n, o, i] -> (N, n1_all, n2_all)
    gain12 = np.einsum("oj,noi->nij", sae_l2.W_enc, JW1) * mask2[:, None, :]
    # Per-sample causal attribution flow across L1 -> L2 edges: (N, n1_all, n2_all)
    A12 = z1[:, :, None] * gain12
    A12_mean = np.mean(A12, axis=0)  # (n1_all, n2_all)

    # Exact residual delta2[n, j] = z2[n, j] - sum_i A12[n, i, j]
    # (captures Layer-1 reconstruction error + MLP piece intercept + SAE biases)
    delta2 = z2 - np.sum(A12, axis=1)  # (N, n2_all)

    # Direct Layer-2 -> Output linear gains u2o[j, b] = W_out[b, :] . W_dec2[:, j]
    u2o = sae_l2.W_dec.T @ net.W_out.T  # (n2_all, n_out)
    # Exact per-sample Layer-2 -> Output attribution: A2o[n, j, b] = z2[n, j] * u2o[j, b]
    A2o = z2[:, :, None] * u2o[None, :, :]  # (N, n2_all, n_out)
    z2_mean = np.mean(z2, axis=0)  # (n2_all,)
    # Exact residual beta_out[n, b] = logits_full[n, b] - sum_j A2o[n, j, b]
    beta_out = logits_full - np.sum(A2o, axis=1)  # (N, n_out)

    # Also compute pure SAE-mediated logits (zeroing SAE reconstruction residual) for audit
    h1_rec_l2_logits, _ = net.forward(h1_hat)
    sae_mediated_logits = h2_hat @ net.W_out.T + net.b_out
    sae_l1_to_out_r2 = fraction_variance_explained(logits_full, h1_rec_l2_logits)
    sae_l2_to_out_r2 = fraction_variance_explained(logits_full, sae_mediated_logits)

    # Rank ALL edges by causal variance-carrying attribution magnitude:
    # For L1->L2 edges: score12[i, j] = E_n[ |A12[n, i, j] - A12_mean[i, j]| ] * ||u2o[j, :]||_2
    # (weighted by downstream output leverage of L2 latent j — exact gradient*act style!)
    l2_out_leverage = np.linalg.norm(u2o, axis=1)  # (n2_all,)
    score12 = np.mean(np.abs(A12 - A12_mean[None, :, :]), axis=0) * l2_out_leverage[None, :]
    score2o = np.mean(np.abs(A2o - np.mean(A2o, axis=0, keepdims=True)), axis=0)

    # Flatten active candidate edge pools (non-zero variance edges so percentages reflect real circuit edges)
    nz12_mask = score12 > 1e-7
    nz2o_mask = score2o > 1e-7
    n_edges_12 = int(np.sum(nz12_mask))
    n_edges_2o = int(np.sum(nz2o_mask))
    n_edges_total = n_edges_12 + n_edges_2o

    # Build unified edge list with exact coordinates for ranked & random path patching
    idx12_i, idx12_j = np.where(nz12_mask)
    idx2o_j, idx2o_b = np.where(nz2o_mask)
    scores_flat = np.concatenate([score12[idx12_i, idx12_j], score2o[idx2o_j, idx2o_b]])
    order_desc = np.argsort(-scores_flat)

    # Precompute full-model softmax probabilities for KL faithfulness
    probs_full = _softmax(logits_full)

    def _run_patched_logits(selected_flat_idx: np.ndarray) -> np.ndarray:
        keep12 = np.zeros((n1_all, n2_all), dtype=np.float64)
        keep2o = np.zeros((n2_all, n_out), dtype=np.float64)

        sel12 = selected_flat_idx[selected_flat_idx < n_edges_12]
        sel2o = selected_flat_idx[selected_flat_idx >= n_edges_12] - n_edges_12

        if len(sel12) > 0:
            keep12[idx12_i[sel12], idx12_j[sel12]] = 1.0
        if len(sel2o) > 0:
            keep2o[idx2o_j[sel2o], idx2o_b[sel2o]] = 1.0

        # Mean-ablation path patching on pruned L1->L2 edges:
        # z2_patched[n, j] = delta2[n, j] + sum_i (keep12[i,j]*A12[n,i,j] + (1-keep12[i,j])*A12_mean[i,j])
        #                  = delta2[n, j] + sum_i A12_mean[i,j] + sum_i keep12[i,j]*(A12[n,i,j] - A12_mean[i,j])
        z2_patched = (
            delta2
            + np.sum(A12_mean, axis=0)[None, :]
            + np.einsum("ij,nij->nj", keep12, A12 - A12_mean[None, :, :])
        )
        # Mean-ablation path patching on pruned L2->Out edges:
        # logits_patched[n, b] = beta_out[n, b] + sum_j u2o[j,b] * (keep2o[j,b]*z2_patched[n,j] + (1-keep2o[j,b])*z2_mean[j])
        base_out = beta_out + (z2_mean @ u2o)[None, :]
        logits_patched = base_out + np.einsum(
            "jb,nj->nb", keep2o * u2o, z2_patched - z2_mean[None, :]
        )
        return logits_patched

    # Evaluate Top-K Sparse Circuit vs Random-Edge Baseline across keep_fractions
    rng = np.random.default_rng(seed + 909)
    faithfulness_curve: List[Dict[str, object]] = []
    for frac in keep_fractions:
        frac_f = float(frac)
        k_edges = max(1, min(n_edges_total, int(round(frac_f * n_edges_total))))
        if frac_f >= 0.999:
            k_edges = n_edges_total

        top_sel = order_desc[:k_edges]
        logits_top = _run_patched_logits(top_sel)
        r2_top = fraction_variance_explained(logits_full, logits_top)
        kl_top = _mean_kl(_softmax(logits_top), probs_full)

        rand_r2s: List[float] = []
        rand_kls: List[float] = []
        if k_edges == n_edges_total:
            rand_r2s = [r2_top]
            rand_kls = [kl_top]
        else:
            for _ in range(n_random_trials):
                r_sel = rng.choice(n_edges_total, size=k_edges, replace=False)
                logits_r = _run_patched_logits(r_sel)
                rand_r2s.append(fraction_variance_explained(logits_full, logits_r))
                rand_kls.append(_mean_kl(_softmax(logits_r), probs_full))

        faithfulness_curve.append(
            {
                "edge_fraction": round(frac_f, 4),
                "edge_pct": round(frac_f * 100.0, 1),
                "n_edges_kept": k_edges,
                "n_edges_total": n_edges_total,
                "topk_faithfulness_r2": round(r2_top, 5),
                "topk_kl_nats": round(kl_top, 5),
                "random_faithfulness_r2_mean": round(float(np.mean(rand_r2s)), 5),
                "random_faithfulness_r2_std": round(float(np.std(rand_r2s)), 5),
                "random_kl_nats_mean": round(float(np.mean(rand_kls)), 5),
            }
        )

    # Build clean, browser-ready 3-column interactive circuit graph payload:
    # Select top 12 highest-impact L1 matched concepts (3 per behavior group) & top 10 L2 active latents
    l1_signed_total_attr = np.mean(np.abs(A12[:, l1_indices, :]), axis=0)  # (24, n2_all)
    l1_importance = np.sum(l1_signed_total_attr * l2_out_leverage[None, :], axis=1)  # (24,)

    selected_l1_slots: List[int] = []
    for g in range(sim.n_behaviors):
        g_slots = [idx for idx in range(24) if int(sim.concept_behavior_idx[idx]) == g]
        g_slots.sort(key=lambda idx: float(l1_importance[idx]), reverse=True)
        selected_l1_slots.extend(g_slots[:3])

    # Layer-2 nodes: pick top 10 L2 latents by total output attribution leverage (balanced across behaviors)
    l2_beh_attr = np.mean(A2o, axis=0)  # (n2_all, 4) signed mean attribution to each behavior
    l2_beh_abs = np.mean(np.abs(A2o - np.mean(A2o, axis=0, keepdims=True)), axis=0)  # (n2_all, 4)
    l2_total_score = np.sum(l2_beh_abs, axis=1)

    selected_l2_set: List[int] = []
    for g in range(sim.n_behaviors):
        cands = [
            int(j)
            for j in l2_active_idx
            if int(np.argmax(l2_beh_abs[int(j)])) == g and int(j) not in selected_l2_set
        ]
        cands.sort(key=lambda j: float(l2_total_score[j]), reverse=True)
        selected_l2_set.extend(cands[:3])
    # Pad up to 12 L2 nodes if fewer than 12
    remaining_l2 = [int(j) for j in np.argsort(-l2_total_score) if int(j) not in selected_l2_set and l2_fire_rates[int(j)] >= 0.005]
    selected_l2 = (selected_l2_set + remaining_l2)[:12]
    # Sort selected L2 by dominant behavior index for clean visual stratification
    selected_l2.sort(key=lambda j: (int(np.argmax(l2_beh_abs[j])), -float(l2_total_score[j])))

    # Compute L1 & L2 purity for node metadata
    l1_pur = monosemanticity_purity(z1, x_true)
    l2_pur = monosemanticity_purity(z2, eval_ds.y_behavior)

    l1_nodes: List[Dict[str, object]] = []
    for c_idx in selected_l1_slots:
        lat_idx = int(l1_indices[c_idx])
        beh_idx = int(sim.concept_behavior_idx[c_idx])
        u_p = l1_pur["per_unit"][lat_idx]  # type: ignore[index]
        l1_nodes.append(
            {
                "id": f"L1_{lat_idx}",
                "layer": 1,
                "latent_idx": lat_idx,
                "concept_idx": c_idx,
                "label": sim.concept_names[c_idx],
                "behavior_idx": beh_idx,
                "behavior_name": sim.behavior_names[beh_idx],
                "color": sim.behavior_colors[beh_idx],
                "purity": round(float(u_p["purity"]), 4),
                "fire_rate": round(float(u_p["fire_rate"]), 4),
                "importance": round(float(l1_importance[c_idx]), 4),
            }
        )

    l2_nodes: List[Dict[str, object]] = []
    for j in selected_l2:
        dom_beh = int(np.argmax(l2_beh_abs[j]))
        u_p2 = l2_pur["per_unit"][j]  # type: ignore[index]
        short_beh = sim.behavior_names[dom_beh].split(" ")[0]
        l2_nodes.append(
            {
                "id": f"L2_{j}",
                "layer": 2,
                "latent_idx": int(j),
                "label": f"L2.z_{j} ({short_beh})",
                "behavior_idx": dom_beh,
                "behavior_name": sim.behavior_names[dom_beh],
                "color": sim.behavior_colors[dom_beh],
                "behavior_purity": round(float(u_p2["purity"]), 4),
                "fire_rate": round(float(l2_fire_rates[j]), 4),
                "importance": round(float(l2_total_score[j]), 4),
            }
        )

    out_nodes: List[Dict[str, object]] = [
        {
            "id": f"OUT_{b}",
            "layer": 3,
            "behavior_idx": b,
            "label": sim.behavior_names[b],
            "color": sim.behavior_colors[b],
        }
        for b in range(n_out)
    ]

    # Collect ranked edges connecting these graph nodes so the browser pruning slider filters cleanly!
    graph_edges: List[Dict[str, object]] = []
    for c_idx in selected_l1_slots:
        i = int(l1_indices[c_idx])
        sgn = float(l1_signs[c_idx])
        for j in selected_l2:
            signed_w = float(A12_mean[i, j]) * sgn
            mag_score = float(score12[i, j])
            if mag_score > 1e-4:
                graph_edges.append(
                    {
                        "source": f"L1_{i}",
                        "target": f"L2_{j}",
                        "edge_type": "l1_to_l2",
                        "signed_weight": round(signed_w, 5),
                        "attribution_score": round(mag_score, 5),
                    }
                )

    for j in selected_l2:
        for b in range(n_out):
            signed_w = float(l2_beh_attr[j, b])
            mag_score = float(score2o[j, b])
            if mag_score > 1e-4:
                graph_edges.append(
                    {
                        "source": f"L2_{j}",
                        "target": f"OUT_{b}",
                        "edge_type": "l2_to_out",
                        "signed_weight": round(signed_w, 5),
                        "attribution_score": round(mag_score, 5),
                    }
                )

    # Sort edges descending by attribution score and assign normalized percentile rank [0, 1]
    graph_edges.sort(key=lambda e: float(e["attribution_score"]), reverse=True)
    n_ge = max(len(graph_edges), 1)
    for rank_idx, edge in enumerate(graph_edges):
        edge["rank"] = rank_idx + 1
        edge["rank_pct"] = round((rank_idx + 1) / n_ge * 100.0, 2)

    # Key summary points (at 15%, 25%, 100% edges)
    pt_15 = next((p for p in faithfulness_curve if abs(float(p["edge_fraction"]) - 0.15) < 1e-3), faithfulness_curve[0])
    pt_25 = next((p for p in faithfulness_curve if abs(float(p["edge_fraction"]) - 0.25) < 1e-3), faithfulness_curve[0])
    pt_100 = faithfulness_curve[-1]

    return {
        "model_summary": {
            "d_in": net.d_in,
            "d_mlp": net.d_mlp,
            "n_outputs": net.n_outputs,
            "net_eval_r2": round(net_r2, 5),
            "sae_l1_n_latents": sae_l1.n_latents,
            "sae_l1_fve": round(l1_fve, 5),
            "sae_l2_n_latents": sae_l2.n_latents,
            "sae_l2_fve": round(l2_fve, 5),
            "sae_l1_end_to_end_r2": round(sae_l1_to_out_r2, 5),
            "sae_l2_end_to_end_r2": round(sae_l2_to_out_r2, 5),
            "n_active_circuit_edges": n_edges_total,
            "n_edges_l1_to_l2": n_edges_12,
            "n_edges_l2_to_out": n_edges_2o,
            "faithfulness_r2_at_15pct": pt_15["topk_faithfulness_r2"],
            "random_r2_at_15pct": pt_15["random_faithfulness_r2_mean"],
            "faithfulness_r2_at_25pct": pt_25["topk_faithfulness_r2"],
            "random_r2_at_25pct": pt_25["random_faithfulness_r2_mean"],
            "faithfulness_r2_at_100pct": pt_100["topk_faithfulness_r2"],
            "kl_at_25pct": pt_25["topk_kl_nats"],
        },
        "faithfulness_curve": faithfulness_curve,
        "graph": {
            "l1_nodes": l1_nodes,
            "l2_nodes": l2_nodes,
            "out_nodes": out_nodes,
            "edges": graph_edges,
        },
    }


def run_width_splitting_sweep(
    sim: PolysemanticResidualSimulator,
    train_ds: ResidualDataset,
    eval_ds: ResidualDataset,
    widths: Iterable[int] = (16, 24, 36, 48, 72),
    k: int = 2,
    steps: int = 1800,
    split_cosine_threshold: float = 0.70,
    seed: int = 42,
) -> Dict[str, object]:
    """Sweep TopK-SAE dictionary width n in {16, 24, 36, 48, 72} to quantify
    FVE scaling, Hungarian MMCS, feature splitting, and undercomplete absorption.
    """
    W_true_u = sim.W_true / np.maximum(np.linalg.norm(sim.W_true, axis=0, keepdims=True), 1e-12)
    records: List[Dict[str, object]] = []

    for idx, width in enumerate(widths):
        n_lat = int(width)
        sae = TopKSparseAutoencoder(d_in=sim.n_hidden, n_latents=n_lat, k=k, seed=seed + 200 + idx * 11)
        sae.fit(
            train_ds.h,
            steps=steps,
            batch_size=256,
            lr=7e-3,
            resample_steps=(400, 900, 1350),
            seed=seed + 700 + idx * 17,
            init_b_dec_to_mean=False,
        )

        h_hat, z_eval = sae.forward(eval_ds.h)
        fve = fraction_variance_explained(eval_ds.h, h_hat)
        l0 = l0_sparsity(z_eval)
        dead_frac = dead_latent_fraction(z_eval)
        shrink = activation_shrinkage_ratio(eval_ds.h, h_hat)
        match = match_dictionary_atoms(sae.W_dec, sim.W_true)
        purity = monosemanticity_purity(z_eval, eval_ds.x_true)

        # Feature Splitting & Absorption analysis:
        # Assign every ACTIVE SAE latent (firing rate >= 1e-4) to its unique best parent concept.
        fire_rates = np.mean(np.abs(z_eval) > 1e-8, axis=0)
        active_mask = fire_rates >= 1e-4
        n_active = int(np.sum(active_mask))

        W_dec_u = sae.W_dec / np.maximum(np.linalg.norm(sae.W_dec, axis=0, keepdims=True), 1e-12)
        cos_mat = np.abs(W_true_u.T @ W_dec_u)  # (24, n_lat)

        parent_counts = np.zeros(sim.n_features, dtype=np.int64)
        for j in range(n_lat):
            if not active_mask[j]:
                continue
            best_parent = int(np.argmax(cos_mat[:, j]))
            if float(cos_mat[best_parent, j]) >= split_cosine_threshold:
                parent_counts[best_parent] += 1

        # Concepts split into >= 2 distinct active latents with cos >= 0.70
        split_concepts_count = int(np.sum(parent_counts >= 2))
        # Total excess split latents beyond 1-to-1 coverage
        total_split_latents = int(np.sum(np.maximum(parent_counts - 1, 0)))
        # Undercomplete absorption / unrecovered concepts (max active cosine < 0.85)
        if n_active > 0:
            max_active_cos = np.max(cos_mat[:, active_mask], axis=1)
        else:
            max_active_cos = np.zeros(sim.n_features)
        absorbed_or_missing = int(np.sum(max_active_cos < 0.85))

        matched_latents = [int(p["latent_idx"]) for p in match["matched_pairs"]]  # type: ignore[index]
        matched_purity = float(
            np.mean([float(purity["per_unit"][j]["purity"]) for j in matched_latents])  # type: ignore[index]
        )

        records.append(
            {
                "n_latents": n_lat,
                "expansion_ratio": round(n_lat / float(sim.n_hidden), 2),
                "concept_ratio": round(n_lat / float(sim.n_features), 2),
                "k": k,
                "l0": round(l0, 4),
                "fve": round(fve, 5),
                "hungarian_mmcs": round(float(match["hungarian_mmcs"]), 5),
                "recovered_above_90": int(match["recovered_above_90"]),
                "recovered_above_95": int(match["recovered_above_95"]),
                "absorbed_or_missing_below_85": absorbed_or_missing,
                "split_concepts_count": split_concepts_count,
                "total_split_latents": total_split_latents,
                "max_splits_per_concept": int(np.max(parent_counts)) if len(parent_counts) > 0 else 0,
                "active_latents": n_active,
                "utilization_pct": round(n_active / float(n_lat) * 100.0, 2),
                "dead_pct": round(dead_frac * 100.0, 2),
                "shrinkage_ratio": round(shrink, 4),
                "mean_purity_matched": round(matched_purity, 4),
            }
        )

    return {
        "d_in": sim.n_hidden,
        "n_true_concepts": sim.n_features,
        "k": k,
        "split_cosine_threshold": float(split_cosine_threshold),
        "widths": [int(w) for w in widths],
        "points": records,
    }


def run_circuit_and_width_experiment(
    sim: PolysemanticResidualSimulator,
    train_ds: ResidualDataset,
    eval_ds: ResidualDataset,
    sae_l1: BaseSparseAutoencoder,
    seed: int = 42,
) -> Dict[str, object]:
    """Experiment 4: 2-Layer Causal Feature Circuits + Dictionary-Width Feature Splitting."""
    # 1. Train 2-layer polysemantic residual MLP on compositional behavioral targets
    net = TwoLayerPolysemanticNet(d_in=sim.n_hidden, d_mlp=16, n_outputs=sim.n_behaviors, seed=seed + 303)
    y_train_target = net.build_compositional_targets(train_ds.y_behavior)
    train_log = net.fit(train_ds.h, y_train_target, steps=1000, batch_size=256, lr=8e-3, seed=seed + 304)

    # 2. Train matched Layer-2 TopK-SAE on h_2 residual stream
    _, h2_train = net.forward(train_ds.h)
    sae_l2 = TopKSparseAutoencoder(d_in=sim.n_hidden, n_latents=32, k=2, seed=seed + 305)
    sae_l2.fit(
        h2_train,
        steps=1600,
        batch_size=256,
        lr=7e-3,
        resample_steps=(350, 800, 1200),
        seed=seed + 306,
        init_b_dec_to_mean=False,
    )

    # 3. Extract 2-layer attribution graph & causal path patching faithfulness curves
    circuit_report = compute_causal_feature_circuit(
        net=net,
        sae_l1=sae_l1,
        sae_l2=sae_l2,
        sim=sim,
        eval_ds=eval_ds,
        seed=seed,
    )
    circuit_report["net_training"] = train_log

    # 4. Run dictionary-width feature splitting sweep across n in {16, 24, 36, 48, 72}
    width_sweep = run_width_splitting_sweep(
        sim=sim,
        train_ds=train_ds,
        eval_ds=eval_ds,
        widths=(16, 24, 36, 48, 72),
        k=2,
        steps=1800,
        split_cosine_threshold=0.70,
        seed=seed,
    )

    return {
        "causal_circuit": circuit_report,
        "width_splitting": width_sweep,
    }
