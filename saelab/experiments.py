"""Reproducible Mechanistic Interpretability Experiment Suite & Telemetry Exporters."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .circuits import run_circuit_and_width_experiment
from .metrics import (
    activation_shrinkage_ratio,
    causal_steering_intervention,
    dead_latent_fraction,
    fraction_variance_explained,
    l0_sparsity,
    match_dictionary_atoms,
    monosemanticity_purity,
    raw_neuron_steering_intervention,
    zero_ablation_intervention,
)
from .sae import (
    BaseSparseAutoencoder,
    JumpReLUSparseAutoencoder,
    L1SparseAutoencoder,
    TopKSparseAutoencoder,
    numerical_gradient_check,
)
from .superposition import PolysemanticResidualSimulator, ToySuperpositionModel


def _align_2d_vectors(W: np.ndarray) -> np.ndarray:
    """Orthogonally align 2D bottleneck W (2, m) so the largest-norm feature lies on +x."""
    if W.shape[0] != 2:
        return W.copy()
    norms = np.linalg.norm(W, axis=0)
    anchor = int(np.argmax(norms))
    if norms[anchor] < 1e-8:
        return W.copy()
    angle = float(np.arctan2(W[1, anchor], W[0, anchor]))
    c, s = np.cos(-angle), np.sin(-angle)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return rot @ W


def run_superposition_sweep(
    sparsities: Tuple[float, ...] = (0.00, 0.70, 0.90, 0.96),
    n_features: int = 5,
    n_hidden: int = 2,
    steps: int = 2400,
    seed: int = 42,
) -> Dict[str, object]:
    """Experiment 1: Superposition Polytope Geometry Sweep across sparsity regimes."""
    regimes: List[Dict[str, object]] = []

    for idx, sp in enumerate(sparsities):
        # Slight importance decay breaks low-sparsity symmetry cleanly while
        # still enabling full regular pentagon formation at high sparsity.
        decay = 0.86 if sp < 0.85 else 0.96
        model = ToySuperpositionModel(
            n_features=n_features,
            n_hidden=n_hidden,
            importance_decay=decay,
            seed=seed + idx * 17,
        )
        hist = model.train(
            sparsity=sp,
            steps=steps,
            batch_size=256,
            lr=0.025,
            seed=seed + 100 + idx * 31,
            record_every=120,
        )

        W_vis = _align_2d_vectors(model.W)
        gram = model.gram_matrix()
        norms = model.feature_norms()
        dims = model.feature_dimensionalities()
        per_interf = model.per_feature_interference()
        angles_deg = np.degrees(np.arctan2(W_vis[1], W_vis[0]))

        regimes.append(
            {
                "sparsity": float(sp),
                "active_prob": round(1.0 - float(sp), 4),
                "label": model.geometry_regime_label(),
                "W_2d": np.round(W_vis, 5).tolist(),
                "bias": np.round(model.b, 5).tolist(),
                "gram_matrix": np.round(gram, 5).tolist(),
                "feature_norms": np.round(norms, 5).tolist(),
                "feature_angles_deg": np.round(angles_deg, 2).tolist(),
                "feature_dimensionalities": np.round(dims, 4).tolist(),
                "mean_active_dimensionality": round(
                    float(np.mean(dims[norms >= 0.35])) if np.any(norms >= 0.35) else 0.0,
                    4,
                ),
                "per_feature_interference": np.round(per_interf, 5).tolist(),
                "total_interference": round(model.total_interference(), 5),
                "frobenius_capacity": round(model.frobenius_capacity(), 4),
                "active_feature_count": model.active_feature_count(norm_threshold=0.35),
                "initial_loss": round(float(hist["initial_loss"]), 6),
                "final_loss": round(float(hist["final_loss"]), 6),
                "loss_steps": hist["steps"],
                "loss_curve": hist["losses"],
            }
        )

    return {
        "n_features": n_features,
        "n_hidden": n_hidden,
        "sparsities": list(sparsities),
        "regimes": regimes,
    }


def run_sae_pareto_benchmark(
    n_latents: int = 48,
    n_train: int = 8192,
    n_eval: int = 2048,
    steps: int = 2200,
    seed: int = 42,
) -> Tuple[Dict[str, object], PolysemanticResidualSimulator, object, Dict[str, BaseSparseAutoencoder]]:
    """Experiment 2: L1-SAE vs TopK-SAE vs JumpReLU-SAE Pareto Frontier Benchmark."""
    sim = PolysemanticResidualSimulator(
        n_features=24,
        n_hidden=8,
        sparsity=0.92,
        noise_std=0.02,
        behavior_alignment=0.56,
        seed=seed,
    )
    train_ds = sim.sample(n_train, seed=seed + 101)
    eval_ds = sim.sample(n_eval, seed=seed + 202)
    _, _, probe_r2_train = sim.fit_readout_probe(train_ds, ridge_lambda=1e-2)
    assert sim.readout_W is not None and sim.readout_b is not None

    # Compute held-out probe R^2 on eval_ds
    y_eval_pred = eval_ds.h @ sim.readout_W.T + sim.readout_b
    ss_res = np.sum((eval_ds.y_behavior - y_eval_pred) ** 2, axis=0)
    ss_tot = np.sum(
        (eval_ds.y_behavior - np.mean(eval_ds.y_behavior, axis=0, keepdims=True)) ** 2,
        axis=0,
    )
    probe_r2_eval = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)

    true_l0_eval = l0_sparsity(eval_ds.x_true)

    configs: List[Tuple[str, str, float, BaseSparseAutoencoder]] = []
    l1_grid = [0.15, 0.35, 0.65, 1.00, 1.45]
    for i, lam in enumerate(l1_grid):
        configs.append(
            (
                "L1-SAE",
                f"lambda={lam:.3g}",
                lam,
                L1SparseAutoencoder(d_in=8, n_latents=n_latents, l1_coeff=lam, seed=seed + 10 + i),
            )
        )

    topk_grid = [1, 2, 3, 4, 6]
    for i, k_val in enumerate(topk_grid):
        configs.append(
            (
                "TopK-SAE",
                f"k={k_val}",
                float(k_val),
                TopKSparseAutoencoder(d_in=8, n_latents=n_latents, k=k_val, seed=seed + 30 + i),
            )
        )

    jump_grid = [0.025, 0.055, 0.085, 0.130, 0.200]
    for i, lam0 in enumerate(jump_grid):
        configs.append(
            (
                "JumpReLU-SAE",
                f"lambda0={lam0:.3g}",
                lam0,
                JumpReLUSparseAutoencoder(
                    d_in=8,
                    n_latents=n_latents,
                    l0_coeff=lam0,
                    bandwidth=0.08,
                    init_threshold=0.20,
                    seed=seed + 50 + i,
                ),
            )
        )

    points: List[Dict[str, object]] = []
    trained_models: Dict[str, BaseSparseAutoencoder] = {}

    for run_idx, (arch, param_label, param_val, model) in enumerate(configs):
        fit_log = model.fit(
            train_ds.h,
            steps=steps,
            batch_size=256,
            lr=7e-3,
            resample_steps=(450, 1000, 1500),
            seed=seed + 500 + run_idx * 13,
            init_b_dec_to_mean=False,
            sparsity_warmup_frac=0.22,
        )
        h_hat_eval, z_eval = model.forward(eval_ds.h)

        fve = fraction_variance_explained(eval_ds.h, h_hat_eval)
        l0 = l0_sparsity(z_eval)
        dead_frac = dead_latent_fraction(z_eval)
        shrink = activation_shrinkage_ratio(eval_ds.h, h_hat_eval)
        match = match_dictionary_atoms(model.W_dec, sim.W_true)
        purity_all = monosemanticity_purity(z_eval, eval_ds.x_true)

        # Matched 24-latent purity
        matched_latents = [int(p["latent_idx"]) for p in match["matched_pairs"]]  # type: ignore[index]
        matched_purity_vals = [
            float(purity_all["per_unit"][j]["purity"])  # type: ignore[index]
            for j in matched_latents
        ]
        matched_mean_purity = float(np.mean(matched_purity_vals)) if matched_purity_vals else 0.0

        run_id = f"{arch}:{param_label}"
        trained_models[run_id] = model

        record: Dict[str, object] = {
            "run_id": run_id,
            "arch": arch,
            "param_label": param_label,
            "param_value": float(param_val),
            "l0": round(l0, 4),
            "fve": round(fve, 5),
            "mmcs": round(float(match["mmcs"]), 5),
            "hungarian_mmcs": round(float(match["hungarian_mmcs"]), 5),
            "recovered_above_90": int(match["recovered_above_90"]),
            "recovered_above_95": int(match["recovered_above_95"]),
            "dead_fraction": round(dead_frac, 4),
            "dead_pct": round(dead_frac * 100.0, 2),
            "shrinkage_ratio": round(shrink, 4),
            "mean_purity_active": round(float(purity_all["mean_purity"]), 4),
            "mean_purity_matched": round(matched_mean_purity, 4),
            "final_rec_loss": float(fit_log["rec_history"][-1]),  # type: ignore[index]
            "resampled_total": int(sum(fit_log["resampled_log"].values())),  # type: ignore[union-attr]
        }
        if isinstance(model, JumpReLUSparseAutoencoder):
            record["mean_threshold"] = round(float(np.mean(model.threshold)), 4)
        points.append(record)

    # Identify best balanced checkpoint per architecture (closest high MMCS + FVE near true L0)
    best_by_arch: Dict[str, Dict[str, object]] = {}
    for arch in ("L1-SAE", "TopK-SAE", "JumpReLU-SAE"):
        arch_pts = [p for p in points if p["arch"] == arch]
        best_pt = max(
            arch_pts,
            key=lambda p: float(p["hungarian_mmcs"])
            + 0.45 * float(p["fve"])
            - 0.04 * abs(float(p["l0"]) - true_l0_eval),
        )
        best_by_arch[arch] = best_pt

    benchmark = {
        "d_in": sim.n_hidden,
        "n_concepts": sim.n_features,
        "n_latents": n_latents,
        "true_sparsity": sim.sparsity,
        "true_l0": round(true_l0_eval, 4),
        "max_mutual_coherence": round(sim.max_mutual_coherence(), 4),
        "probe_r2_train": [round(float(v), 4) for v in probe_r2_train],
        "probe_r2_eval": [round(float(v), 4) for v in probe_r2_eval],
        "points": points,
        "best_by_arch": best_by_arch,
    }
    return benchmark, sim, eval_ds, trained_models


def run_purity_and_steering_audit(
    benchmark: Dict[str, object],
    sim: PolysemanticResidualSimulator,
    eval_ds: object,
    trained_models: Dict[str, BaseSparseAutoencoder],
    steer_alpha: float = 3.0,
) -> Dict[str, object]:
    """Experiment 3: Monosemantic Purity Audit & Causal Activation Steering Comparison."""
    assert sim.readout_W is not None and sim.readout_b is not None

    # Select overall champion SAE model prioritizing Hungarian MMCS + FVE near true L0
    best_by_arch: Dict[str, Dict[str, object]] = benchmark["best_by_arch"]  # type: ignore[assignment]
    champion_summary = max(
        best_by_arch.values(),
        key=lambda p: float(p["hungarian_mmcs"]) + 0.35 * float(p["fve"]),
    )
    champion_id = str(champion_summary["run_id"])
    champion_sae = trained_models[champion_id]

    h_eval: np.ndarray = eval_ds.h  # type: ignore[attr-defined]
    x_eval: np.ndarray = eval_ds.x_true  # type: ignore[attr-defined]

    # 1. Raw polysemantic neuron purity audit
    raw_purity = monosemanticity_purity(h_eval, x_eval)
    raw_neurons_report: List[Dict[str, object]] = []
    raw_selectivities: List[float] = []
    raw_bleeds: List[float] = []

    for r in range(sim.n_hidden):
        u_info = raw_purity["per_unit"][r]  # type: ignore[index]
        # Determine strongest behavioral readout alignment for raw neuron r
        beh_proj = sim.readout_W[:, r]
        dom_beh = int(np.argmax(np.abs(beh_proj)))
        dom_sign = 1.0 if beh_proj[dom_beh] >= 0.0 else -1.0
        steer = raw_neuron_steering_intervention(
            h_batch=h_eval,
            readout_W=sim.readout_W,
            neuron_idx=r,
            alpha=steer_alpha,
            readout_b=sim.readout_b,
            target_behavior_idx=dom_beh,
            sign=dom_sign,
        )
        raw_selectivities.append(float(steer["selectivity_ratio"]))
        raw_bleeds.append(float(steer["off_target_bleed_l2"]))

        top_c = int(u_info["top_concept_idx"])
        # Top-3 correlated concepts for polysemantic inspection
        corr_row = np.abs(raw_purity["corr_matrix"][r])  # type: ignore[index]
        top3_idx = np.argsort(-corr_row)[:3]
        top3_concepts = [
            {
                "concept": sim.concept_names[int(ci)],
                "behavior": sim.behavior_names[int(sim.concept_behavior_idx[int(ci)])],
                "abs_corr": round(float(corr_row[int(ci)]), 4),
            }
            for ci in top3_idx
        ]

        unit_vec = np.zeros(sim.n_hidden, dtype=np.float64)
        unit_vec[r] = dom_sign

        raw_neurons_report.append(
            {
                "neuron_idx": r,
                "label": f"h_{r}",
                "purity": round(float(u_info["purity"]), 4),
                "top_concept": sim.concept_names[top_c] if top_c >= 0 else "none",
                "top_corr": round(float(u_info["top_corr"]), 4),
                "top3_concepts": top3_concepts,
                "dominant_behavior_idx": dom_beh,
                "dominant_behavior": sim.behavior_names[dom_beh],
                "steering_sign": dom_sign,
                "steering_vector": np.round(unit_vec, 6).tolist(),
                "steer_delta_logits_alpha3": [round(v, 4) for v in steer["delta_logits"]],  # type: ignore[union-attr]
                "steer_target_shift": round(float(steer["target_shift"]), 4),
                "steer_bleed_l2": round(float(steer["off_target_bleed_l2"]), 4),
                "selectivity_ratio": round(float(steer["selectivity_ratio"]), 3),
                "mean_kl_alpha3": round(float(steer["mean_kl_divergence"]), 4),
            }
        )

    # 2. Monosemantic SAE latent purity & causal steering audit (24 Hungarian-matched latents)
    z_eval = champion_sae.encode(h_eval)
    sae_purity = monosemanticity_purity(z_eval, x_eval)
    match = match_dictionary_atoms(champion_sae.W_dec, sim.W_true)
    matched_pairs: List[Dict[str, object]] = match["matched_pairs"]  # type: ignore[assignment]

    sae_latents_report: List[Dict[str, object]] = []
    sae_purities_matched: List[float] = []
    sae_selectivities: List[float] = []
    sae_bleeds: List[float] = []
    ablation_drops: List[float] = []

    for pair in matched_pairs:
        c_idx = int(pair["concept_idx"])
        l_idx = int(pair["latent_idx"])
        cos_sim = float(pair["cosine"])
        sign = float(pair["sign"])
        beh_idx = int(sim.concept_behavior_idx[c_idx])
        u_info = sae_purity["per_unit"][l_idx]  # type: ignore[index]

        # Ensure steering direction points positively along target behavioral readout
        vec = champion_sae.W_dec[:, l_idx] * sign
        if float(sim.readout_W[beh_idx] @ vec) < 0.0:
            sign = -sign
            vec = -vec

        steer = causal_steering_intervention(
            sae=champion_sae,
            h_batch=h_eval,
            readout_W=sim.readout_W,
            latent_idx=l_idx,
            alpha=steer_alpha,
            readout_b=sim.readout_b,
            target_behavior_idx=beh_idx,
            sign=sign,
        )
        ablation = zero_ablation_intervention(
            sae=champion_sae,
            h_batch=h_eval,
            readout_W=sim.readout_W,
            latent_idx=l_idx,
            readout_b=sim.readout_b,
            target_behavior_idx=beh_idx,
        )

        sae_purities_matched.append(float(u_info["purity"]))
        sae_selectivities.append(float(steer["selectivity_ratio"]))
        sae_bleeds.append(float(steer["off_target_bleed_l2"]))
        ablation_drops.append(float(ablation["target_drop_active"]))

        sae_latents_report.append(
            {
                "concept_idx": c_idx,
                "concept_name": sim.concept_names[c_idx],
                "latent_idx": l_idx,
                "behavior_idx": beh_idx,
                "behavior_name": sim.behavior_names[beh_idx],
                "behavior_color": sim.behavior_colors[beh_idx],
                "cosine_to_true": round(cos_sim, 4),
                "purity": round(float(u_info["purity"]), 4),
                "top_corr": round(float(u_info["top_corr"]), 4),
                "fire_rate": round(float(u_info["fire_rate"]), 4),
                "steering_sign": sign,
                "steering_vector": np.round(vec, 6).tolist(),
                "steer_delta_logits_alpha3": [round(v, 4) for v in steer["delta_logits"]],  # type: ignore[union-attr]
                "steer_target_shift": round(float(steer["target_shift"]), 4),
                "steer_bleed_l2": round(float(steer["off_target_bleed_l2"]), 4),
                "selectivity_ratio": round(float(steer["selectivity_ratio"]), 3),
                "mean_kl_alpha3": round(float(steer["mean_kl_divergence"]), 4),
                "ablation_active_samples": int(ablation["n_active_samples"]),
                "ablation_target_drop": round(float(ablation["target_drop_active"]), 4),
                "ablation_off_target_l2": round(float(ablation["off_target_shift_l2"]), 4),
            }
        )

    # Sort by concept_idx so the 4 behavioral blocks appear in clean order
    sae_latents_report.sort(key=lambda r: int(r["concept_idx"]))

    # Also compute per-architecture steering summary across the 3 champions
    arch_steering_comparison: Dict[str, Dict[str, float]] = {}
    for arch_name, arch_pt in best_by_arch.items():
        m = trained_models[str(arch_pt["run_id"])]
        m_match = match_dictionary_atoms(m.W_dec, sim.W_true)
        sels: List[float] = []
        bleeds: List[float] = []
        for pair in m_match["matched_pairs"]:  # type: ignore[index]
            beh_i = int(sim.concept_behavior_idx[int(pair["concept_idx"])])
            sgn = float(pair["sign"])
            st = causal_steering_intervention(
                sae=m,
                h_batch=h_eval,
                readout_W=sim.readout_W,
                latent_idx=int(pair["latent_idx"]),
                alpha=steer_alpha,
                readout_b=sim.readout_b,
                target_behavior_idx=beh_i,
                sign=sgn,
            )
            sels.append(float(st["selectivity_ratio"]))
            bleeds.append(float(st["off_target_bleed_l2"]))
        arch_steering_comparison[arch_name] = {
            "run_id": str(arch_pt["run_id"]),  # type: ignore[dict-item]
            "mean_selectivity": round(float(np.mean(sels)), 3),
            "mean_bleed_l2": round(float(np.mean(bleeds)), 4),
        }

    # Baseline residual state for live JS browser steering math
    h_mean = np.mean(h_eval, axis=0)
    base_logits = h_mean @ sim.readout_W.T + sim.readout_b
    shifted = base_logits - np.max(base_logits)
    base_probs = np.exp(shifted) / np.sum(np.exp(shifted))

    raw_mean_purity = float(raw_purity["mean_purity"])
    sae_mean_purity = float(np.mean(sae_purities_matched))
    raw_mean_sel = float(np.mean(raw_selectivities))
    sae_mean_sel = float(np.mean(sae_selectivities))
    raw_mean_bleed = float(np.mean(raw_bleeds))
    sae_mean_bleed = float(np.mean(sae_bleeds))

    return {
        "champion_run_id": champion_id,
        "champion_arch": str(champion_summary["arch"]),
        "champion_param": str(champion_summary["param_label"]),
        "steer_alpha_reference": float(steer_alpha),
        "summary": {
            "raw_neuron_mean_purity": round(raw_mean_purity, 4),
            "sae_latent_mean_purity": round(sae_mean_purity, 4),
            "purity_gain_factor": round(sae_mean_purity / max(raw_mean_purity, 1e-8), 2),
            "raw_neuron_mean_selectivity": round(raw_mean_sel, 3),
            "sae_latent_mean_selectivity": round(sae_mean_sel, 3),
            "selectivity_gain_factor": round(sae_mean_sel / max(raw_mean_sel, 1e-8), 2),
            "raw_neuron_mean_bleed_l2": round(raw_mean_bleed, 4),
            "sae_latent_mean_bleed_l2": round(sae_mean_bleed, 4),
            "bleed_reduction_pct": round(
                (1.0 - sae_mean_bleed / max(raw_mean_bleed, 1e-8)) * 100.0, 2
            ),
            "mean_zero_ablation_target_drop": round(float(np.mean(ablation_drops)), 4),
        },
        "arch_steering_comparison": arch_steering_comparison,
        "readout_model": {
            "behavior_ids": sim.behavior_ids,
            "behavior_names": sim.behavior_names,
            "behavior_colors": sim.behavior_colors,
            "readout_W": np.round(sim.readout_W, 6).tolist(),
            "readout_b": np.round(sim.readout_b, 6).tolist(),
            "baseline_h_mean": np.round(h_mean, 6).tolist(),
            "baseline_logits": np.round(base_logits, 5).tolist(),
            "baseline_probs": np.round(base_probs, 5).tolist(),
        },
        "raw_neurons": raw_neurons_report,
        "sae_latents": sae_latents_report,
    }


def run_gradcheck_suite(seed: int = 7) -> Dict[str, object]:
    """Run finite-difference analytical gradient verification across all 3 SAE architectures."""
    rng = np.random.default_rng(seed)
    h = rng.normal(0.0, 1.0, size=(12, 6))

    l1 = L1SparseAutoencoder(d_in=6, n_latents=14, l1_coeff=0.15, seed=seed + 1)
    topk = TopKSparseAutoencoder(d_in=6, n_latents=14, k=4, seed=seed + 2)
    jump = JumpReLUSparseAutoencoder(
        d_in=6, n_latents=14, l0_coeff=0.05, bandwidth=0.10, init_threshold=0.20, seed=seed + 3
    )

    checks = {
        "L1-SAE": numerical_gradient_check(l1, h, eps=1e-6, tol=1e-5),
        "TopK-SAE": numerical_gradient_check(topk, h, eps=1e-6, tol=1e-5),
        "JumpReLU-SAE": numerical_gradient_check(jump, h, eps=1e-6, tol=1e-5),
    }
    all_passed = all(bool(c["passed"]) for c in checks.values())
    return {"all_passed": all_passed, "checks": checks}


def run_full_suite(
    output_dir: Optional[Path] = None,
    export_web: bool = True,
    seed: int = 42,
) -> Dict[str, object]:
    """Execute all 4 experiments, export JSON telemetry, and return the full payload."""
    root = Path.cwd() if output_dir is None else Path(output_dir)
    t0 = time.perf_counter()

    exp1 = run_superposition_sweep(seed=seed)
    exp2, sim, eval_ds, trained_models = run_sae_pareto_benchmark(seed=seed)
    exp3 = run_purity_and_steering_audit(exp2, sim, eval_ds, trained_models, steer_alpha=3.0)

    champion_id = str(exp3["champion_run_id"])
    champion_sae = trained_models[champion_id]
    train_ds = sim.sample(8192, seed=seed + 101)
    exp4 = run_circuit_and_width_experiment(
        sim=sim,
        train_ds=train_ds,
        eval_ds=eval_ds,
        sae_l1=champion_sae,
        seed=seed,
    )

    gradchecks = run_gradcheck_suite(seed=seed + 7)
    elapsed = round(time.perf_counter() - t0, 2)

    payload: Dict[str, object] = {
        "meta": {
            "project": "mechinterp-sae-atlas",
            "version": "2.0.0",
            "author": "Jiarui Liu",
            "seed": seed,
            "runtime_seconds": elapsed,
            "gradcheck_all_passed": bool(gradchecks["all_passed"]),
        },
        "gradchecks": gradchecks,
        "experiment1_superposition": exp1,
        "experiment2_sae_pareto": exp2,
        "experiment3_steering_and_purity": exp3,
        "experiment4_circuits_and_splitting": exp4,
    }

    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    benchmark_path = results_dir / "sae_benchmark.json"
    with benchmark_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if export_web:
        data_dir = root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        web_path = data_dir / "sae_atlas_data.json"
        with web_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))

    return payload
