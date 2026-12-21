"""Publication-Grade 300-DPI Matplotlib Figures for mechinterp-sae-atlas."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

# Clean academic editorial typography & palette
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 9.0,
        "figure.titlesize": 13.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
    }
)

FEATURE_COLORS = ["#2563eb", "#0d9488", "#d97706", "#e11d48", "#7c3aed"]
ARCH_STYLES = {
    "L1-SAE": {"color": "#e11d48", "marker": "o", "ls": "--", "label": "L1-SAE (ReLU + L1)"},
    "TopK-SAE": {"color": "#2563eb", "marker": "s", "ls": "-", "label": "TopK-SAE (Hard k-Sparse)"},
    "JumpReLU-SAE": {
        "color": "#0d9488",
        "marker": "^",
        "ls": "-",
        "label": "JumpReLU-SAE (Learnable θ + STE)",
    },
}


def plot_superposition_polytopes(payload: Dict[str, object], save_path: Path) -> Path:
    """Figure 1: 4-panel Superposition Polytope Geometry & Gram Interference Sweep."""
    exp1: Dict[str, object] = payload["experiment1_superposition"]  # type: ignore[assignment]
    regimes: List[Dict[str, object]] = exp1["regimes"]  # type: ignore[assignment]

    fig, axes = plt.subplots(
        2,
        len(regimes),
        figsize=(14.0, 6.8),
        dpi=300,
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.36, "wspace": 0.28},
    )
    fig.patch.set_facecolor("#ffffff")

    for col, reg in enumerate(regimes):
        sp = float(reg["sparsity"])
        W = np.asarray(reg["W_2d"], dtype=np.float64)  # (2, 5)
        gram = np.asarray(reg["gram_matrix"], dtype=np.float64)
        norms = np.asarray(reg["feature_norms"], dtype=np.float64)
        active_k = int(reg["active_feature_count"])
        d_avg = float(reg["mean_active_dimensionality"])
        interf = float(reg["total_interference"])

        # Top row: 2D Bottleneck Polytope Vectors
        ax = axes[0, col]
        ax.set_facecolor("#f8fafc")
        ax.axhline(0, color="#cbd5e1", lw=0.8, zorder=1)
        ax.axvline(0, color="#cbd5e1", lw=0.8, zorder=1)
        unit_circ = Circle(
            (0.0, 0.0), 1.0, fill=False, ec="#94a3b8", ls=":", lw=1.0, zorder=1
        )
        ax.add_patch(unit_circ)

        # Draw polytope outline for active features sorted by angle
        active_idx = np.where(norms >= 0.35)[0]
        if len(active_idx) >= 3:
            pts = W[:, active_idx].T
            ang = np.arctan2(pts[:, 1], pts[:, 0])
            ordered = pts[np.argsort(ang)]
            poly = Polygon(
                ordered,
                closed=True,
                facecolor="#6366f1",
                alpha=0.10,
                edgecolor="#4f46e5",
                linestyle="--",
                linewidth=1.2,
                zorder=2,
            )
            ax.add_patch(poly)

        for i in range(W.shape[1]):
            x_i, y_i = float(W[0, i]), float(W[1, i])
            c = FEATURE_COLORS[i % len(FEATURE_COLORS)]
            if norms[i] >= 0.12:
                ax.annotate(
                    "",
                    xy=(x_i, y_i),
                    xytext=(0.0, 0.0),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=c, lw=2.1),
                    zorder=4,
                )
                ax.scatter([x_i], [y_i], s=32, color=c, edgecolor="white", linewidth=0.7, zorder=5)
                tx, ty = x_i * 1.18, y_i * 1.18
                ax.text(
                    tx,
                    ty,
                    f"$w_{i}$",
                    fontsize=9.0,
                    fontweight="bold",
                    color=c,
                    ha="center",
                    va="center",
                    zorder=6,
                )
            else:
                ax.scatter([x_i], [y_i], s=18, color=c, alpha=0.45, zorder=3)

        lim = max(1.45, float(np.max(np.abs(W))) * 1.35)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([-1.0, 0.0, 1.0])
        ax.set_yticks([-1.0, 0.0, 1.0])
        ax.set_title(
            f"Sparsity $S = {sp:.2f}$ ($1-S = {1.0-sp:.2f}$)\n"
            f"{active_k}/5 active  |  $D_{{avg}} = {d_avg:.2f}$",
            fontsize=10.2,
            fontweight="bold",
            color="#0f172a",
            pad=8,
        )
        if col == 0:
            ax.set_ylabel("Bottleneck Dim $h_2$", fontweight="bold", color="#1e293b")
        ax.set_xlabel("Bottleneck Dim $h_1$", color="#334155")

        # Bottom row: 5x5 Gram Interference Matrix W^T W
        ax_g = axes[1, col]
        im = ax_g.imshow(gram, cmap="RdBu_r", vmin=-1.2, vmax=1.2, aspect="equal")
        for r in range(gram.shape[0]):
            for c_i in range(gram.shape[1]):
                val = gram[r, c_i]
                txt_col = "white" if abs(val) > 0.65 else "#0f172a"
                ax_g.text(
                    c_i,
                    r,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    color=txt_col,
                    fontweight="bold" if r == c_i else "normal",
                )
        ax_g.set_xticks(range(5))
        ax_g.set_yticks(range(5))
        ax_g.set_xticklabels([f"$f_{i}$" for i in range(5)])
        ax_g.set_yticklabels([f"$f_{i}$" for i in range(5)])
        ax_g.set_title(
            f"Gram $W^T W$ (Interf. = {interf:.2f})",
            fontsize=9.5,
            color="#1e293b",
            pad=5,
        )
        if col == 0:
            ax_g.set_ylabel("Feature Index", fontweight="bold", color="#1e293b")

    cbar_ax = fig.add_axes([0.925, 0.11, 0.014, 0.30])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("$W_i^T W_j$", fontsize=9.5)

    fig.suptitle(
        "Phase Transition to Geometric Superposition in 2D Bottleneck Space ($m=5 \\to d=2$)",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    return save_path


def plot_sae_pareto_frontier(payload: Dict[str, object], save_path: Path) -> Path:
    """Figure 2: Two-panel SAE Pareto Frontier (L0 vs FVE and L0 vs MMCS)."""
    exp2: Dict[str, object] = payload["experiment2_sae_pareto"]  # type: ignore[assignment]
    points: List[Dict[str, object]] = exp2["points"]  # type: ignore[assignment]
    true_l0 = float(exp2["true_l0"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    for ax, y_key, y_label, title in [
        (
            ax1,
            "fve",
            "Fraction of Variance Explained (FVE / $R^2$)",
            "Sparsity vs. Reconstruction Fidelity",
        ),
        (
            ax2,
            "hungarian_mmcs",
            "Hungarian Monosemantic Recovery (MMCS)",
            "Sparsity vs. Ground-Truth Feature Recovery",
        ),
    ]:
        ax.set_facecolor("#f8fafc")
        ax.grid(True, alpha=0.65, zorder=1)
        ax.axvline(
            true_l0,
            color="#64748b",
            linestyle=":",
            linewidth=1.5,
            zorder=2,
            label=f"True Ground-Truth $L_0^* = {true_l0:.2f}$",
        )

        for arch in ("L1-SAE", "TopK-SAE", "JumpReLU-SAE"):
            st = ARCH_STYLES[arch]
            arch_pts = sorted(
                [p for p in points if p["arch"] == arch],
                key=lambda p: float(p["l0"]),
            )
            xs = [float(p["l0"]) for p in arch_pts]
            ys = [float(p[y_key]) for p in arch_pts]

            ax.plot(
                xs,
                ys,
                color=st["color"],
                linestyle=st["ls"],
                linewidth=2.2,
                marker=st["marker"],
                markersize=7.5,
                markeredgecolor="white",
                markeredgewidth=0.9,
                label=st["label"],
                zorder=4,
            )

            # Annotate clean compact hyperparameter tags with explicit non-overlapping offsets
            offset_map = {
                ("fve", "L1-SAE", 0): (6, -12),
                ("fve", "L1-SAE", 2): (8, -12),
                ("fve", "L1-SAE", 4): (-26, -15),
                ("fve", "TopK-SAE", 0): (-26, 6),
                ("fve", "TopK-SAE", 2): (6, -14),
                ("fve", "TopK-SAE", 4): (5, 7),
                ("fve", "JumpReLU-SAE", 0): (7, -11),
                ("fve", "JumpReLU-SAE", 2): (-48, 8),
                ("fve", "JumpReLU-SAE", 4): (-42, 8),
                ("hungarian_mmcs", "L1-SAE", 0): (6, -15),
                ("hungarian_mmcs", "L1-SAE", 2): (4, -15),
                ("hungarian_mmcs", "L1-SAE", 4): (-24, -15),
                ("hungarian_mmcs", "TopK-SAE", 0): (5, -13),
                ("hungarian_mmcs", "TopK-SAE", 2): (5, 7),
                ("hungarian_mmcs", "TopK-SAE", 4): (6, 5),
                ("hungarian_mmcs", "JumpReLU-SAE", 0): (-22, 8),
                ("hungarian_mmcs", "JumpReLU-SAE", 2): (-48, -14),
                ("hungarian_mmcs", "JumpReLU-SAE", 4): (6, 5),
            }
            for idx_p, pt in enumerate(arch_pts):
                if idx_p in (0, len(arch_pts) // 2, len(arch_pts) - 1):
                    short_lbl = str(pt["param_label"]).replace("lambda0=", "λ₀=").replace("lambda=", "λ=")
                    dx, dy = offset_map.get((y_key, arch, idx_p), (5, 6))
                    ax.annotate(
                        short_lbl,
                        (float(pt["l0"]), float(pt[y_key])),
                        textcoords="offset points",
                        xytext=(dx, dy),
                        fontsize=7.7,
                        color=st["color"],
                        fontweight="bold",
                    )

        ax.set_xlabel("Active Latents per Sample ($L_0$ Sparsity)", fontweight="bold", color="#1e293b")
        ax.set_ylabel(y_label, fontweight="bold", color="#1e293b")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
        ax.set_xlim(0.4, 11.4)
        ax.set_ylim(min(0.45, min(float(p[y_key]) for p in points) - 0.06), 1.055)
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1")

    fig.suptitle(
        "Sparse Autoencoder Architecture Pareto Frontier ($m=24 \\to d=8 \\to n=48$ Latents)",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=1.01,
    )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    return save_path


def plot_purity_and_steering(payload: Dict[str, object], save_path: Path) -> Path:
    """Figure 3: Raw Polysemantic Neurons vs Monosemantic SAE Latents + Causal Steering Heatmap."""
    exp3: Dict[str, object] = payload["experiment3_steering_and_purity"]  # type: ignore[assignment]
    raw_neurons: List[Dict[str, object]] = exp3["raw_neurons"]  # type: ignore[assignment]
    sae_latents: List[Dict[str, object]] = exp3["sae_latents"]  # type: ignore[assignment]
    readout: Dict[str, object] = exp3["readout_model"]  # type: ignore[assignment]
    summary: Dict[str, object] = exp3["summary"]  # type: ignore[assignment]
    beh_names: List[str] = readout["behavior_names"]  # type: ignore[assignment]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.6), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.2]}
    )
    fig.patch.set_facecolor("#ffffff")

    # Left panel: Monosemanticity Purity Audit (Raw Neurons vs SAE Latents)
    ax1.set_facecolor("#f8fafc")
    ax1.grid(True, axis="y", alpha=0.65, zorder=1)

    raw_vals = sorted([float(r["purity"]) for r in raw_neurons], reverse=True)
    sae_vals = sorted([float(s["purity"]) for s in sae_latents], reverse=True)

    x_raw = np.arange(len(raw_vals))
    x_sae = np.arange(len(sae_vals)) + len(raw_vals) + 1.8

    ax1.bar(
        x_raw,
        raw_vals,
        color="#e11d48",
        alpha=0.85,
        edgecolor="#9f1239",
        linewidth=0.7,
        label=f"Raw Polysemantic Neurons ($d=8$, mean={summary['raw_neuron_mean_purity']:.2f})",
        zorder=3,
    )
    ax1.bar(
        x_sae,
        sae_vals,
        color="#0d9488",
        alpha=0.88,
        edgecolor="#115e59",
        linewidth=0.6,
        label=f"Matched SAE Latents ($m=24$, mean={summary['sae_latent_mean_purity']:.2f})",
        zorder=3,
    )

    ax1.axhline(
        float(summary["raw_neuron_mean_purity"]),
        xmin=0.02,
        xmax=0.28,
        color="#9f1239",
        ls="--",
        lw=1.4,
        zorder=4,
    )
    ax1.axhline(
        float(summary["sae_latent_mean_purity"]),
        xmin=0.31,
        xmax=0.98,
        color="#0f766e",
        ls="--",
        lw=1.4,
        zorder=4,
    )

    gain = float(summary["purity_gain_factor"])
    ax1.annotate(
        f"{gain:.1f}x Purity Gain",
        xy=(x_sae[1], float(summary["sae_latent_mean_purity"])),
        xytext=(0.4, 0.56),
        fontsize=9.6,
        fontweight="bold",
        color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.35", fc="#ccfbf1", ec="#0d9488", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.5, connectionstyle="arc3,rad=-0.12"),
        zorder=5,
    )

    ax1.set_xticks([np.mean(x_raw), np.mean(x_sae)])
    ax1.set_xticklabels(["Raw Residual Neurons\n($h_0 \\dots h_7$)", "Matched Monosemantic SAE Latents\n(24 Recovered Concepts)"])
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Monosemanticity Purity ($\\max_i r_i^2 / \\sum_i r_i^2$)", fontweight="bold", color="#1e293b")
    ax1.set_title("Neuron Polysemanticity vs. SAE Monosemanticity", fontsize=11.3, fontweight="bold", color="#0f172a", pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.4)

    # Right panel: Causal Activation Steering Heatmap (2 rep SAE latents per behavior vs 4 raw neurons)
    selected_rows: List[List[float]] = []
    row_labels: List[str] = []

    for b_idx in range(len(beh_names)):
        group_latents = [s for s in sae_latents if int(s["behavior_idx"]) == b_idx]
        group_latents.sort(key=lambda s: float(s["selectivity_ratio"]), reverse=True)
        for s in group_latents[:2]:
            selected_rows.append([float(v) for v in s["steer_delta_logits_alpha3"]])  # type: ignore[union-attr]
            row_labels.append(f"SAE: {s['concept_name']}")

    for r in raw_neurons[:4]:
        selected_rows.append([float(v) for v in r["steer_delta_logits_alpha3"]])  # type: ignore[union-attr]
        row_labels.append(f"Raw: {r['label']} (polysemantic)")

    mat = np.asarray(selected_rows, dtype=np.float64)
    vmax = max(1.0, float(np.max(np.abs(mat))))

    im = ax2.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax2.axhline(7.5, color="#0f172a", linewidth=2.0, linestyle="-")

    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            val = mat[r_i, c_i]
            txt_col = "white" if abs(val) > vmax * 0.55 else "#0f172a"
            ax2.text(
                c_i,
                r_i,
                f"{val:+.2f}",
                ha="center",
                va="center",
                fontsize=7.8,
                color=txt_col,
                fontweight="bold" if abs(val) > vmax * 0.45 else "normal",
            )

    ax2.set_xticks(range(len(beh_names)))
    ax2.set_xticklabels([b.replace(" ", "\n") for b in beh_names], fontsize=8.8, fontweight="bold")
    ax2.set_yticks(range(len(row_labels)))
    ax2.set_yticklabels(row_labels, fontsize=8.0)
    ax2.set_title(
        f"Causal Activation Steering ($\\alpha = +{exp3['steer_alpha_reference']:.1f}$, {exp3['champion_arch']})\n"
        f"Selectivity: {summary['sae_latent_mean_selectivity']:.1f}x vs Raw {summary['raw_neuron_mean_selectivity']:.1f}x "
        f"(-{summary['bleed_reduction_pct']:.0f}% bleed)",
        fontsize=10.5,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Behavioral Logit Shift $\\Delta \\ell$", fontsize=9.2)

    fig.suptitle(
        "Monosemantic Feature Audit & Surgical Causal Activation Steering",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=1.01,
    )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    return save_path


def plot_circuits_and_splitting(payload: Dict[str, object], save_path: Path) -> Path:
    """Figure 4: 2-Layer Causal Feature Circuit Faithfulness & Dictionary-Width Splitting."""
    exp4: Dict[str, object] = payload["experiment4_circuits_and_splitting"]  # type: ignore[assignment]
    circuit: Dict[str, object] = exp4["causal_circuit"]  # type: ignore[assignment]
    curve: List[Dict[str, object]] = circuit["faithfulness_curve"]  # type: ignore[assignment]
    csum: Dict[str, object] = circuit["model_summary"]  # type: ignore[assignment]

    width_exp: Dict[str, object] = exp4["width_splitting"]  # type: ignore[assignment]
    w_pts: List[Dict[str, object]] = width_exp["points"]  # type: ignore[assignment]
    n_true = int(width_exp["n_true_concepts"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    # Left panel: Circuit Path-Patching Faithfulness (Top-K Sparse Circuit vs Random Edges)
    ax1.set_facecolor("#f8fafc")
    ax1.grid(True, alpha=0.65, zorder=1)

    pcts = np.array([float(p["edge_pct"]) for p in curve])
    r2_top = np.array([float(p["topk_faithfulness_r2"]) for p in curve])
    r2_rnd = np.array([float(p["random_faithfulness_r2_mean"]) for p in curve])
    r2_rnd_std = np.array([float(p["random_faithfulness_r2_std"]) for p in curve])
    kl_top = np.array([float(p["topk_kl_nats"]) for p in curve])

    ax1.fill_between(
        pcts,
        r2_rnd,
        r2_top,
        color="#0d9488",
        alpha=0.10,
        zorder=2,
    )
    ax1.fill_between(
        pcts,
        np.clip(r2_rnd - r2_rnd_std, -0.05, 1.05),
        np.clip(r2_rnd + r2_rnd_std, -0.05, 1.05),
        color="#e11d48",
        alpha=0.14,
        zorder=2,
    )
    ax1.plot(
        pcts,
        r2_top,
        color="#0d9488",
        lw=2.5,
        marker="s",
        markersize=7.0,
        markeredgecolor="white",
        markeredgewidth=0.9,
        label="Top-K Causal Attribution Circuit",
        zorder=4,
    )
    ax1.plot(
        pcts,
        r2_rnd,
        color="#e11d48",
        lw=2.1,
        ls="--",
        marker="o",
        markersize=6.2,
        markeredgecolor="white",
        markeredgewidth=0.8,
        label="Random-Edge Ablation Baseline (±1σ)",
        zorder=3,
    )

    # Annotate sparse sweet spot at 25% edges
    idx_25 = int(np.argmin(np.abs(pcts - 25.0)))
    gap_25 = r2_top[idx_25] - r2_rnd[idx_25]
    ax1.annotate(
        f"Top 25% edges:\n$R^2 = {r2_top[idx_25]:.3f}$ (KL = {kl_top[idx_25]:.3f})\n+{gap_25:.2f} over random",
        xy=(pcts[idx_25], r2_top[idx_25]),
        xytext=(31.0, 0.67),
        fontsize=8.5,
        fontweight="bold",
        color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.38", fc="#ccfbf1", ec="#0d9488", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.4, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )

    ax1.set_xlim(0.0, 105.0)
    ax1.set_ylim(-0.04, 1.06)
    ax1.set_xlabel("Retained Circuit Edges (% of Active Attribution Graph)", fontweight="bold", color="#1e293b")
    ax1.set_ylabel("Path-Patching Faithfulness ($R^2$ vs. Full Model)", fontweight="bold", color="#1e293b")
    ax1.set_title(
        f"2-Layer Causal Circuit Path Patching ({csum['n_active_circuit_edges']} Active Edges)",
        fontsize=11.0,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    # Right panel: Dictionary-Width Feature Splitting & FVE/MMCS Scaling (n = 16..72)
    ax2.set_facecolor("#f8fafc")
    ax2.grid(True, axis="y", alpha=0.60, zorder=1)

    widths = [int(p["n_latents"]) for p in w_pts]
    x_pos = np.arange(len(widths))
    split_latents = [int(p["total_split_latents"]) for p in w_pts]
    split_concepts = [int(p["split_concepts_count"]) for p in w_pts]
    fves = [float(p["fve"]) for p in w_pts]
    mmcs_vals = [float(p["hungarian_mmcs"]) for p in w_pts]

    bars = ax2.bar(
        x_pos,
        split_latents,
        width=0.52,
        color="#6366f1",
        alpha=0.28,
        edgecolor="#4f46e5",
        linewidth=1.2,
        label="Excess Split Latents ($\\cos \\geq 0.70$ to parent)",
        zorder=2,
    )
    for bar, s_lat, s_con in zip(bars, split_latents, split_concepts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.45,
            f"+{s_lat}\n({s_con}c)",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#3730a3",
            bbox=dict(boxstyle="round,pad=0.12", fc="#f8fafc", ec="none", alpha=0.88),
            zorder=4,
        )

    # Vertical dashed marker at exact concept count n = m = 24
    if n_true in widths:
        true_pos = widths.index(n_true)
        ax2.axvline(true_pos, color="#d97706", ls=":", lw=1.6, zorder=3)
        ax2.text(
            true_pos - 0.10,
            11.8,
            f"True $m={n_true}$",
            ha="right",
            fontsize=8.3,
            fontweight="bold",
            color="#b45309",
        )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"n={w}\n({w/8:.1f}×d)" for w in widths], fontsize=8.8)
    ax2.set_ylim(0, max(split_latents + [12]) * 1.56)
    ax2.set_xlabel("SAE Dictionary Width ($n_{\\mathrm{latents}}$, TopK $k=2$)", fontweight="bold", color="#1e293b")
    ax2.set_ylabel("Excess Split Latents (Bars)", fontweight="bold", color="#4338ca")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color("#334155")
    ax2_r.plot(
        x_pos,
        fves,
        color="#2563eb",
        lw=2.3,
        marker="s",
        markersize=6.8,
        markeredgecolor="white",
        markeredgewidth=0.9,
        label="FVE ($R^2$)",
        zorder=5,
    )
    ax2_r.plot(
        x_pos,
        mmcs_vals,
        color="#0d9488",
        lw=2.3,
        marker="^",
        markersize=7.2,
        markeredgecolor="white",
        markeredgewidth=0.9,
        label="Hungarian MMCS",
        zorder=5,
    )
    ax2_r.set_ylim(0.58, 1.075)
    ax2_r.set_ylabel("FVE ($R^2$) & Hungarian MMCS (Lines)", fontweight="bold", color="#0f766e")

    # Combined clean legend in clear upper-left whitespace
    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=7.9,
    )
    ax2.set_title(
        "Dictionary-Width Scaling: Feature Splitting vs. Recovery",
        fontsize=11.0,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )

    fig.suptitle(
        "2-Layer Causal Feature Circuits & Dictionary-Width Feature Splitting ($m=24 \\to d=8$)",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=1.01,
    )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    return save_path


def generate_all_figures(payload: Dict[str, object], figures_dir: Path) -> List[Path]:
    """Render all 4 publication-grade 300-DPI PNG figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    figs = [
        plot_superposition_polytopes(payload, figures_dir / "fig1_superposition_polytopes.png"),
        plot_sae_pareto_frontier(payload, figures_dir / "fig2_sae_pareto_frontier.png"),
        plot_purity_and_steering(payload, figures_dir / "fig3_purity_and_steering.png"),
    ]
    if "experiment4_circuits_and_splitting" in payload:
        figs.append(
            plot_circuits_and_splitting(payload, figures_dir / "fig4_circuits_and_splitting.png")
        )
    return figs
