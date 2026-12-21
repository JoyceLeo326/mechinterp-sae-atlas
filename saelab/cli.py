"""Command-line interface for saelab."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from .experiments import run_full_suite, run_gradcheck_suite
from .plotting import generate_all_figures


def _cmd_gradcheck(args: argparse.Namespace) -> int:
    report = run_gradcheck_suite(seed=args.seed)
    print("=== saelab Analytical Gradient Check (Central Finite Differences) ===")
    for arch, res in report["checks"].items():  # type: ignore[union-attr]
        status = "PASS" if res["passed"] else "FAIL"
        print(
            f"[{status}] {arch:14s} | max_abs_err={res['max_abs_err']:.3e} "
            f"| max_rel_err={res['max_rel_err']:.3e} (tol={res['tolerance']:.1e})"
        )
        for pname, perr in res["per_param"].items():
            print(
                f"       - {pname:22s}: abs={perr['max_abs_err']:.3e}, rel={perr['max_rel_err']:.3e}"
            )
    return 0 if report["all_passed"] else 1


def _cmd_run(args: argparse.Namespace) -> int:
    root = Path(args.output_dir).resolve()
    print(f"Running mechinterp-sae-atlas full experiment suite (seed={args.seed})...")
    payload = run_full_suite(output_dir=root, export_web=args.export_web, seed=args.seed)

    meta = payload["meta"]
    exp1 = payload["experiment1_superposition"]
    exp2 = payload["experiment2_sae_pareto"]
    exp3 = payload["experiment3_steering_and_purity"]

    print(
        f"Completed in {meta['runtime_seconds']}s | gradcheck_all_passed={meta['gradcheck_all_passed']}"
    )
    print("\n[Experiment 1: Superposition Polytopes (m=5 -> d=2)]")
    for reg in exp1["regimes"]:  # type: ignore[index]
        print(
            f"  S={reg['sparsity']:.2f} | active={reg['active_feature_count']}/5 "
            f"| D_avg={reg['mean_active_dimensionality']:.3f} "
            f"| interf={reg['total_interference']:.3f} | {reg['label']}"
        )

    print(
        f"\n[Experiment 2: SAE Pareto Benchmark (m={exp2['n_concepts']} -> d={exp2['d_in']} "
        f"-> n={exp2['n_latents']}, true L0*={exp2['true_l0']:.2f})]"
    )
    for arch, pt in exp2["best_by_arch"].items():  # type: ignore[union-attr]
        print(
            f"  Best {arch:13s} ({pt['param_label']:12s}) | L0={pt['l0']:.2f} "
            f"| FVE={pt['fve']:.4f} | MMCS={pt['hungarian_mmcs']:.4f} "
            f"| >=0.90: {pt['recovered_above_90']}/24 | dead={pt['dead_pct']:.1f}%"
        )

    s = exp3["summary"]
    print(f"\n[Experiment 3: Purity & Causal Steering ({exp3['champion_run_id']})]")
    print(
        f"  Purity:      Raw={s['raw_neuron_mean_purity']:.3f} -> SAE={s['sae_latent_mean_purity']:.3f} "
        f"({s['purity_gain_factor']:.2f}x gain)"
    )
    print(
        f"  Selectivity: Raw={s['raw_neuron_mean_selectivity']:.2f}x -> SAE={s['sae_latent_mean_selectivity']:.2f}x "
        f"({s['selectivity_gain_factor']:.2f}x gain, -{s['bleed_reduction_pct']:.1f}% off-target bleed)"
    )
    print(f"  Zero-Ablation Mean Target Logit Drop: {s['mean_zero_ablation_target_drop']:+.4f}")

    if "experiment4_circuits_and_splitting" in payload:
        exp4 = payload["experiment4_circuits_and_splitting"]
        cs = exp4["causal_circuit"]["model_summary"]
        print(
            f"\n[Experiment 4A: 2-Layer Causal Feature Circuit (net R2={cs['net_eval_r2']:.4f}, "
            f"L2-SAE FVE={cs['sae_l2_fve']:.4f}, active edges={cs['n_active_circuit_edges']})]"
        )
        print(
            f"  Top 15% edges: R2={cs['faithfulness_r2_at_15pct']:.4f} vs Random={cs['random_r2_at_15pct']:.4f} | "
            f"Top 25% edges: R2={cs['faithfulness_r2_at_25pct']:.4f} vs Random={cs['random_r2_at_25pct']:.4f} "
            f"(KL={cs['kl_at_25pct']:.4f}) | 100% edges: R2={cs['faithfulness_r2_at_100pct']:.4f}"
        )
        print("\n[Experiment 4B: Dictionary-Width Feature Splitting Sweep (n in 16..72)]")
        for pt in exp4["width_splitting"]["points"]:
            print(
                f"  n={pt['n_latents']:2d} | FVE={pt['fve']:.4f} | MMCS={pt['hungarian_mmcs']:.4f} "
                f"| >=0.95: {pt['recovered_above_95']:2d}/24 | split_concepts={pt['split_concepts_count']:2d} "
                f"| split_latents=+{pt['total_split_latents']:2d} | util={pt['utilization_pct']:5.1f}%"
            )

    if args.plots:
        figs = generate_all_figures(payload, root / "figures")
        print("\nGenerated 300-DPI figures:")
        for p in figs:
            print(f"  - {p}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="saelab",
        description="mechinterp-sae-atlas: Superposition, Sparse Autoencoders & Causal Steering Lab",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gc = sub.add_parser("gradcheck", help="Verify exact analytical SAE gradients via finite differences")
    p_gc.add_argument("--seed", type=int, default=7, help="Random seed for gradient check")
    p_gc.set_defaults(func=_cmd_gradcheck)

    p_run = sub.add_parser("run", help="Run all 4 experiments, export telemetry, and optionally render figures")
    p_run.add_argument("--seed", type=int, default=42, help="Global random seed")
    p_run.add_argument("--output-dir", type=str, default=".", help="Repository root for outputs")
    p_run.add_argument("--plots", action="store_true", help="Render 300-DPI figures in figures/")
    p_run.add_argument(
        "--export-web",
        action="store_true",
        help="Export compact browser telemetry to data/sae_atlas_data.json",
    )
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
