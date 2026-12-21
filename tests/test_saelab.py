"""Comprehensive unit & integration test suite for mechinterp-sae-atlas (saelab)."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import numpy as np

from saelab.circuits import (
    TwoLayerPolysemanticNet,
    compute_causal_feature_circuit,
    run_width_splitting_sweep,
)
from saelab.cli import main as cli_main
from saelab.metrics import (
    activation_shrinkage_ratio,
    causal_steering_intervention,
    dead_latent_fraction,
    fraction_variance_explained,
    l0_sparsity,
    match_dictionary_atoms,
    mean_max_cosine_similarity,
    monosemanticity_purity,
    raw_neuron_steering_intervention,
    zero_ablation_intervention,
)
from saelab.sae import (
    JumpReLUSparseAutoencoder,
    L1SparseAutoencoder,
    TopKSparseAutoencoder,
    numerical_gradient_check,
)
from saelab.superposition import (
    AdamOptimizer,
    PolysemanticResidualSimulator,
    ToySuperpositionModel,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestSuperposition(unittest.TestCase):
    """Tests for Toy Models of Superposition and the Polysemantic Residual Simulator."""

    def test_superposition_loss_decreases_with_training(self) -> None:
        model = ToySuperpositionModel(n_features=5, n_hidden=2, seed=11)
        hist = model.train(sparsity=0.90, steps=600, batch_size=128, lr=0.03, seed=22)
        self.assertLess(hist["final_loss"], hist["initial_loss"] * 0.5)

    def test_superposition_exact_analytical_gradient_check(self) -> None:
        model = ToySuperpositionModel(n_features=5, n_hidden=2, seed=19)
        rng = np.random.default_rng(19)
        x = model.sample_batch(16, sparsity=0.5, rng=rng)
        _, grads = model.loss_and_grads(x)

        eps = 1e-6
        for name, arr in [("W", model.W), ("b", model.b)]:
            num = np.zeros_like(arr)
            it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = float(arr[idx])
                arr[idx] = orig + eps
                lp, _ = model.loss_and_grads(x)
                arr[idx] = orig - eps
                lm, _ = model.loss_and_grads(x)
                arr[idx] = orig
                num[idx] = (lp - lm) / (2.0 * eps)
                it.iternext()
            max_err = float(np.max(np.abs(grads[name] - num)))
            self.assertLess(max_err, 1e-5, f"Superposition grad mismatch on {name}: {max_err}")

    def test_superposition_dense_vs_sparse_interference(self) -> None:
        dense = ToySuperpositionModel(n_features=5, n_hidden=2, importance_decay=0.86, seed=42)
        dense.train(sparsity=0.0, steps=1500, batch_size=256, lr=0.025, seed=100)

        sparse = ToySuperpositionModel(n_features=5, n_hidden=2, importance_decay=0.96, seed=42)
        sparse.train(sparsity=0.96, steps=1800, batch_size=256, lr=0.025, seed=101)

        self.assertEqual(dense.active_feature_count(0.35), 2)
        self.assertLess(dense.total_interference(), 0.10)
        self.assertGreaterEqual(sparse.active_feature_count(0.35), 4)
        self.assertGreater(sparse.total_interference(), 2.0)

    def test_superposition_dimensionality_metric_bounds(self) -> None:
        model = ToySuperpositionModel(n_features=5, n_hidden=2, seed=7)
        # Regular pentagon on unit circle has exact theoretical D_i = 2/5 = 0.40
        angles = np.linspace(0, 2 * np.pi, 5, endpoint=False)
        model.W = np.vstack([np.cos(angles), np.sin(angles)])
        dims = model.feature_dimensionalities()
        np.testing.assert_allclose(dims, np.full(5, 0.4), atol=1e-6)

    def test_polysemantic_simulator_dimensions_and_probe_r2(self) -> None:
        sim = PolysemanticResidualSimulator(n_features=24, n_hidden=8, sparsity=0.92, seed=42)
        self.assertEqual(sim.W_true.shape, (8, 24))
        norms = np.linalg.norm(sim.W_true, axis=0)
        np.testing.assert_allclose(norms, np.ones(24), atol=1e-6)
        self.assertLess(sim.max_mutual_coherence(), 0.65)

        ds = sim.sample(1024, seed=99)
        W_p, b_p, r2 = sim.fit_readout_probe(ds)
        self.assertEqual(W_p.shape, (4, 8))
        self.assertEqual(b_p.shape, (4,))
        self.assertTrue(np.all(r2 > 0.95), f"Expected readout R^2 > 0.95, got {r2}")


class TestSparseAutoencoders(unittest.TestCase):
    """Tests for L1, TopK, and JumpReLU SAE invariants, gradients, and resampling."""

    def setUp(self) -> None:
        self.rng = np.random.default_rng(123)
        self.h_small = self.rng.normal(0.0, 1.0, size=(12, 6))
        self.sim = PolysemanticResidualSimulator(sparsity=0.92, seed=42)
        self.train_ds = self.sim.sample(2048, seed=101)
        self.eval_ds = self.sim.sample(512, seed=202)

    def test_l1_sae_decoder_unit_norm_after_fit(self) -> None:
        sae = L1SparseAutoencoder(d_in=8, n_latents=32, l1_coeff=0.4, seed=1)
        sae.fit(self.train_ds.h, steps=120, batch_size=128, lr=5e-3, resample_steps=(60,))
        norms = np.linalg.norm(sae.W_dec, axis=0)
        self.assertLess(float(np.max(np.abs(norms - 1.0))), 1e-6)

    def test_topk_sae_decoder_unit_norm_after_fit(self) -> None:
        sae = TopKSparseAutoencoder(d_in=8, n_latents=32, k=3, seed=2)
        sae.fit(self.train_ds.h, steps=120, batch_size=128, lr=5e-3, resample_steps=(60,))
        norms = np.linalg.norm(sae.W_dec, axis=0)
        self.assertLess(float(np.max(np.abs(norms - 1.0))), 1e-6)

    def test_jumprelu_sae_decoder_unit_norm_after_fit(self) -> None:
        sae = JumpReLUSparseAutoencoder(d_in=8, n_latents=32, l0_coeff=0.06, seed=3)
        sae.fit(self.train_ds.h, steps=120, batch_size=128, lr=5e-3, resample_steps=(40,))
        norms = np.linalg.norm(sae.W_dec, axis=0)
        self.assertLess(float(np.max(np.abs(norms - 1.0))), 1e-6)
        self.assertTrue(np.all(sae.threshold >= sae.min_threshold - 1e-9))

    def test_topk_enforces_exact_l0_equal_k_on_every_sample(self) -> None:
        for k in (1, 3, 5):
            sae = TopKSparseAutoencoder(d_in=6, n_latents=16, k=k, seed=10 + k)
            z = sae.encode(self.h_small)
            per_sample_l0 = np.sum(np.abs(z) > 1e-12, axis=-1)
            np.testing.assert_array_equal(per_sample_l0, np.full(self.h_small.shape[0], k))

    def test_jumprelu_strictly_zeroes_preactivations_at_or_below_threshold(self) -> None:
        sae = JumpReLUSparseAutoencoder(d_in=6, n_latents=12, init_threshold=0.5, seed=9)
        _, a = sae.pre_activations(self.h_small)
        # Force exact equality boundary a[0, 0] == theta[0]
        theta = sae.threshold
        sae.b_enc[0] += theta[0] - a[0, 0]
        _, a2 = sae.pre_activations(self.h_small)
        z = sae.encode(self.h_small)

        below_or_eq = a2 <= theta[None, :]
        above = a2 > theta[None, :]
        self.assertTrue(np.all(z[below_or_eq] == 0.0))
        self.assertEqual(float(z[0, 0]), 0.0)
        np.testing.assert_allclose(z[above], a2[above], atol=1e-12)

    def test_l1_sae_numerical_gradient_check(self) -> None:
        sae = L1SparseAutoencoder(d_in=6, n_latents=12, l1_coeff=0.2, seed=4)
        res = numerical_gradient_check(sae, self.h_small, eps=1e-6, tol=1e-5)
        self.assertTrue(res["passed"], f"L1 gradcheck failed: {res}")

    def test_topk_sae_numerical_gradient_check(self) -> None:
        sae = TopKSparseAutoencoder(d_in=6, n_latents=12, k=3, seed=5)
        res = numerical_gradient_check(sae, self.h_small, eps=1e-6, tol=1e-5)
        self.assertTrue(res["passed"], f"TopK gradcheck failed: {res}")

    def test_jumprelu_sae_numerical_gradient_check_and_ste_cdf(self) -> None:
        sae = JumpReLUSparseAutoencoder(
            d_in=6, n_latents=12, l0_coeff=0.05, bandwidth=0.10, init_threshold=0.2, seed=6
        )
        res = numerical_gradient_check(sae, self.h_small, eps=1e-6, tol=1e-5)
        self.assertTrue(res["passed"], f"JumpReLU gradcheck failed: {res}")
        self.assertIn("log_threshold_ste_cdf", res["per_param"])

    def test_dead_latent_resampling_revives_and_keeps_unit_norm(self) -> None:
        sae = L1SparseAutoencoder(d_in=8, n_latents=20, l1_coeff=0.1, seed=8)
        opt = AdamOptimizer(lr=1e-2)
        # Force latents 0..3 dead via huge negative bias
        sae.b_enc[:4] = -100.0
        n_res = sae.resample_dead_latents(
            self.train_ds.h[:256], np.array([0, 1, 2, 3]), opt, np.random.default_rng(8)
        )
        self.assertEqual(n_res, 4)
        np.testing.assert_allclose(sae.b_enc[:4], np.zeros(4), atol=1e-12)
        norms = np.linalg.norm(sae.W_dec, axis=0)
        self.assertLess(float(np.max(np.abs(norms - 1.0))), 1e-6)

    def test_l1_sparsity_decreases_with_higher_lambda(self) -> None:
        low = L1SparseAutoencoder(d_in=8, n_latents=32, l1_coeff=0.1, seed=21)
        high = L1SparseAutoencoder(d_in=8, n_latents=32, l1_coeff=1.2, seed=21)
        low.fit(self.train_ds.h, steps=350, batch_size=256, lr=7e-3, resample_steps=())
        high.fit(self.train_ds.h, steps=350, batch_size=256, lr=7e-3, resample_steps=())
        l0_low = l0_sparsity(low.encode(self.eval_ds.h))
        l0_high = l0_sparsity(high.encode(self.eval_ds.h))
        self.assertLess(l0_high, l0_low)

    def test_topk_reconstruction_fve_improves_significantly(self) -> None:
        sae = TopKSparseAutoencoder(d_in=8, n_latents=48, k=2, seed=31)
        h_init, _ = sae.forward(self.eval_ds.h)
        fve_before = fraction_variance_explained(self.eval_ds.h, h_init)
        sae.fit(self.train_ds.h, steps=600, batch_size=256, lr=7e-3, resample_steps=(250,))
        h_after, _ = sae.forward(self.eval_ds.h)
        fve_after = fraction_variance_explained(self.eval_ds.h, h_after)
        self.assertGreater(fve_after, fve_before + 0.25)
        self.assertGreater(fve_after, 0.70)


class TestMetricsAndCausalSteering(unittest.TestCase):
    """Tests for interpretability metrics, monosemantic purity, and causal interventions."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.sim = PolysemanticResidualSimulator(sparsity=0.92, behavior_alignment=0.56, seed=42)
        cls.train_ds = cls.sim.sample(4096, seed=101)
        cls.eval_ds = cls.sim.sample(1024, seed=202)
        cls.sim.fit_readout_probe(cls.train_ds)
        cls.sae = TopKSparseAutoencoder(d_in=8, n_latents=48, k=2, seed=55)
        cls.sae.fit(cls.train_ds.h, steps=1200, batch_size=256, lr=7e-3, resample_steps=(300, 700))

    def test_metrics_identity_properties(self) -> None:
        h = self.eval_ds.h
        self.assertAlmostEqual(fraction_variance_explained(h, h), 1.0, places=6)
        self.assertAlmostEqual(activation_shrinkage_ratio(h, h * 0.5), 0.5, places=6)
        self.assertAlmostEqual(
            mean_max_cosine_similarity(self.sim.W_true, self.sim.W_true), 1.0, places=6
        )
        z_dummy = np.zeros((10, 4))
        z_dummy[:, :2] = 1.0
        self.assertAlmostEqual(dead_latent_fraction(z_dummy), 0.5, places=6)
        self.assertAlmostEqual(l0_sparsity(z_dummy), 2.0, places=6)

    def test_sae_latents_strictly_exceed_raw_neurons_in_purity(self) -> None:
        raw_pur = monosemanticity_purity(self.eval_ds.h, self.eval_ds.x_true)
        z_eval = self.sae.encode(self.eval_ds.h)
        sae_pur = monosemanticity_purity(z_eval, self.eval_ds.x_true)
        match = match_dictionary_atoms(self.sae.W_dec, self.sim.W_true)
        matched_latents = [int(p["latent_idx"]) for p in match["matched_pairs"]]
        matched_mean = float(np.mean([sae_pur["per_unit"][j]["purity"] for j in matched_latents]))

        self.assertGreater(matched_mean, raw_pur["mean_purity"] * 2.5)
        self.assertGreater(matched_mean, 0.70)

    def test_causal_steering_monotonically_shifts_target_logit(self) -> None:
        assert self.sim.readout_W is not None and self.sim.readout_b is not None
        match = match_dictionary_atoms(self.sae.W_dec, self.sim.W_true)
        pair = match["matched_pairs"][0]
        c_idx = int(pair["concept_idx"])
        l_idx = int(pair["latent_idx"])
        beh_idx = int(self.sim.concept_behavior_idx[c_idx])
        sign = float(pair["sign"])
        if float(self.sim.readout_W[beh_idx] @ (self.sae.W_dec[:, l_idx] * sign)) < 0:
            sign = -sign

        alphas = [-3.0, -1.0, 0.0, 1.0, 3.0]
        shifts = [
            causal_steering_intervention(
                self.sae,
                self.eval_ds.h,
                self.sim.readout_W,
                latent_idx=l_idx,
                alpha=a,
                readout_b=self.sim.readout_b,
                target_behavior_idx=beh_idx,
                sign=sign,
            )["target_shift"]
            for a in alphas
        ]
        for prev, nxt in zip(shifts, shifts[1:]):
            self.assertGreater(nxt, prev)
        self.assertAlmostEqual(shifts[2], 0.0, places=6)

    def test_sae_steering_beats_raw_neuron_selectivity(self) -> None:
        assert self.sim.readout_W is not None and self.sim.readout_b is not None
        match = match_dictionary_atoms(self.sae.W_dec, self.sim.W_true)
        sae_sels = []
        for pair in match["matched_pairs"]:
            beh_i = int(self.sim.concept_behavior_idx[int(pair["concept_idx"])])
            res = causal_steering_intervention(
                self.sae,
                self.eval_ds.h,
                self.sim.readout_W,
                latent_idx=int(pair["latent_idx"]),
                alpha=3.0,
                readout_b=self.sim.readout_b,
                target_behavior_idx=beh_i,
                sign=float(pair["sign"]),
            )
            sae_sels.append(float(res["selectivity_ratio"]))

        raw_sels = []
        for r in range(8):
            dom_beh = int(np.argmax(np.abs(self.sim.readout_W[:, r])))
            res = raw_neuron_steering_intervention(
                self.eval_ds.h,
                self.sim.readout_W,
                neuron_idx=r,
                alpha=3.0,
                readout_b=self.sim.readout_b,
                target_behavior_idx=dom_beh,
            )
            raw_sels.append(float(res["selectivity_ratio"]))

        self.assertGreater(float(np.mean(sae_sels)), float(np.mean(raw_sels)) * 3.0)

    def test_zero_ablation_reduces_target_logit_on_active_samples(self) -> None:
        assert self.sim.readout_W is not None and self.sim.readout_b is not None
        match = match_dictionary_atoms(self.sae.W_dec, self.sim.W_true)
        drops = []
        for pair in match["matched_pairs"]:
            beh_i = int(self.sim.concept_behavior_idx[int(pair["concept_idx"])])
            abl = zero_ablation_intervention(
                self.sae,
                self.eval_ds.h,
                self.sim.readout_W,
                latent_idx=int(pair["latent_idx"]),
                readout_b=self.sim.readout_b,
                target_behavior_idx=beh_i,
            )
            if abl["n_active_samples"] > 0:
                drops.append(float(abl["target_drop_active"]))
        self.assertGreater(len(drops), 16)
        self.assertLess(float(np.mean(drops)), -0.25)


class TestCircuitsAndWidthSplitting(unittest.TestCase):
    """Tests for v2.0 2-layer causal feature circuits, path patching, and width splitting."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.sim = PolysemanticResidualSimulator(sparsity=0.92, behavior_alignment=0.56, seed=42)
        cls.train_ds = cls.sim.sample(4096, seed=101)
        cls.eval_ds = cls.sim.sample(1024, seed=202)
        cls.net = TwoLayerPolysemanticNet(d_in=8, d_mlp=16, n_outputs=4, seed=77)
        cls.y_train = cls.net.build_compositional_targets(cls.train_ds.y_behavior)
        cls.y_eval = cls.net.build_compositional_targets(cls.eval_ds.y_behavior)
        cls.net.fit(cls.train_ds.h, cls.y_train, steps=700, batch_size=256, lr=8e-3, seed=78)

        cls.sae_l1 = TopKSparseAutoencoder(d_in=8, n_latents=48, k=2, seed=79)
        cls.sae_l1.fit(cls.train_ds.h, steps=1000, batch_size=256, lr=7e-3, resample_steps=(300, 650))

        _, h2_train = cls.net.forward(cls.train_ds.h)
        cls.sae_l2 = TopKSparseAutoencoder(d_in=8, n_latents=32, k=2, seed=80)
        cls.sae_l2.fit(h2_train, steps=1000, batch_size=256, lr=7e-3, resample_steps=(300, 650))

        cls.circuit = compute_causal_feature_circuit(
            net=cls.net,
            sae_l1=cls.sae_l1,
            sae_l2=cls.sae_l2,
            sim=cls.sim,
            eval_ds=cls.eval_ds,
            seed=42,
        )

    def test_two_layer_net_exact_analytical_gradient_check(self) -> None:
        net = TwoLayerPolysemanticNet(d_in=6, d_mlp=10, n_outputs=4, seed=13)
        rng = np.random.default_rng(13)
        h = rng.normal(0.0, 1.0, size=(10, 6))
        y = rng.normal(0.0, 1.0, size=(10, 4))
        _, grads = net.loss_and_grads(h, y, weight_decay=1e-3)

        eps = 1e-6
        for name, arr in net.params_dict().items():
            num = np.zeros_like(arr)
            it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = float(arr[idx])
                arr[idx] = orig + eps
                lp, _ = net.loss_and_grads(h, y, weight_decay=1e-3)
                arr[idx] = orig - eps
                lm, _ = net.loss_and_grads(h, y, weight_decay=1e-3)
                arr[idx] = orig
                num[idx] = (lp - lm) / (2.0 * eps)
                it.iternext()
            err = float(np.max(np.abs(grads[name] - num)))
            self.assertLess(err, 1e-5, f"TwoLayerNet gradcheck failed on {name}: {err}")

    def test_two_layer_net_jacobian_matches_finite_differences(self) -> None:
        h_probe = self.eval_ds.h[:8].copy()
        J_ana = self.net.local_jacobian_l2_wrt_l1(h_probe)
        self.assertEqual(J_ana.shape, (8, 8, 8))

        eps = 1e-6
        J_num = np.zeros_like(J_ana)
        for col in range(8):
            h_p = h_probe.copy()
            h_m = h_probe.copy()
            h_p[:, col] += eps
            h_m[:, col] -= eps
            _, h2_p = self.net.forward(h_p)
            _, h2_m = self.net.forward(h_m)
            J_num[:, :, col] = (h2_p - h2_m) / (2.0 * eps)

        max_err = float(np.max(np.abs(J_ana - J_num)))
        self.assertLess(max_err, 1e-5)

    def test_two_layer_net_fits_compositional_targets(self) -> None:
        logits, _ = self.net.forward(self.eval_ds.h)
        r2 = fraction_variance_explained(self.y_eval, logits)
        self.assertGreater(r2, 0.95)

    def test_causal_circuit_full_edges_exact_faithfulness_parity(self) -> None:
        curve = self.circuit["faithfulness_curve"]
        full_pt = curve[-1]
        self.assertAlmostEqual(float(full_pt["edge_fraction"]), 1.0, places=4)
        self.assertGreaterEqual(float(full_pt["topk_faithfulness_r2"]), 0.9999)
        self.assertLessEqual(float(full_pt["topk_kl_nats"]), 1e-4)

    def test_causal_circuit_sparse_topk_strictly_beats_random_edges(self) -> None:
        curve = self.circuit["faithfulness_curve"]
        for target_pct in (15.0, 25.0):
            pt = next(p for p in curve if abs(float(p["edge_pct"]) - target_pct) < 1e-3)
            self.assertGreater(
                float(pt["topk_faithfulness_r2"]),
                float(pt["random_faithfulness_r2_mean"]) + 0.30,
            )
            self.assertLess(
                float(pt["topk_kl_nats"]),
                float(pt["random_kl_nats_mean"]),
            )

    def test_width_splitting_sweep_fve_and_splitting_scaling(self) -> None:
        ws = run_width_splitting_sweep(
            sim=self.sim,
            train_ds=self.train_ds,
            eval_ds=self.eval_ds,
            widths=(16, 24, 48, 72),
            k=2,
            steps=900,
            seed=42,
        )
        pts = ws["points"]
        self.assertEqual([p["n_latents"] for p in pts], [16, 24, 48, 72])
        self.assertGreater(float(pts[-1]["fve"]), float(pts[0]["fve"]))
        self.assertGreater(float(pts[-1]["hungarian_mmcs"]), 0.95)
        self.assertGreaterEqual(int(pts[-1]["total_split_latents"]), int(pts[1]["total_split_latents"]))

    def test_causal_circuit_graph_structure_and_rank_ordering(self) -> None:
        graph = self.circuit["graph"]
        node_ids = {
            nd["id"]
            for col in ("l1_nodes", "l2_nodes", "out_nodes")
            for nd in graph[col]
        }
        edges = graph["edges"]
        self.assertGreater(len(edges), 20)
        for idx, edge in enumerate(edges):
            self.assertIn(edge["source"], node_ids)
            self.assertIn(edge["target"], node_ids)
            self.assertEqual(edge["rank"], idx + 1)
            if idx > 0:
                self.assertGreaterEqual(
                    float(edges[idx - 1]["attribution_score"]),
                    float(edge["attribution_score"]),
                )


class TestExportsCLIAndWebExplorer(unittest.TestCase):
    """Integrity checks for generated JSON telemetry, PNG figures, CLI, and web DOM."""

    def test_web_export_json_schema_and_steering_vectors(self) -> None:
        web_path = REPO_ROOT / "data" / "sae_atlas_data.json"
        res_path = REPO_ROOT / "results" / "sae_benchmark.json"
        self.assertTrue(web_path.exists(), "data/sae_atlas_data.json missing")
        self.assertTrue(res_path.exists(), "results/sae_benchmark.json missing")

        data = json.loads(web_path.read_text(encoding="utf-8"))
        self.assertTrue(data["meta"]["gradcheck_all_passed"])
        self.assertEqual(len(data["experiment1_superposition"]["regimes"]), 4)
        self.assertEqual(len(data["experiment2_sae_pareto"]["points"]), 15)

        exp3 = data["experiment3_steering_and_purity"]
        self.assertEqual(len(exp3["sae_latents"]), 24)
        self.assertEqual(len(exp3["raw_neurons"]), 8)
        self.assertEqual(len(exp3["readout_model"]["readout_W"]), 4)
        self.assertEqual(len(exp3["readout_model"]["readout_W"][0]), 8)
        for lat in exp3["sae_latents"]:
            norm = float(np.linalg.norm(lat["steering_vector"]))
            self.assertAlmostEqual(norm, 1.0, places=4)

        self.assertIn("experiment4_circuits_and_splitting", data)
        exp4 = data["experiment4_circuits_and_splitting"]
        self.assertEqual(len(exp4["causal_circuit"]["faithfulness_curve"]), 8)
        self.assertEqual(len(exp4["width_splitting"]["points"]), 5)
        self.assertGreater(len(exp4["causal_circuit"]["graph"]["edges"]), 40)
        self.assertEqual(len(exp4["causal_circuit"]["graph"]["out_nodes"]), 4)

    def test_figures_exist_and_valid_png(self) -> None:
        expected = [
            "fig1_superposition_polytopes.png",
            "fig2_sae_pareto_frontier.png",
            "fig3_purity_and_steering.png",
            "fig4_circuits_and_splitting.png",
        ]
        for fname in expected:
            p = REPO_ROOT / "figures" / fname
            self.assertTrue(p.exists(), f"Missing figure: {fname}")
            raw = p.read_bytes()
            self.assertGreater(len(raw), 10_000)
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")

    def test_cli_gradcheck_smoke(self) -> None:
        code = cli_main(["gradcheck", "--seed", "7"])
        self.assertEqual(code, 0)

    def test_browser_dom_ids_match_app_js(self) -> None:
        html = (REPO_ROOT / "index.html").read_text(encoding="utf-8")
        js = (REPO_ROOT / "app.js").read_text(encoding="utf-8")

        html_ids = set(re.findall(r'id="([^"]+)"', html))
        js_ids = set(re.findall(r'\$\("([^"]+)"\)', js))
        missing = js_ids - html_ids
        self.assertEqual(missing, set(), f"DOM IDs referenced in app.js but missing in index.html: {missing}")

    def test_readme_strict_github_mathjax_syntax(self) -> None:
        md = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        # Strip fenced code blocks (including ```math) before checking inline $ syntax
        stripped = re.sub(r"```[\s\S]*?```", "", md)
        self.assertNotIn("$$", stripped, "Use fenced ```math blocks instead of bare $$ in README.md")
        # Remove valid GitHub $`...`$ inline math spans and ensure zero stray $ signs remain
        without_inline = re.sub(r"\$`[^`\n]+`\$", "", stripped)
        self.assertNotIn("$", without_inline, "Found un-backticked $ math outside $`...`$ in README.md")
        self.assertIn("```math", md)
        self.assertIn("fig4_circuits_and_splitting.png", md)

    def test_ci_workflow_and_citation_cff_exist(self) -> None:
        ci_yml = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("unittest discover", ci_yml)
        self.assertIn("saelab gradcheck", ci_yml)
        self.assertIn("node --check app.js", ci_yml)
        self.assertIn("cff-version: 1.2.0", cff)
        self.assertIn("Jiarui", cff)


if __name__ == "__main__":
    unittest.main()
