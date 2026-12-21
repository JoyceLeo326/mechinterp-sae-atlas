"""saelab: Standalone Mechanistic Interpretability & Sparse Autoencoder Research Engine."""

from __future__ import annotations

from .circuits import (
    TwoLayerPolysemanticNet,
    compute_causal_feature_circuit,
    run_circuit_and_width_experiment,
    run_width_splitting_sweep,
)
from .metrics import (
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
from .sae import (
    BaseSparseAutoencoder,
    JumpReLUSparseAutoencoder,
    L1SparseAutoencoder,
    TopKSparseAutoencoder,
    numerical_gradient_check,
)
from .superposition import (
    AdamOptimizer,
    PolysemanticResidualSimulator,
    ToySuperpositionModel,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "AdamOptimizer",
    "ToySuperpositionModel",
    "PolysemanticResidualSimulator",
    "TwoLayerPolysemanticNet",
    "compute_causal_feature_circuit",
    "run_width_splitting_sweep",
    "run_circuit_and_width_experiment",
    "BaseSparseAutoencoder",
    "L1SparseAutoencoder",
    "TopKSparseAutoencoder",
    "JumpReLUSparseAutoencoder",
    "numerical_gradient_check",
    "fraction_variance_explained",
    "l0_sparsity",
    "dead_latent_fraction",
    "mean_max_cosine_similarity",
    "match_dictionary_atoms",
    "monosemanticity_purity",
    "causal_steering_intervention",
    "raw_neuron_steering_intervention",
    "zero_ablation_intervention",
]
