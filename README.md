<p align="center">
  <img src="./assets/hero.svg" alt="MechInterp SAE Circuit Atlas — Superposition, Sparse Autoencoders and Causal Steering" width="100%" />
</p>

# mechinterp-sae-atlas

[![CI](https://github.com/JoyceLeo326/mechinterp-sae-atlas/actions/workflows/ci.yml/badge.svg)](https://github.com/JoyceLeo326/mechinterp-sae-atlas/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![Pure NumPy Engine](https://img.shields.io/badge/Engine-Pure%20NumPy%20%2F%20SciPy-013243)](./saelab/)
[![Live Interactive Atlas](https://img.shields.io/badge/Live%20Atlas-GitHub%20Pages-6366f1?logo=githubpages&logoColor=white)](https://joyceleo326.github.io/mechinterp-sae-atlas/)
[![Tests](https://img.shields.io/badge/Tests-34%20Unit%20%26%20GradCheck%20PASS-10b981)](./tests/test_saelab.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b)](./LICENSE)

**A standalone, mathematically verified Mechanistic Interpretability laboratory & interactive browser atlas unifying Toy Models of Superposition, L1 / TopK / JumpReLU Sparse Autoencoders (SAEs), Causal Activation Steering, 2-Layer Feature Circuit Path Patching, and Dictionary-Width Feature Splitting.**

> **Live Interactive Browser Lab (4 Interactive Modules):** **[https://joyceleo326.github.io/mechinterp-sae-atlas/](https://joyceleo326.github.io/mechinterp-sae-atlas/)**
>
> **中文简介：** `mechinterp-sae-atlas`（v2.0）是一个纯 NumPy / SciPy 从零构建的机制可解释性（Mechanistic Interpretability）研究引擎与零依赖浏览器交互图谱。项目完整复现并贯通了 **特征叠加几何相变（Superposition Polytopes）**、**L1 / TopK / JumpReLU 稀疏自编码器（SAE）帕累托前沿**、**因果激活引导与零消融验证（Causal Activation Steering）**、**两层因果特征回路与路径补丁保真度（2-Layer Causal Feature Circuits & Path Patching）** 以及 **字典宽度扩展中的特征分裂与吸收（Feature Splitting & Absorption）**。所有解析梯度与雅可比矩阵均通过中心有限差分校验（误差 < 1e-5），浏览器端直接基于真实导出权重执行实时因果干预与回路追踪。

---

## System Architecture: Superposition → Dictionary Learning → Causal Circuits & Steering

```mermaid
flowchart LR
    subgraph S1["1. Polysemantic Superposition"]
        X["Sparse Ground-Truth Concepts<br/>x ∈ R²⁴ (S = 0.92, L₀* = 1.94)"]
        W["3× Compressed Residual Stream<br/>h₁ = W_true x + ε ∈ R⁸"]
        MLP["2-Layer Residual MLP<br/>h₂ = h₁ + ReLU(h₁W₁+b₁)W₂+b₂ → ℓ ∈ R⁴"]
        X --> W --> MLP
    end

    subgraph S2["2. Sparse Autoencoders & Width Scaling"]
        E["Centered Encoder<br/>a = (h − b_dec) W_enc + b_enc"]
        G["Sparsity Bottleneck<br/>L1 ReLU · Hard TopK · JumpReLU(θ)"]
        D["Unit-Norm Decoder (n ∈ 16..72)<br/>ĥ = z W_decᵀ + b_dec, ‖W_dec[:,j]‖₂ = 1"]
        E --> G --> D
    end

    subgraph S3["3. Circuits, Steering & Live Atlas"]
        M["Monosemantic Audit<br/>0.996 MMCS · 4.8× Purity Gain"]
        C["Causal Steering & Zero-Ablation<br/>h' = h + α · W_dec[:,j] (−89.5% Bleed)"]
        K["2-Layer Jacobian Circuit Tracing<br/>Top 25% Edges → R² = 0.939 (vs 0.166 Rand)"]
        UI["4-Tab Interactive Web Atlas<br/>index.html + sae_atlas_data.json"]
    end

    W --> E
    MLP --> E
    D --> M --> UI
    D --> C --> UI
    D --> K --> UI
    MLP --> K
```

---

## Mathematical Formulation

### 1. Toy Model of Superposition (`saelab/superposition.py`)

Given $`m`$ sparse nonnegative features $`x \in \mathbb{R}_{\ge 0}^m`$ with activation probability $`1 - S`$ and importance weights $`I_i > 0`$, a linear bottleneck $`W \in \mathbb{R}^{d \times m}`$ ($`d < m`$) compresses $`x`$ into $`h = W x \in \mathbb{R}^d`$ and reconstructs $`\hat{x} = \mathrm{ReLU}(W^T h + b)`$ by minimizing:

```math
\mathcal{L}_{\text{sup}}(W, b) = \mathbb{E}_x\left[\sum_{i=1}^{m} I_i (x_i - \hat{x}_i)^2\right]
```

Each feature's effective representational dimensionality follows Elhage et al. (2022):

```math
D_i = \frac{\lVert W_i \rVert_2^2}{\sum_{j=1}^{m} (\hat{W}_i^T W_j)^2}, \qquad \hat{W}_i = \frac{W_i}{\lVert W_i \rVert_2}
```

### 2. Three Analytically Trained SAE Architectures (`saelab/sae.py`)

All three SAEs share a centered encoder-decoder parameterization with pre-bias $`b_{\text{dec}} \in \mathbb{R}^d`$, pre-activations $`a = (h - b_{\text{dec}}) W_{\text{enc}} + b_{\text{enc}} \in \mathbb{R}^n`$, reconstruction $`\hat{h} = z W_{\text{dec}}^T + b_{\text{dec}}`$, tangent decoder gradient projection, strict post-step column unit-norm projection $`\lVert W_{\text{dec}}[:, j] \rVert_2 = 1`$, and dead-latent resampling.

#### (a) L1-SAE (ReLU + L1 Penalty)

```math
z = \mathrm{ReLU}(a), \qquad \mathcal{L}_{\text{L1}} = \mathbb{E}\left[\lVert h - \hat{h} \rVert_2^2 + \lambda \lVert z \rVert_1\right]
```

#### (b) TopK-SAE (Hard k-Sparse Bottleneck — exact $`L_0 = k`$, zero L1 shrinkage bias)

```math
z = \mathrm{TopK}_k(a), \qquad \mathcal{L}_{\text{TopK}} = \mathbb{E}\left[\lVert h - \hat{h} \rVert_2^2\right]
```

#### (c) JumpReLU-SAE (Learnable Per-Latent Thresholds $`\theta_j = e^{\log \theta_j}`$ + Gaussian-Kernel STE)

```math
z = a \odot \mathbf{1}[a > \theta], \qquad \mathcal{L}_{\text{JumpReLU}} = \mathbb{E}\left[\lVert h - \hat{h} \rVert_2^2 + \lambda_0 \sum_{j=1}^{n} H(a_j - \theta_j)\right]
```

Differentiated via smooth Gaussian kernel $`K_\varepsilon(u) = \frac{1}{\varepsilon\sqrt{2\pi}} \exp\!\left(-\frac{u^2}{2\varepsilon^2}\right)`$ straight-through pseudo-derivatives:

```math
\frac{\partial \mathrm{JumpReLU}_\theta(a)}{\partial \theta} \approx -\theta \, K_\varepsilon(a - \theta), \qquad \frac{\partial H(a - \theta)}{\partial \theta} \approx -K_\varepsilon(a - \theta)
```

### 3. Monosemanticity Purity, Causal Steering & 2-Layer Circuit Path Patching (`saelab/metrics.py`, `saelab/circuits.py`)

- **Hungarian MMCS:** Optimal 1-to-1 linear-sum assignment alignment $`\frac{1}{m}\sum_{i=1}^m \lvert \hat{w}_{\text{true}, i}^T \hat{w}_{\text{dec}, \pi(i)} \rvert`$.
- **Monosemanticity Purity:** Dominant concept share of total squared correlation $`\mathrm{Purity}_j = \max_i r_{j,i}^2 / \sum_{k=1}^m r_{j,k}^2 \in [1/m, 1]`$.
- **Causal Steering & Zero-Ablation:** Clamping $`h' = h + \alpha W_{\text{dec}}[:, j]`$ evaluates target behavioral shift $`\Delta \ell_{\text{target}}`$, off-target collateral bleed $`\lVert \Delta \ell_{\neq \text{target}} \rVert_2`$, selectivity ratio $`\lvert \Delta \ell_{\text{target}} \rvert / \lVert \Delta \ell_{\neq \text{target}} \rVert_2`$, and $`\mathrm{KL}(p' \Vert p)`$; residual-preserving zero-ablation $`h_{\text{abl}} = h - z_j W_{\text{dec}}[:, j]`$ verifies causal necessity.
- **2-Layer Exact Jacobian Attribution & Mean-Ablation Path Patching:** For the residual MLP $`h_2 = h_1 + \mathrm{ReLU}(h_1 W_1 + b_1) W_2 + b_2`$, the exact per-sample local Jacobian is $`J_{2 \leftarrow 1}(n) = I_d + W_2^T \mathrm{diag}(g_n) W_1^T`$, yielding exact virtual feature-to-feature attribution:

```math
A^{(1 \to 2)}_{i \to j}(n) = z_{1, n, i} \cdot \mathbf{1}[z_{2, n, j} \neq 0] \cdot \left(W_{\text{enc}, 2}[:, j]^T \, J_{2 \leftarrow 1}(n) \, W_{\text{dec}, 1}[:, i]\right)
```

Pruning any edge set outside $`\mathcal{E}`$ via mean-ablation patches pruned edges to their dataset mean contribution, ensuring exact causal completeness ($`R^2 = 1.0000, \mathrm{KL} = 0.0000`$) at 100% retained edges.

---

## Reproducible Empirical Results

All metrics below are directly measured from `python -m saelab run --plots --export-web` (seed `42`, runtime `14.1s` on CPU across all 4 experiments, saved in [results/sae_benchmark.json](./results/sae_benchmark.json)).

### Analytical Gradient Verification (`python -m saelab gradcheck`)

| Architecture | Verified Parameters | Max Abs Error | Max Rel Error | Tolerance | Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **L1-SAE** | `W_enc`, `b_enc`, `W_dec`, `b_dec` | `2.56e-09` | `8.68e-08` | `1.0e-05` | **PASS** |
| **TopK-SAE** | `W_enc`, `b_enc`, `W_dec`, `b_dec` | `7.71e-10` | `2.38e-08` | `1.0e-05` | **PASS** |
| **JumpReLU-SAE** | `W_enc`, `b_enc`, `W_dec`, `b_dec`, `log_threshold_ste_cdf` | `1.98e-09` | `1.79e-07` | `1.0e-05` | **PASS** |

---

### Experiment 1: Phase Transition to Geometric Superposition (m = 5 → d = 2)

![Superposition Polytopes](./figures/fig1_superposition_polytopes.png)

| Sparsity $`S`$ | Active Prob $`1 - S`$ | Active Features | Mean Dimensionality $`D_{\text{avg}}`$ | Gram Interference $`\sum_{i \neq j}(W_i^T W_j)^2`$ | Emergent Geometry |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `0.00` | `1.00` | `2 / 5` | `1.000` | `0.002` | Orthogonal Basis (No Superposition) |
| `0.70` | `0.30` | `4 / 5` | `0.500` | `4.171` | Square / Antipodal Digon-Pair Polytope |
| `0.90` | `0.10` | `5 / 5` | `0.400` | `11.030` | Regular Pentagon Polytope (72° spacing) |
| `0.96` | `0.04` | `5 / 5` | `0.400` | `12.812` | Expanded Pentagon Polytope (Full Superposition) |

---

### Experiment 2: SAE Architecture Pareto Frontier (m = 24 → d = 8 → n = 48, True L₀* = 1.94)

![SAE Pareto Frontier](./figures/fig2_sae_pareto_frontier.png)

| Architecture | Config | $`L_0`$ | FVE ($`R^2`$) | Hungarian MMCS | Recovered ($`\ge 0.95`$) | Norm Ratio ($`\lVert \hat{h} \rVert_F / \lVert h \rVert_F`$) | Dead Latents | Matched Purity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **L1-SAE** | `lambda=0.15` | `10.57` | `0.9680` | `0.7885` | `0 / 24` | `0.914` | `2.1%` | `0.456` |
| **L1-SAE** | `lambda=0.65` | `4.38` | `0.7964` | `0.9734` | `20 / 24` | `0.723` | `2.1%` | `0.850` |
| **L1-SAE** | `lambda=1.45` | `2.14` | `0.5030` | `0.9836` | `23 / 24` | **`0.514`** *(shrinkage)* | `10.4%` | `0.894` |
| **TopK-SAE** | `k=1` | `1.00` | `0.7335` | `0.9143` | `3 / 24` | `0.879` | `20.8%` | `0.847` |
| **TopK-SAE** ★ | `k=2` | **`2.00`** | **`0.8617`** | **`0.9959`** | **`24 / 24`** | **`0.941`** | `6.2%` | **`0.924`** |
| **TopK-SAE** | `k=3` | `3.00` | `0.9040` | `0.9833` | `23 / 24` | `0.951` | `10.4%` | `0.872` |
| **JumpReLU-SAE** | `lambda0=0.025` | `3.94` | **`0.9757`** | `0.8139` | `1 / 24` | `0.982` | `60.4%` | `0.177` |
| **JumpReLU-SAE** ★ | `lambda0=0.085` | **`1.78`** | **`0.8265`** | **`0.9840`** | **`24 / 24`** | **`0.900`** | `47.9%` *(25 active)* | **`0.900`** |
| **JumpReLU-SAE** | `lambda0=0.20` | `1.24` | `0.7450` | `0.9891` | **`24 / 24`** | `0.844` | `47.9%` *(25 active)* | `0.923` |

---

### Experiment 3: Monosemantic Purity Audit & Causal Activation Steering

![Purity and Steering](./figures/fig3_purity_and_steering.png)

| Intervention Basis (`TopK-SAE: k=2`, $`\alpha = +3.0`$) | Monosemanticity Purity | Steering Selectivity Ratio | Off-Target Bleed ($`L_2`$) | Zero-Ablation Target Drop |
| :--- | :---: | :---: | :---: | :---: |
| **Raw Polysemantic Residual Neurons** ($`h_0 \dots h_7`$) | `0.193` | `1.03×` | `2.612` | — |
| **Monosemantic SAE Latents** (24 Matched Concepts) | **`0.924`** (**4.79× gain**) | **`14.59×`** (**14.18× gain**) | **`0.276`** (**−89.5% bleed**) | **`−0.7539`** |

---

### Experiment 4: 2-Layer Causal Feature Circuits & Dictionary-Width Feature Splitting

![2-Layer Causal Circuits and Width Splitting](./figures/fig4_circuits_and_splitting.png)

#### 4A. Causal Path-Patching Faithfulness (2-Layer MLP $`R^2 = 0.9952`$, 702 Active Attribution Edges)

| Retained Edges | Edges Kept | Top-K Sparse Circuit $`R^2`$ | Random-Edge Baseline $`R^2`$ (±1σ) | Faithfulness Gain | Top-K Circuit KL (nats) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `5%` | `35 / 702` | `0.5311` | `0.1151 ± 0.010` | `+0.416` | `0.1346` |
| `15%` | `105 / 702` | **`0.8450`** | `0.1440 ± 0.031` | **`+0.701`** | `0.0400` |
| `25%` | `176 / 702` | **`0.9386`** | `0.1662 ± 0.039` | **`+0.772`** | **`0.0145`** |
| `40%` | `281 / 702` | **`0.9886`** | `0.2824 ± 0.079` | **`+0.706`** | `0.0028` |
| `100%` | `702 / 702` | **`1.0000`** | `1.0000 ± 0.000` | `0.000` | **`0.0000`** |

#### 4B. Dictionary-Width Feature Splitting & Absorption Sweep (`TopK-SAE: k=2`, $`m = 24`$ True Concepts)

| Width $`n`$ | Expansion ($`n / d`$) | FVE ($`R^2`$) | Hungarian MMCS | Recovered ($`\ge 0.95`$) | Split Concepts ($`\cos \ge 0.70`$) | Excess Split Latents | Active Utilization |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `16` *(undercomplete)* | `2.0×` | `0.7862` | `0.8958` | `4 / 24` | `1` | `+1` | `100.0%` |
| `24` *(critical $`n=m`$)* | `3.0×` | `0.8159` | `0.8766` | `15 / 24` | `0` | `+0` | `100.0%` |
| `36` *(overcomplete)* | `4.5×` | `0.8558` | **`0.9928`** | **`24 / 24`** | `4` | `+4` | `100.0%` |
| `48` *(2× concepts)* | `6.0×` | `0.8648` | **`0.9938`** | **`24 / 24`** | `7` | `+7` | `91.7%` |
| `72` *(3× concepts)* | `9.0×` | **`0.8705`** | **`0.9970`** | **`24 / 24`** | `7` | **`+11`** | `79.2%` |

---

## Interactive Browser Explorer (4 Live Modules)

Explore the live GitHub Pages deployment at **[https://joyceleo326.github.io/mechinterp-sae-atlas/](https://joyceleo326.github.io/mechinterp-sae-atlas/)** (zero external CDN dependencies):

1. **Tab 01 — Superposition Geometry Explorer:** Switch across sparsity regimes ($`S \in \{0.00, 0.70, 0.90, 0.96\}`$) or play the phase-transition animation with interactive SVG polytope tooltips, $`5 \times 5`$ Gram interference heatmap, and feature dimensionality bars.
2. **Tab 02 — SAE Architecture Pareto Lab:** Filter `L1-SAE`, `TopK-SAE`, and `JumpReLU-SAE` across dual interactive Pareto plots ($`L_0`$ vs FVE and $`L_0`$ vs MMCS) and spotlight any checkpoint row.
3. **Tab 03 — Live Causal Steering Playground:** Pick any of the 24 monosemantic SAE latents or 8 raw polysemantic neurons, drag the steering slider ($`\alpha \in [-4.0, +4.0]`$) with full keyboard & reset support, and watch live matrix-vector behavioral shifts and head-to-head collateral bleed comparison.
4. **Tab 04 — Feature Circuits & Width Scaling:** Trace full upstream/downstream pathways across the interactive 3-column SVG Causal Feature Circuit (`L1 SAE → L2 SAE → Output Behaviors`), drag the Circuit Sparsity Pruning Slider (`5%–100%` edges) synced to the live Path-Patching Faithfulness curve, and inspect the Dictionary-Width Feature Splitting chart (`n = 16..72`).

---

## Quickstart

```bash
# 1. Install dependencies (Python 3.10+)
pip install -e .

# 2. Verify exact analytical SAE gradients against central finite differences (< 1e-5)
python -m saelab gradcheck

# 3. Run all 4 experiments, export telemetry JSON, and render 4x 300-DPI figures (~14s on CPU)
python -m saelab run --plots --export-web

# 4. Run full automated test suite (34 unit, gradient, Jacobian, circuit, and DOM tests)
python -m unittest discover -s tests -v

# 5. Launch the interactive browser explorer locally
python -m http.server 8000
# Open http://localhost:8000
```

---

## Repository Layout

```text
mechinterp-sae-atlas/
├── .github/workflows/ci.yml # GitHub Actions CI (Python 3.11 tests + gradcheck + Node 22 JS lint)
├── assets/hero.svg          # Repository hero banner
├── saelab/
│   ├── __init__.py          # Public API exports (v2.0.0)
│   ├── superposition.py     # ToySuperpositionModel & 24→8 PolysemanticResidualSimulator
│   ├── sae.py               # L1, TopK & JumpReLU SAEs + dead resampling + numerical_gradient_check
│   ├── metrics.py           # FVE, L0, Hungarian MMCS, monosemantic purity, causal steering & ablation
│   ├── circuits.py          # 2-layer polysemantic MLP, Jacobian attribution, path patching & width splitting
│   ├── experiments.py       # 4 reproducible experiments & JSON telemetry exporters
│   ├── plotting.py          # 4 publication-grade 300-DPI Matplotlib figure renderers
│   ├── cli.py / __main__.py # `python -m saelab gradcheck` & `python -m saelab run`
├── tests/
│   └── test_saelab.py       # 34 unit, gradient, Jacobian, path-patching, splitting, schema & DOM tests
├── data/
│   └── sae_atlas_data.json  # Real exported browser telemetry, steering weights & circuit graph
├── results/
│   └── sae_benchmark.json   # Full scientific telemetry report
├── figures/                 # 4 publication-grade 300-DPI PNG figures
├── index.html               # Zero-dependency GitHub Pages 4-tab interactive explorer
├── styles.css               # Dark-scientific lab stylesheet
├── app.js                   # Real-time SVG visualizations, circuit tracer & live JS steering engine
├── .nojekyll                # Clean GitHub Pages static serving
├── CITATION.cff             # Academic citation metadata
├── pyproject.toml           # Python package metadata (v2.0.0)
└── LICENSE                  # MIT License (Copyright 2026 Jiarui Liu)
```

---

## References

1. Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., Hatfield-Dodds, Z., Lasenby, R., Drain, D., Chen, C., Grosse, R., McCandlish, S., Kaplan, J., Amodei, D., Wattenberg, M., & Olah, C. (2022). *Toy Models of Superposition*. Transformer Circuits Thread.
2. Bricken, T., Templeton, A., Batson, J., Chen, B., Jermyn, A., Conerly, T., Turner, N., Anil, C., Denison, C., Askell, A., Lasenby, R., Wu, Y., Kravec, S., Schiefer, N., Maxwell, T., Joseph, N., Hatfield-Dodds, Z., Tamkin, A., Nguyen, K., McLean, B., Burke, J. E., Hume, T., Carter, S., Henighan, T., & Olah, C. (2023). *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning*. Transformer Circuits Thread.
3. Templeton, A., Conerly, T., Marcus, J., Lindsey, J., Bricken, T., Chen, B., Pearce, A., Citro, C., Ameisen, E., Jones, A., Cunningham, H., Turner, N. L., McDougall, C., MacDiarmid, M., Freeman, C. D., Sumers, T. R., Rees, E., Batson, J., Jermyn, A., Carter, S., Olah, C., & Henighan, T. (2024). *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet*. Transformer Circuits Thread.
4. Marks, S., Rager, C., Michaud, E. J., Belinkov, Y., Bau, D., & Mueller, A. (2024). *Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models*. arXiv:2403.19647.
5. Gao, L., la Tour, T. D., Tillman, H., Goh, G., Troll, R., Radford, A., Sutskever, I., Leike, J., & Wu, J. (2024). *Scaling and Evaluating Sparse Autoencoders*. arXiv:2406.04093.
6. Rajamanoharan, S., Lieberum, T., Sonnerat, N., Conmy, A., Varma, V., Kramár, J., & Nanda, N. (2024). *Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders*. arXiv:2407.14435.
7. Chanin, D., Wilken-Smith, J., Dulka, T., Bhatnagar, H., & Bloom, J. (2024). *A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders*. arXiv:2409.14507.
8. Lindsey, J., Gurnee, W., Ameisen, E., Chen, B., Pearce, A., Turner, N. L., Citro, C., Abrahams, D., Carter, S., Hosmer, B., Marcus, J., Sklar, M., Templeton, A., Bricken, T., McDougall, C., Cunningham, H., Henighan, T., Jermyn, A., Jones, A., Persic, A., Qi, Z., Thompson, T. B., Zimmerman, S., Rivoire, K., Conerly, T., Olah, C., & Batson, J. (2025). *On the Biology of a Large Language Model / Circuit Tracing*. Transformer Circuits Thread.
9. Bloom, J., Tigges, C., Duong, A., & Chanin, D. (2024). *SAELens: Open-Source Training and Analysis of Sparse Autoencoders*. GitHub.

---

## Author & License

**Jiarui Liu** (`JoyceLeo326`) · Research Assistant, Peking University · `jrleo326@gmail.com`  
Released under the [MIT License](./LICENSE).
