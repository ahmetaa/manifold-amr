# Manifold-AMR

**Conditional multi-scale compute and unbiased active sampling for physical fields, PDEs, and robot dynamics.**

📝 [**Paper (`paper/main.pdf`)**](paper/main.pdf) &nbsp;|&nbsp; 📘 [**Plain-English Visual Guide (`GUIDE.md`)**](GUIDE.md) &nbsp;|&nbsp; 📐 [**Full Math & Tables (`IDEA.md`)**](IDEA.md)

![Manifold-Localized Neural AMR Overview](outputs/manifold_amr_concept.png)

## Overview

Physical fields and hybrid dynamical systems are typically **smooth across 85–95% of their domain**, with sharp jumps—shockwaves, viscous boundary layers, and contact impacts—confined to **thin 2–15% submanifolds**. Standard architectures struggle in this regime: $2^D$ spatial grids/octrees explode for dimension $D \ge 5$, global Fourier features overfit noise in the smooth bulk, and MoE routers penalize skewed duty cycles.

`manifold-amr` replaces spatial trees with a self-supervised, **$C^2$-smooth quintic level-set error gate** $g_d(x, h_{d-1}) \in [0, 1]$:

$$\hat{y}_L(x) = f_0(x) + \sum_{d=1}^{L} \left(\prod_{k=1}^{d} g_k(x, h_{k-1})\right) \Delta f_d(x, h_{d-1})$$

- **Zero-FLOP Smooth Bulk Skip & Zero-Sync Triton Kernels:** Coarse trunk $f_0$ handles the smooth bulk (protected via stop-gradient decoupling); fine residual cores $\Delta f_d$ execute *only* where $g_d > 0$ via GPU-resident multi-CTA Triton stream compaction (`k_gpu[0]` CTA early-exit), unifying `forward()` and `query_roi()` inside one static `CUDAGraph` (`31.2×` faster than dynamic PyTorch masking, `0` dropped ROI points) while preserving continuous second spatial derivatives ($\nabla_x^2 \hat{y}$).
- **3-Line Neural Operator Plug-In (`NeuralAMRHead`):** Attaches onto global geometric backbones (such as `Transolver-3`) to resolve sharp boundary layers without increasing backbone token count, with optional zero-FLOP deployment duty-cycle tuning (`calibrate_target_duty`).
- **Unbiased Active Sampling (`compute_mis_weights`):** Uses $g_1(x) > 0$ as a single-model acquisition oracle paired with Veach–Guibas Multiple Importance Sampling (MIS) weights—enriching shock/contact data `3–8×` without distribution-shift bias.

## Minimal PyTorch Usage

**1. Standalone Multi-Scale Network (`NeuralAMRNet`)**
```python
import torch
from manifold_amr import NeuralAMRNet

# Fixed-depth hierarchy (init_levels=2, zero hooks) or self-growing (init_levels=0)
model = NeuralAMRNet(in_dim=12, out_dim=6, max_levels=2, init_levels=2)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

x, y = torch.randn(256, 12), torch.randn(256, 6)
loss, y_pred = model.compute_training_loss(x, y)  # optional: sample_weights=w_mis
loss.backward()
opt.step()

model.eval()
y_fast = model(x)            # zero-sync Triton + CUDAGraph dispatch on GPU
y_roi = model.query_roi(x)   # unified zero-drop CUDAGraph path on 100%-active ROIs
```

**2. 3-Line Boundary-Layer Head for Neural Operators (`NeuralAMRHead`)**
```python
from manifold_amr import NeuralAMRHead

head = NeuralAMRHead(in_dim=5, feat_dim=96, out_dim=4)

# Training alongside (or on top of) any backbone returning (y_backbone, h_backbone):
head_loss, y_refined = head.compute_loss(x_mesh, h_backbone, y_backbone, y_target)

# Inference (zero-sync Triton kernel evaluates local core only on ~2.4% boundary vertices):
head.eval()
y_pred = y_backbone + head(x_mesh, h_backbone)
```

## Headline Results

| Domain | Benchmark | Key Result |
| :--- | :--- | :--- |
| **Aerodynamic CFD** | *AirfRANS* NACA Airfoils (`200` unseen meshes, ICML'26 `Transolver-3`) | `NeuralAMRHead` (`2.4%` vertex zoom, `+0.84 ms` zero-sync Triton head) cuts Near-Wall MSE **`22.1%`** and Suction-Cliff MSE **`30.1%`** (`10.27%` $p_{\text{wall}}$ Rel $L_2$) at `17.3%` fewer FLOPs than `Transolver-1`. |
| **Compressible CFD** | *PDEBench* `1D` Supersonic Navier–Stokes Shocks | Enriches shock sensors `3.15×` (`0` shock labels), beating `SpacetimeFNO1d` by **`29%` MSE** with **`17–24×` faster** (`0.31 ms`) local ROI queries than full-grid `CNO`/`UNet`. |
| **Robotic Control** | MuJoCo `HalfCheetah-v5` (`23D`) GPU MPPI (`15K` env steps) | Concurrent 4-patch `Tree-AMR` boosts MPPI return **`+56%`** over uniform `ResNet-L` (`460.6` vs. `296.0`) at **`80.0–81.4 Hz`** (**`1.65×` faster than `ResNet-L`** and **`4.8×` faster than `5× Deep Ensemble`**). |
| **Real Hardware** | UPenn *ContactNets* `148 Hz` Vicon Cube-Tossing (`570` tosses) | Active `25%` data budget enriches corner impacts `3.8×` and **beats `100%`-data `ResNet-L`** (`0.944` vs. `0.983` MSE) using **`4×` less data and `3.5×` fewer FLOPs**. |
| **Active Acquisition** | `12D` Frictional Contact (`4K` uniform + `3K` active queries) | Data acquired by a single `NeuralAMR` gate trains `ResNet-L` to lower error than data from `10`-pass `MC-Dropout` or a `5× Deep Ensemble` (`8.6×` fewer inference FLOPs). |
| **Solver-Free PINNs** | `4D` Parametric Viscous Burgers (`0` solver labels) | $C^2$ quintic collar + 2-way conservation coupling cuts 5-seed PINN-AMR MSE **`44.6%`**, beating adaptive `PINN-RAD` at **`2.5×` fewer FLOPs** and **`10.6×` faster** candidate scans. |

*(We also map exact scope boundaries where `Instant-NGP` in dense `2D`, analytical `LCPContactNet` on single rigid polytopes, and dense `CNO` grids remain preferable—see §5 of [`paper/main.pdf`](paper/main.pdf).)*

## Quick Start

```bash
uv sync --extra dev --extra robotics --extra sciml
uv run pytest -q                         # 31 mathematical & GPU invariant tests
uv run ruff check src tests experiments  # lint
uv run mypy src tests                    # static type check

# Run any benchmark or ablation suite (01 through 08):
uv run python -u experiments/01_multiscale_probe.py
uv run python -u experiments/08_component_ablations.py
```

## Repository Layout

| Path | Description |
| :--- | :--- |
| [`paper/`](paper/) | 9-page conference LaTeX manuscript ([`main.tex`](paper/main.tex), [`mlconf.sty`](paper/mlconf.sty), [`references.bib`](paper/references.bib)) and compiled [`main.pdf`](paper/main.pdf). |
| [`GUIDE.md`](GUIDE.md) | Visual, plain-English introduction to meshes, AMR, and the architecture (written for ML / NLP readers). |
| [`IDEA.md`](IDEA.md) | Complete mathematical derivations, full multi-seed benchmark tables (`01`–`07`), and 5-seed ablations (`08`). |
| [`src/manifold_amr/`](src/manifold_amr/) | Core PyTorch/Triton package (`NeuralAMRNet`, `NeuralAMRHead`, `LocalizedZoomGate`, `kernels.py`, `compute_mis_weights`, `ConflictMonitor`). |
| [`experiments/`](experiments/) | Reproducible benchmark scripts (`01`–`08`) and figure generators. |
| [`tests/`](tests/) | Unit tests covering $C^2$ continuity, zero-jump splits, shock-filtered covariance $K_{\text{eff}}$, MIS unbiasedness, and zero-sync Triton `CUDAGraph` dispatch. |

## Acknowledgments

Developed in agentic pair-programming collaboration with [**Google Antigravity**](https://antigravity.google) powered by **Gemini** across architectural simplification, cloud GPU benchmarking, pedagogical documentation, and manuscript preparation.

## Citation

```bibtex
@article{akin2026manifoldamr,
  title   = {Manifold-Localized Neural AMR: $C^2$ Level-Set Error Gating for Conditional Compute and Unbiased Active Physics Learning},
  author  = {Ak{\i}n, Ahmet A.},
  year    = {2026},
  url     = {https://github.com/ahmetaa/manifold-amr}
}
```
