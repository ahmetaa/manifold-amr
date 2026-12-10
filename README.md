# Manifold-AMR — Manifold-Localized Neural Adaptive Mesh Refinement (`NeuralAMR`)

**Manifold-Localized, $C^2$-Smooth Recursive Refinement & Unbiased Active Collocation for Multi-Scale Neural Networks.**

📝 **9-Page Conference Paper Manuscript + Technical Appendix (LaTeX & PDF):** [**`paper/main.pdf`**](paper/main.pdf) ([source `paper/main.tex`](paper/main.tex))  
📄 **Complete mathematical formulation, ablations, and full benchmark tables:** [**`IDEA.md`**](IDEA.md)  
📘 **Coming from ML / NLP or new to meshes, PDEs, and AMR? Read the visual plain-English guide:** [**`GUIDE.md`**](GUIDE.md)

![Neural AMR High-Level Concept](outputs/manifold_amr_concept.png)

`manifold-amr` (`import manifold_amr`) is a PyTorch research library investigating **Manifold-Localized Neural Adaptive Mesh Refinement (`NeuralAMRNet`)** for inhomogeneously regular physical fields, PDEs, and hybrid dynamical systems ($D = 5\text{–}30$)—bridging **dynamic network growth** (*Net2Net*, *GradMax*, which grow capacity uniformly across all inputs), **conditional compute** (*MoE*, *Mixture-of-Depths*, which pre-allocate fixed experts and enforce uniform load-balancing), and **adaptive physics collocation** (where classical $2^D$ spatial octrees collapse in $D \ge 5$).

Instead of applying uniform width, depth, and spectral bandwidth everywhere, `NeuralAMRNet` starts from a compact, low-frequency coarse residual network ($d = 0$)—either **pre-allocated (`init_levels = L`, zero gradient hooks)** or **autonomously self-refining (`init_levels = 0`, default)**—and evaluates nested, multi-scale refinement levels ($d = 1, 2, \dots$) only *where* localized representational bottlenecks appear:

$$\hat{y}_L(x) = f_0(x) + \sum_{d=1}^{L} \left(\prod_{k=1}^{d} g_k(x, h_{k-1})\right) \Delta f_d(x, h_{d-1})$$

1. **Exact Weighted Conflict + Multi-Output Kurtosis Depth & Optional Lateral *Tree-AMR* Growth ([`ConflictMonitor`](src/manifold_amr/conflict.py), [`C2PrototypePatchRouter`](src/manifold_amr/router.py)):** Reconstructs exact weighted within-batch per-sample gradient cancellation ($\rho_{\text{conflict}} = 1 - \|\bar{g}_{\tilde{w}}\|^2 / \mathbb{E}_{\tilde{w}}[\|g_i\|^2]$) in a single pass, paired with dimension-invariant MSE-weighted channel kurtosis ($\kappa_{\tilde{w}} \ge 4.2$, refusing false splits on homoscedastic noise across all seeds) and optional function-preserving `1 → k` **lateral multi-patch splitting** (`0.0` jump at split, log-sum-exp $C^2$ spherical partition-of-unity with zero inter-cap dead zones and exact `0.0` sparse skip) when disjoint multi-contact pockets interfere—or set `init_levels = max_levels` for a zero-hook Fixed-Depth hierarchy trainable with any standard `AdamW` loop.
2. **$C^2$-Smooth Quintic Error Gating, Wilson–Hilferty $\chi^2_{K_{\text{eff}}}$ Calibration, `NeuralAMRHead` & ROI-Safe CUDA Graphs ([`LocalizedZoomGate`](src/manifold_amr/gates.py), [`NeuralAMRHead`](src/manifold_amr/amr.py), [`calibrated_tau_eff`](src/manifold_amr/conflict.py)):** Decoupled multi-resolution supervision trains each gate as a self-supervised error indicator passed through the quintic Hermite collar $\psi_{C^2}(t) = 6t^5 - 15t^4 + 10t^3$ (exact `0.0` and `1.0` with continuous $\nabla_x^2 \hat{y}$ everywhere) and Wilson–Hilferty cube-root $\chi^2_{K_{\text{eff}}}/K_{\text{eff}}$ thresholds; exposes a 3-line plug-in [`NeuralAMRHead`](src/manifold_amr/amr.py) (`y = y_backbone + head(x, h_backbone)`) for neural operators; and combines `forward_mode="auto"` (`masked_dense` / warp-aligned `static_topk` + automatic `torch.cuda.CUDAGraph` replay with pre-capture capacity calibration) with [`query_roi`](src/manifold_amr/amr.py) for guaranteed zero-drop evaluation on concentrated `100%`-active shock/contact ROIs.
3. **Unbiased Multiple Importance Sampling (MIS) Active Collocation & Solver-Free $C^2$ PINNs ([`compute_mis_weights`](src/manifold_amr/active.py), [`NeuralAMRNet`](src/manifold_amr/amr.py)):** Resolves the **Finite-Sample AMR Paradox** ($N_d = p_d N$ sparsity inside high-dimensional pockets) by using $g_1(x) > 0$ to direct simulator/PDE queries under an **identical total sample budget** with exact Veach–Guibas balance-heuristic weights:
   - **Beats Greedy Ensemble Variance as an Acquisition Oracle:** Training `ResNetMLP (Large)` on `NeuralAMR`'s level-set gate buffer achieves lower 1-step (`0.00516`) and stiff-contact MSE (`0.0321`) than buffers acquired by `10`-pass `MC-Dropout` (`0.0364`) or a `5× Deep Ensemble` (`0.0361`), while `NeuralAMR (Active Gate)` itself runs at **`8.3×` fewer inference FLOPs** than the `5× Deep Ensemble`.
   - **Solver-Free 2nd-Order Parametric `PINN-AMR`:** Enabled by the $C^2$ quintic gate collar and Spectral-Feature-Decoupled 2-Way Conservation Coupling (`-44.6%` 5-seed MSE & `3.3×` lower seed variance vs. 1-way PINN-AMR), `PINN-AMR` trains purely from $u_t + u u_x - \nu u_{xx} = 0$ (`0` solver labels), beating `PINN-RAD` and trading `~2.6%` Rel $L_2$ vs. dense `PINN-RAR` for **`2.5×–2.6×` fewer inference FLOPs** and **`6.9×–10.6×` faster `0`-autograd candidate scanning**.
4. **Validated on Real Hardware Vicon Motion-Capture & MuJoCo CUDA-Graph MPPI Control ([`experiments/04_real_robotics_contact.py`](experiments/04_real_robotics_contact.py)):**
   - **Real Hardware *ContactNets* 3D Cube-Tossing (`570` physical 148 Hz Vicon tosses, UPenn DAIR Lab):** Under a `25%` active frame budget, `NeuralAMR (Active Gate, 25%)` enriches corner/edge impacts **`3.8×`** (`0` labels) and **beats `100%`-data `ResNetMLP (Large)` (`0.9439` vs. `0.9827` MSE) using `4×` less data and `3.5×` fewer FLOPs**, while `NeuralAMR (Offline 100%)` reaches `0.8547` MSE and lowest black-box ground penetration (`17.76%`).
   - **MuJoCo `HalfCheetah-v5` & `Hopper-v5` Closed-Loop `MPPI (B=512 × H=25)` Control:** On `HalfCheetah-v5`, **`NeuralAMR (Tree-AMR k=4)` achieves `537.9 ± 48.8` MPPI return**—more than **doubling (`2.02×`) uniform `ResNetMLP (Large)` (`265.8`)**, beating `ResNet-L + Ensemble Data` (`392.1`, `+37.2%`), and matching `5× Deep Ensemble` (`553.2 ± 55.1`) at **`3.32×` fewer FLOPs and `2.67×` faster CUDA GPU control frequency (`47.8 Hz` vs. `17.9 Hz`; `67.0 Hz` for `k=1`)**.
5. **Public SciML Fluid Shocks & Unstructured Aerodynamic CFD ([`experiments/05_public_pde_shocks.py`](experiments/05_public_pde_shocks.py)):**
   - ***PDEBench* Compressible Navier–Stokes (`η = 10⁻⁸` Colliding Shocks):** `NeuralAMR (Active Gate)` enriches shock/contact discontinuities **`3.15×`** (`0` labels) and beats spectral `SpacetimeFNO1d` by **`29%` on All MSE (`0.1866` vs. `0.2622`)** without Gibbs oscillations at **`2.8×` faster `NVIDIA L4` latency**.
   - ***AirfRANS* Unstructured OpenFOAM RANS Airfoils (`200` Unseen NACA Airfoils = `977K` CFD Vertices):** Leaves `94.8%` of freestream vertices at `d = 0` while zooming onto the `~5%` boundary layer/wake (`0` wall labels)—cutting `NeuralAMR` Suction-Cliff MSE **`30%`** (beating `5× DeepEnsemble` at **`11.2×` fewer FLOPs & `4.2×` faster L4 latency**), while `ResNet-L + ActiveAMR Data` beats `5× DeepEnsemble` on Near-Wall MSE by **`31%` (`0.0433` vs. `0.0627`) at `4.0×` faster L4 latency**.
6. **Ada Tensor-Core (`NVIDIA L4`) & CPU Speedup Crossover Map ([`experiments/06_hardware_crossover.py`](experiments/06_hardware_crossover.py)):** Zero-sync `auto + CUDAGraph` eliminates the `~3.9 ms` stream-sync floor (**`14.7×` faster** than dynamic indexing at small batches), beating `CUDAGraph`-captured `5× DeepEnsemble` across **25/25 `(B, W)` cells (`1.01×–5.38×`)**, `ResNetMLP Large (2W)` by **`1.25×–3.41×`** for $B \cdot W \gtrsim 10^6$, and strict Iso-Width `ResNetMLP (W, 4-blk)` by **`1.23×–1.36×`** for $B \cdot W \gtrsim 4 \times 10^6$.
7. **Domain-Specific SOTA Head-to-Head & Plug-In Synergy (`7A`–`7E`, [`experiments/07_sota_head_to_head.py`](experiments/07_sota_head_to_head.py)):** Maps exact architectural boundaries against `Instant-NGP` ($2^d$ hash grids win in dense `2D`, collapse for $d \ge 3$ under scattered sampling; `7A`), gray-box SE(3) `LCPContactNet` (CoRL'20 dominates single-body rigid contact `1.05%` penetration when polytope/SE(3) priors exist; `7B`), `ModernResUNet1d` & anti-aliased `CNO1d` (win on dense regular grids while `NeuralAMR` gives **`17×–24×` faster `0.31 ms` ROI-safe local shock queries**; `7C`), **ICML'24 `Transolver`** (`ActiveAMR` cuts `40K`-label Near-Wall MSE by **`15.5%`** & Suction-Cliff MSE by **`20.0%`**; `7D`), and **ICML'26 `Transolver-3`** (`-19.1%` FLOPs, **`~3.0 ms` Stage-2 cached surface queries**, exact MIS `node_mass` eliminating `+40%` slice-cache bias and beating uniform `5.2%` amortization by `-10.9%` Wall MSE, `-17.6%` / `-25.4%` `40K`-label Near-Wall / Cliff MSE, and **unified [`NeuralAMRHead`](src/manifold_amr/amr.py) (`2.7%` zoom) beating both `Transolver-3` (`-23.1%` Near-Wall, `-31.3%` Suction-Cliff MSE) and `Transolver-1` (`-19.5%` Near-Wall, `-28.6%` Suction-Cliff MSE) with the lowest `10.18%` $p_{\text{wall}}$ Rel $L_2$ error overall**; `7E`).
8. **5-Seed Orthogonal Component Ablations ([`experiments/08_component_ablations.py`](experiments/08_component_ablations.py)):** Across 5 seeds (`0..4`), coarse-to-fine stop-gradient decoupling cuts noisy-manifold MSE **`43.4%`** (`0.00827 → 0.00468`), compact-support $C^2$ quintic gating cuts FLOPs **`2.9×`** vs. soft `Sigmoid`, zero-hook `Fixed-Depth (init_levels=2)` matches Dynamic AMR while achieving the lowest 20-step closed-loop contact rollout error (`0.7780`), and Veach–Guibas MIS eliminates **`2.27×`** free-flight bulk bias vs. unweighted active sampling.

## Repository Layout

| Path | Description |
| :--- | :--- |
| [`paper/`](paper/) | Self-contained 9-page ML conference LaTeX manuscript ([`main.tex`](paper/main.tex), [`mlconf.sty`](paper/mlconf.sty), [`references.bib`](paper/references.bib), [`figures/`](paper/figures/)) and compiled [`main.pdf`](paper/main.pdf). |
| [`GUIDE.md`](GUIDE.md) | Visual, plain-English introduction to meshes, AMR, `NeuralAMRNet`, novelty vs. prior work, and all 8 experiments (written for ML / NLP readers). |
| [`IDEA.md`](IDEA.md) | Complete mathematical formulation, derivations, 3-seed benchmark tables (`01`–`07`), and 5-seed orthogonal component ablations (`08`). |
| [`src/manifold_amr/`](src/manifold_amr/) | Core library: [`amr.py`](src/manifold_amr/amr.py) (`NeuralAMRNet`, `NeuralAMRHead`, `query_roi`, CUDA Graph modes), [`gates.py`](src/manifold_amr/gates.py) ($C^2$ quintic gate), [`conflict.py`](src/manifold_amr/conflict.py) (weighted conflict, kurtosis, Wilson–Hilferty $\chi^2_{K_{\text{eff}}}$ calibration), [`active.py`](src/manifold_amr/active.py) (Veach–Guibas MIS weights), [`router.py`](src/manifold_amr/router.py) (optional `C2PrototypePatchRouter`), [`baselines.py`](src/manifold_amr/baselines.py). |
| [`experiments/`](experiments/) | Reproducible benchmark & ablation scripts (`01`–`08`), [`generate_concept_diagram.py`](experiments/generate_concept_diagram.py), and [`generate_pedagogical_figures.py`](experiments/generate_pedagogical_figures.py). |
| [`tests/`](tests/) | `28` unit tests verifying mathematical, $C^2$ smoothness, MIS, ROI-safe CUDA-Graph, Fixed-Depth, `NeuralAMRHead`, and SOTA operator invariants. |
| [`outputs/`](outputs/) | Publication-grade figures generated across all eight benchmark & ablation suites plus pedagogical diagrams. |

## Quick Start

```bash
uv sync --extra dev --extra robotics --extra sciml
uv run pytest -v
uv run ruff check src tests experiments
uv run mypy src tests experiments
uv run python experiments/generate_concept_diagram.py
uv run python experiments/generate_pedagogical_figures.py
uv run python -u experiments/01_multiscale_probe.py
uv run python -u experiments/02_physical_stiffness.py
uv run python -u experiments/03_active_and_pinn.py
uv run python -u experiments/04_real_robotics_contact.py
uv run python -u experiments/05_public_pde_shocks.py
uv run python -u experiments/06_hardware_crossover.py
uv run python -u experiments/07_sota_head_to_head.py
uv run python -u experiments/08_component_ablations.py
```
