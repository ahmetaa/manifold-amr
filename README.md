# Manifold-AMR — Manifold-Localized Neural Adaptive Mesh Refinement (`NeuralAMR`)

**Manifold-Localized, $C^2$-Smooth Recursive Refinement & Unbiased Active Collocation for Multi-Scale Neural Networks.**

📄 **Read the complete mathematical formulation, ablations, synthetic falsification, and physical PDE/contact benchmarks:** [**`IDEA.md`**](IDEA.md)

![Neural AMR High-Level Concept](outputs/manifold_amr_concept.png)

`manifold-amr` (`import manifold_amr`) is a PyTorch research library investigating **Manifold-Localized Neural Adaptive Mesh Refinement (`NeuralAMRNet`)** for inhomogeneously regular physical fields, PDEs, and hybrid dynamical systems ($D = 5\text{–}30$)—bridging **dynamic network growth** (*Net2Net*, *GradMax*, which grow capacity uniformly across all inputs), **conditional compute** (*MoE*, *Mixture-of-Depths*, which pre-allocate fixed experts and enforce uniform load-balancing), and **adaptive physics collocation** (where classical $2^D$ spatial octrees collapse in $D \ge 5$).

Instead of applying uniform width, depth, and spectral bandwidth everywhere, `NeuralAMRNet` starts as a compact, low-frequency coarse residual network ($d = 0$) and **autonomously spawns nested, multi-scale refinement levels** ($d = 1, 2, \dots$) only *when* and *where* localized representational bottlenecks appear:

$$\hat{y}_L(x) = f_0(x) + \sum_{d=1}^{L} \left(\prod_{k=1}^{d} g_k(x, h_{k-1})\right) \Delta f_d(x, h_{d-1})$$

1. **Exact Weighted Conflict + Multi-Output Kurtosis Depth & Lateral *Tree-AMR* Growth ([`ConflictMonitor`](src/manifold_amr/conflict.py), [`C2PrototypePatchRouter`](src/manifold_amr/amr.py)):** Reconstructs exact weighted within-batch per-sample gradient cancellation ($\rho_{\text{conflict}} = 1 - \|\bar{g}_{\tilde{w}}\|^2 / \mathbb{E}_{\tilde{w}}[\|g_i\|^2]$) in a single pass, paired with dimension-invariant MSE-weighted channel kurtosis ($\kappa_{\tilde{w}} \ge 4.2$, refusing false splits on homoscedastic noise: `0/2` across all seeds) and function-preserving `1 → k` **lateral multi-patch splitting** (`0.0` jump at split, $C^2$ spherical partition-of-unity with exact `0.0` sparse skip) when disjoint multi-contact pockets interfere.
2. **$C^2$-Smooth Quintic Error Gating, Wilson–Hilferty $\chi^2_{K_{\text{eff}}}$ Calibration & Zero-Sync CUDA Graphs ([`LocalizedZoomGate`](src/manifold_amr/gates.py), [`calibrated_tau_eff`](src/manifold_amr/conflict.py)):** Stop-gradient multi-resolution supervision trains each gate as a self-supervised error indicator passed through the quintic Hermite collar $\psi_{C^2}(t) = 6t^5 - 15t^4 + 10t^3$ (exact `0.0` and `1.0` with continuous $\nabla_x^2 \hat{y}$ everywhere) and dimension-invariant $\chi^2_{K_{\text{eff}}}/K_{\text{eff}}$ thresholds, while `forward_mode="auto"` (`masked_dense` / warp-aligned `static_topk` + automatic `torch.cuda.CUDAGraph` replay) eliminates host-device stream syncs on GPUs.
3. **Unbiased Multiple Importance Sampling (MIS) Active Collocation & Solver-Free $C^2$ PINNs ([`NeuralAMRNet`](src/manifold_amr/amr.py)):** Resolves the **Finite-Sample AMR Paradox** ($N_d = p_d N$ sparsity inside high-dimensional pockets) by using $g_1(x) > 0$ to direct simulator/PDE queries under an **identical total sample budget** with exact Veach–Guibas balance-heuristic weights:
   - **Beats Greedy Ensemble Variance as an Acquisition Oracle:** Training `ResNetMLP (Large)` on `NeuralAMR`'s level-set gate buffer achieves lower 1-step (`0.00516`) and stiff-contact MSE (`0.0321`) than buffers acquired by `10`-pass `MC-Dropout` (`0.0364`) or a `5× Deep Ensemble` (`0.0361`), while `NeuralAMR (Active Gate)` itself runs at **`8.3×` fewer inference FLOPs** than the `5× Deep Ensemble`.
   - **Solver-Free 2nd-Order Parametric `PINN-AMR`:** Enabled by the $C^2$ quintic gate collar, `PINN-AMR` trains purely from $u_t + u u_x - \nu u_{xx} = 0$ (`0` solver labels), matching/beating `PINN-RAR` and `PINN-RAD` on 20 unseen PDE trajectories at **`2.5×` fewer inference FLOPs** and **`9.5×` faster `0`-autograd candidate scanning**.
4. **Validated on Real Hardware Vicon Motion-Capture & MuJoCo CUDA-Graph MPPI Control ([`experiments/04_real_robotics_contact.py`](experiments/04_real_robotics_contact.py)):**
   - **Real Hardware *ContactNets* 3D Cube-Tossing (`570` physical 148 Hz Vicon tosses, UPenn DAIR Lab):** Under a `25%` active frame budget, `NeuralAMR (Active Gate, 25%)` enriches corner/edge impacts **`3.8×`** (`0` labels) and **beats `100%`-data `ResNetMLP (Large)` (`0.9439` vs. `0.9827` MSE) using `4×` less data and `3.5×` fewer FLOPs**, while `NeuralAMR (Offline 100%)` reaches `0.8547` MSE and lowest black-box ground penetration (`17.76%`).
   - **MuJoCo `HalfCheetah-v5` & `Hopper-v5` Closed-Loop `MPPI (B=512 × H=25)` Control:** On `HalfCheetah-v5`, **`NeuralAMR (Tree-AMR k=4)` achieves `537.9 ± 48.8` MPPI return**—more than **doubling (`2.02×`) uniform `ResNetMLP (Large)` (`265.8`)**, beating `ResNet-L + Ensemble Data` (`392.1`, `+37.2%`), and matching `5× Deep Ensemble` (`553.2 ± 55.1`) at **`3.32×` fewer FLOPs and `2.67×` faster CUDA GPU control frequency (`47.8 Hz` vs. `17.9 Hz`; `67.0 Hz` for `k=1`)**.
5. **Public SciML Fluid Shocks & Unstructured Aerodynamic CFD ([`experiments/05_public_pde_shocks.py`](experiments/05_public_pde_shocks.py)):**
   - ***PDEBench* Compressible Navier–Stokes (`η = 10⁻⁸` Colliding Shocks):** `NeuralAMR (Active Gate)` enriches shock/contact discontinuities **`3.15×`** (`0` labels) and beats spectral `SpacetimeFNO1d` by **`29%` on All MSE (`0.1866` vs. `0.2622`)** without Gibbs oscillations at **`2.8×` faster `NVIDIA L4` latency**.
   - ***AirfRANS* Unstructured OpenFOAM RANS Airfoils (`200` Unseen NACA Airfoils = `977K` CFD Vertices):** Leaves `94.8%` of freestream vertices at `d = 0` while zooming onto the `~5%` boundary layer/wake (`0` wall labels)—cutting `NeuralAMR` Suction-Cliff MSE **`30%`** (beating `5× DeepEnsemble` at **`11.2×` fewer FLOPs & `4.2×` faster L4 latency**), while `ResNet-L + ActiveAMR Data` beats `5× DeepEnsemble` on Near-Wall MSE by **`31%` (`0.0433` vs. `0.0627`) at `4.0×` faster L4 latency**.
6. **Ada Tensor-Core (`NVIDIA L4`) & CPU Speedup Crossover Map ([`experiments/06_hardware_crossover.py`](experiments/06_hardware_crossover.py)):** Zero-sync `auto + CUDAGraph` eliminates the `~3.9 ms` stream-sync floor (**`14.7×` faster** than dynamic indexing at small batches), beating `CUDAGraph`-captured `5× DeepEnsemble` across **25/25 `(B, W)` cells (`1.01×–5.38×`)**, `ResNetMLP Large (2W)` by **`1.25×–3.41×`** for $B \cdot W \gtrsim 10^6$, and strict Iso-Width `ResNetMLP (W, 4-blk)` by **`1.23×–1.36×`** for $B \cdot W \gtrsim 4 \times 10^6$.
7. **Domain-Specific SOTA Head-to-Head & Plug-In Synergy (`7A`–`7E`, [`experiments/07_sota_head_to_head.py`](experiments/07_sota_head_to_head.py)):** Maps exact architectural boundaries against `Instant-NGP` ($2^d$ hash grids win in dense `2D`, collapse for $d \ge 3$ under scattered sampling; `7A`), gray-box SE(3) `LCPContactNet` (CoRL'20 dominates single-body rigid contact `1.05%` penetration when polytope/SE(3) priors exist; `7B`), `ModernResUNet1d` & anti-aliased `CNO1d` (win on dense regular grids while `NeuralAMR` gives **`17×–24×` faster `0.31 ms` local shock-ROI queries**; `7C`), **ICML'24 `Transolver`** (`ActiveAMR` cuts `40K`-label Near-Wall MSE by **`15.5%`** & Suction-Cliff MSE by **`20.0%`**; `7D`), and **ICML'26 `Transolver-3`** (`-19.1%` FLOPs, **`2.97 ms` Stage-2 cached surface queries**, exact MIS `node_mass` eliminating `+55%` slice-cache bias in `5.2%` amortized training, `-8.5%` / `-11.3%` `40K`-label Near-Wall / Cliff MSE, and **`Transolver-3 + NeuralAMR Head` (`2.85%` zoom) beating both `Transolver-3` (`-10.9%`) and `Transolver-1` (`-8.2%`) on Suction-Cliff MSE with the lowest `11.34%` $p_{\text{wall}}$ Rel $L_2$ error overall**; `7E`).

## Repository Layout

| Path | Description |
| :--- | :--- |
| [`IDEA.md`](IDEA.md) | Complete mathematical formulation, derivations, and 3-seed benchmark tables (`01`–`07`). |
| [`src/manifold_amr/`](src/manifold_amr/) | Core library: [`amr.py`](src/manifold_amr/amr.py) (`NeuralAMRNet`, `C2PrototypePatchRouter`, CUDA Graph modes), [`gates.py`](src/manifold_amr/gates.py) ($C^2$ quintic gate), [`conflict.py`](src/manifold_amr/conflict.py) (weighted conflict, kurtosis, $\chi^2_{K_{\text{eff}}}$ calibration), [`baselines.py`](src/manifold_amr/baselines.py). |
| [`experiments/`](experiments/) | Reproducible 3-seed benchmark scripts (`01`–`07`) and [`generate_concept_diagram.py`](experiments/generate_concept_diagram.py). |
| [`tests/`](tests/) | `25` unit tests verifying mathematical, $C^2$ smoothness, MIS, CUDA-Graph, and SOTA operator invariants. |
| [`outputs/`](outputs/) | Publication-grade figures generated across all seven benchmark suites. |

## Quick Start

```bash
uv sync --extra dev --extra robotics --extra sciml
uv run pytest -v
uv run ruff check src tests experiments
uv run mypy src tests experiments
uv run python experiments/generate_concept_diagram.py
uv run python -u experiments/01_multiscale_probe.py
uv run python -u experiments/02_physical_stiffness.py
uv run python -u experiments/03_active_and_pinn.py
uv run python -u experiments/04_real_robotics_contact.py
uv run python -u experiments/05_public_pde_shocks.py
uv run python -u experiments/06_hardware_crossover.py
uv run python -u experiments/07_sota_head_to_head.py
```
