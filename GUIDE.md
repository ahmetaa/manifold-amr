# Neural AMR for the Uninitiated: From NLP to Meshes, Shocks & Adaptive Physics

If your background is in **Machine Learning for NLP**, jumping into a repository full of terms like *inhomogeneous Besov spaces*, *unstructured RANS airfoil meshes*, *Veach–Guibas Radon–Nikodym weights*, and *Hunt–Crossley frictional contact* feels like landing on another planet.

Here is the good news: **your core intuition from NLP (`Mixture-of-Experts`, `Early-Exit / Mixture-of-Depths`, and `Residual Adapters`) is the exact seed of this project.** Physics and robotics just impose three geometric constraints that standard NLP architectures violate. Once you see those three constraints, every equation and experiment in [`manifold-amr`](README.md) clicks into place.

---

## 1. The Core Problem: "90% Boring Boilerplate, 10% Razor-Sharp Cliffs"

In NLP, a model maps discrete tokens (`"The"`, `"cat"`, `"sat"`) to contextual embeddings. In **Scientific ML (SciML)** and **Robotics**, a neural network maps **continuous numbers** (like spatial position, time, or robot joint angles and velocities) to **physical outcomes** (like air pressure on a wing, fluid speed, or how hard a robot foot bounces off the floor).

Most real-world physical systems look remarkably similar:
- **85–95% of the space is smooth and gentle ("the bulk"):** Air far away from an airplane wing flows smoothly; a tossed cube flying through mid-air follows a lazy parabola.
- **5–15% of the space contains sudden, violent transitions ("cliffs, kinks, and shocks"):** Right against the skin of an airplane wing (the *boundary layer*), air speed drops from 250 mph to 0 mph in millimeters. The instant a robot foot hits concrete, force jumps from zero to hundreds of Newtons in milliseconds.

*(Note: When [`IDEA.md`](IDEA.md) says physical systems live in **"inhomogeneous Besov spaces"**, that is just mathematician-speak for "mostly ultra-smooth, interrupted by thin sharp cliffs.")*

### Why Standard Neural Networks Struggle With This
Standard MLPs suffer from **spectral bias**: by default, they love learning smooth, low-frequency curves and blur out sharp cliffs. Previously, people tried three fixes, and each has a catch:
1. **Make the whole MLP huge:** Wastes `4×–10×` compute on the 90% easy mid-air states and overfits sensor noise.
2. **Inject high-frequency sine waves everywhere (`Fourier Features` / `SIREN`):** Captures the sharp cliff, **but** makes the 90% smooth region wiggly and fragile to noise (like fitting a 50th-degree polynomial to a straight line).
3. **Use NLP `Top-k Mixture-of-Experts (MoE)`:** In NLP (*Switch Transformer*, *Mixtral*), we add a **load-balancing loss** forcing every expert to process an equal share of tokens so GPUs stay balanced. **In physics, load-balancing is fatal:** 90% of inputs *should* take the cheap coarse highway and stop, while only the 5–10% hard shock/contact inputs should trigger expensive high-frequency zoom!

---

## 2. What Is a "Mesh" and What Is Classical "AMR"?

Before neural networks, how did physicists and aerospace engineers solve this "90% smooth, 10% sharp cliff" problem?

### What Is a Mesh?
Computers cannot store infinitely many points in continuous space. To simulate airflow around a wing or weather over Earth, engineers chop continuous space into a grid of tiny tiles — squares in 2D, cubes in 3D, or triangles/tetrahedra wrapped around curved objects. **That web of tiles and corner vertices is called a Mesh.** The computer only solves physics equations at the tile corners.

### What Is Adaptive Mesh Refinement (AMR)?
If you make every tile tiny (`1 mm` wide) across an entire wind tunnel just to capture the thin layer of air touching the wing, you end up with billions of tiles and crash your supercomputer.

In 1984, Marsha Berger and Joseph Oliger invented **Adaptive Mesh Refinement (AMR)**:
1. Start with a **coarse mesh** (big tiles everywhere).
2. Measure where the error or physical gradient is high.
3. **Subdivide only the bad tiles** into smaller child tiles — and subdivide *those* again right on the shockwave!

![Classical 2D Grid AMR vs. Neural Manifold AMR](outputs/pedagogical_grid_vs_neural_amr.png)

### Why Classical AMR Dies in Machine Learning & Robotics (The $2^D$ Wall)
Look at **Panel A** above. To refine a box in $D$ dimensions, you cut each coordinate axis in half, creating **$2^D$ smaller boxes**:
- In **2D** ($x, y$): $2^2 = 4$ boxes (a *quadtree*). Great!
- In **3D** ($x, y, z$): $2^3 = 8$ boxes (an *octree* — this is why graphics methods like `Instant-NGP` are awesome in 2D/3D).
- In **12D** (a rigid body's 3D position, rotation, velocities, and forces): $2^{12} = 4,096$ boxes at depth 1, and **$16.7\text{ million}$ boxes** at depth 2.
- In **23D** (the `HalfCheetah` running robot in Experiment 04): $2^{23} = \mathbf{8,388,608}$ boxes for *one single split*!

**The core idea of `NeuralAMRNet` (Panel B):** Instead of chopping coordinate axes into $2^D$ boxes, use a tiny **neural network gate** $g_d(x) \in [0, 1]$ to carve out a smooth curved region around the shock or contact surface directly in high-dimensional space. A tiny neural layer's cost grows **linearly** with dimension ($O(D)$), not exponentially ($2^D$)!

---

## 3. How `NeuralAMRNet` Works (4 Simple Building Blocks)

```mermaid
flowchart LR
    X["Input x (D = 2 to 30)"] --> C["Level 0: CoarseTrunk (Low-freq smooth MLP)"]
    C -->|"y₀ + sg(h₀) (frozen features)"| G1["Gate 1: g₁(x, h₀)"]
    G1 -->|"g₁ = 0 (~88% inputs)"| EXIT["Early Exit: Output y₀ (1× FLOPs)"]
    G1 -->|"g₁ > 0 (~12% inputs)"| R1["Level 1: RefinementCore Δf₁ (Waves + Hinges)"]
    R1 -->|"y₁ = y₀ + g₁·Δf₁"| G2["Gate 2: g₂(x, h₁)"]
    G2 -->|"g₂ > 0 (~2% inputs)"| R2["Level 2: RefinementCore Δf₂ (Higher-freq Core)"]
    R2 --> OUT["Final Output: y₀ + g₁·Δf₁ + g₁g₂·Δf₂"]
```

### Block 1: Coarse Trunk + Nested Residual Corrections
Think of [`NeuralAMRNet`](src/manifold_amr/amr.py) like a base LLM (`CoarseTrunk` $f_0$) with nested, input-gated LoRA/adapter modules (`RefinementCore` $\Delta f_1, \Delta f_2$) that only turn on for hard inputs (or use [`NeuralAMRHead`](src/manifold_amr/amr.py) as a 3-line local adapter on top of a full-mesh Transformer like `Transolver-3`):

$$\hat{y}(x) = \underbrace{f_0(x)}_{\text{Coarse Bulk}} + \underbrace{g_1(x) \cdot \Delta f_1(x)}_{\text{Level-1 Zoom } ({\sim}12\%)} + \underbrace{g_1(x) g_2(x) \cdot \Delta f_2(x)}_{\text{Level-2 Cliff Core } ({\sim}2\%)}$$

Three simple tricks keep training stable:
1. **Stop-Gradient (`detach_coarse=True`):** Level 1 reads Level 0's hidden features, but we block gradients from flowing backward from Level 1 into Level 0. Why? So Level 0 stays a clean global smooth model instead of overfitting noise (in Experiment 08, removing this single `detach` makes noisy-manifold error **`76.7%` worse**!).
2. **Zero-Init Output Layer:** Each refinement level's final linear layer starts at all zeros ($\Delta f_d(x) = 0$). That means adding or turning on a refinement level causes **zero sudden jump** in predictions.
3. **3-Way Multi-Scale Activations:** Inside [`RefinementCore`](src/manifold_amr/amr.py), hidden neurons are split into `25%` high-frequency sine waves ($\sin(\omega_d z)$ for oscillations), `25%` steepened hinges ($\text{SiLU}(\omega_d z)/\sqrt{\omega_d}$ for sudden one-sided contact kinks), and `50%` smooth `SiLU(z)` neurons, with frequency $\omega_d = 2.2^d$ zooming sharper at each depth.

---

### Block 2: The Smooth $C^2$ S-Curve Gate ([`LocalizedZoomGate`](src/manifold_amr/gates.py))
How does Gate $g_1(x)$ know *where* to open without human shock/contact labels?
- **Self-supervision:** During training, we check where Level 0's squared error is noticeably worse than Level 0's running-average MSE (specifically $> 1.65\times$ average in 1D, calibrated cleanly across multi-dimensional outputs via [`calibrated_tau_eff`](src/manifold_amr/conflict.py)). Gate 1 is just a tiny binary classifier trained to predict: *"Will Level 0 mess up here?"*
- **Why not use a hard `if score > 0` early-exit like in NLP Mixture-of-Depths?**
  In NLP, tokens are discrete, so we never take spatial derivatives of the output with respect to input coordinates. In physics equations (like fluid viscosity $\nu \frac{\partial^2 u}{\partial x^2}$), we **differentiate the network's output twice with respect to $x$**!
  Look at **Panel A** below: a hard step or a straight-line ReLU ramp has sharp corners, which cause **infinite spikes** in the 2nd derivative right at the gate boundary.

![C2 Smooth Gate Collar and Active Sampling Comparison](outputs/pedagogical_gate_and_active_sampling.png)

To get **both** exact `0.0` (so we can truly skip running Level 1 & Level 2 on ~88% of points, cutting active FLOPs `~2.9×`!) **and** smooth derivatives everywhere, the gate maps its raw score $z$ onto $t \in [0, 1]$ and uses the classic computer-graphics **Quintic Smoothstep** curve (the same smooth curve Ken Perlin invented for Perlin Noise!):

$$\psi_{C^2}(t) = 6t^5 - 15t^4 + 10t^3$$

Its slope ($g'$) and curvature ($g''$) smoothly flatten to `0` at both ends (`0.0` and `1.0`) — zero kinks, zero derivative spikes!

---

### Block 3: Fixed-Depth (`init_levels=2`) vs. Dynamic Growth ([`ConflictMonitor`](src/manifold_amr/conflict.py))
In `v0.5.0`, `NeuralAMRNet` supports two clean ways to set the depth $L$:
- **Fixed-Depth Mode (`init_levels = max_levels`, simplest default):** Pre-allocates all $L$ levels at initialization with **zero gradient hooks and zero mid-training optimizer changes** — you train it with any normal 4-line PyTorch `AdamW` loop.
- **Self-Refining Dynamic Mode (`init_levels = 0`, when true smoothness is unknown):** Starts with Level 0 alone and uses [`ConflictMonitor`](src/manifold_amr/conflict.py) to check **two numbers** before spawning a deeper level:
  1. **Gradient Tug-of-War ($\rho_{\text{conflict}} \in [0, 1]$):**
     $$\rho_{\text{conflict}} = 1 - \frac{\|\text{Average Gradient}\|^2}{\text{Average of }\|\text{Individual Gradients}\|^2}$$
     Approaches `1.0` when a sharp shock pocket pulls weights one way while the smooth bulk pulls them the other way (threshold: $\ge 0.78$).
  2. **Error Spikiness / Kurtosis ($\kappa$):**
     $$\kappa = \frac{\text{Average}(\text{error}^4)}{\big(\text{Average}(\text{error}^2)\big)^2}$$
     Bell-curve Gaussian noise everywhere always has kurtosis **`3.0`**, whereas a localized cliff in 5% of the domain spikes kurtosis to **`~15–25`**. Requiring **Tug-of-War $\ge 0.78$ AND Spikiness $\ge 4.2$** refuses false splits on pure noisy smooth data (`0` false splits across all seeds in Experiment `1C`).

---

### Block 4: Active Collocation + MIS Fairness Weights ("Zooming the Data Too")
This is the single most impactful mechanism in the repository ([`compute_mis_weights`](src/manifold_amr/active.py)).

Suppose you only have `7,000` simulator transitions in a 12-dimensional robot problem, and the robot only hits the floor `14%` of the time. If Level 1 zooms onto that `14%` pocket, it only sees **`~980` data points in 12D** — way too sparse to learn accurate bounce physics! (*The Finite-Sample AMR Paradox.*)

**The Solution:** Spend the first part of your data budget uniformly (`4,000` points) so Level 0 and Gate $g_1(x)$ learn where the hard pockets are. Then spend the remaining budget (`3,000` points) querying the simulator **specifically where $g_1(x) > 0$**!

- **Why this beats `5× Deep Ensembles` (Panel B above):** Standard active learning trains 5 separate networks and queries where their predictions disagree most (highest variance). Because forces are biggest deep inside violent impacts, greedy variance dumps ~98% of queries into extreme crashes and **starves the delicate `gap = 0` contact-onset boundary**! Your level-set gate $g_1(x) > 0$ naturally covers *both* the onset collar and the crash wall — using **1 model instead of 5**.
- **What is MIS (Multiple Importance Sampling)?** If you oversample crash states by `5×`, your training buffer is now biased (the coarse model would think the robot crashes half the time — increasing free-flight error `2.27×` in Experiment `08B`!). Weighting each sample by its inverse mixture sampling probability:
  $$w_{\text{MIS}}(x) = \frac{\text{True Uniform Probability of } x}{\text{Actual Mixture Probability We Sampled } x}$$
  keeps the global model 100% unbiased while giving the local `RefinementCore` `3×–7×` denser data!

---

## 4. Honest Novelty Check: What Is New vs. Already Known?

In academic peer review, claiming everything is brand new destroys credibility. Here is the honest separation:

| Component | Already Exists in Literature? | What Is Novel in `Manifold-AMR`? |
| :--- | :--- | :--- |
| **Residual cascades & zero-init adapters** | **Yes** (*ResNet*, *ControlNet*, *LoRA*, *Net2Net*, *GradMax*). | Combining coarse-to-fine gradient decoupling with **input-localized early exit** (and a 3-line operator plug-in [`NeuralAMRHead`](src/manifold_amr/amr.py)) instead of growing width uniformly everywhere. |
| **Quintic $C^2$ smoothstep ($6t^5 - 15t^4 + 10t^3$)** | **Yes** (Ken Perlin 2002 in graphics; compact Wendland kernels in numerical analysis). | Repurposing it with Wilson–Hilferty $\chi^2$ calibration + Tikhonov collar damping as a **neural early-exit error gate** that achieves **exact `0.0` FLOP skipping** and **continuous 2nd derivatives ($\nabla_x^2 \hat{y}$)**. |
| **Per-sample gradient conflict & kurtosis** | **Partially** (Goodfellow 2015 outer-product gradient norm trick; *PCGrad* in multi-task learning). | Pairing single-pass **MIS-weighted** gradient conflict with **dimension-invariant multi-output kurtosis** ($\kappa \equiv 3.0$ null) as a noise-proof structural growth trigger. |
| **Multiple Importance Sampling (MIS)** | **Yes** (Veach & Guibas 1995 in Monte Carlo ray tracing; Horvitz–Thompson 1952 in statistics). | Using a **single network's internal AMR error gate** as a zero-label acquisition proposal + exact MIS debiasing — **outperforming `5× Deep Ensembles`** and eliminating `+40%` slice-cache bias in ICML'26 `Transolver-3`. |

---

## 5. Plain-English Tour of All 8 Experiments (and Why Reviewers Care)

### Experiment 01 — Synthetic Sanity & Falsification Suite ([`01_multiscale_probe.py`](experiments/01_multiscale_probe.py))
![Experiment 01: 2D Multi-Scale Autonomous Mesh Zoom](outputs/exp01_task1a_multiscale_amr.png)
- **What it tests:** (`1A`) A 2D smooth wave with a nested sharp pocket; (`1B`) a 12D curved cliff + 4 dimensions of pure garbage random noise; (`1C`) a purely smooth 8D function + random noise everywhere (zero cliffs).
- **Why it matters:** Proves the three foundational claims: (`1A`) gates visually find nested pockets; (`1B`) global Fourier features overfit the 4 garbage noise dimensions (`2.7×` worse MSE) while `NeuralAMR` achieves best accuracy at `3×` fewer FLOPs; (`1C`) Kurtosis prevents hallucinating splits on pure noise (`0` false splits!).

### Experiment 02 — Real Physics Equations: Shockwaves & Bouncing Rods ([`02_physical_stiffness.py`](experiments/02_physical_stiffness.py))
![Experiment 02A: Parametric Viscous Burgers Shockwave PDE](outputs/exp02a_burgers_shock_pde.png)
- **What it tests:** (`2A`) **Burgers' Equation** — the classic fluid dynamics PDE where a smooth wave steepens into a vertical shockwave cliff; (`2B`) a 12D rigid rod with thrusters bouncing off sloped frictional ground.
- **Why it matters:** Exposes **The Finite-Sample AMR Paradox**: static `NeuralAMR` struggles because the 5% shock pocket has too few samples, whereas **Active Gate + MIS** enriches shock/contact data `6×–7×` (`0` labels!) and slashes shock/contact error by **`62%–71%`**.

### Experiment 03 — Active Learning Baselines & Label-Free PINNs ([`03_active_and_pinn.py`](experiments/03_active_and_pinn.py))
![Experiment 03A: Level-Set Gate vs. 5x Deep Ensemble Active Learning](outputs/exp03a_active_uncertainty_comparison.png)
- **What it tests:** (`3A`) Head-to-head active data collection against `MC-Dropout` and a **`5× Deep Ensemble`**; (`3B`) **Physics-Informed Neural Networks (PINNs)**, where *no simulator labels exist at all* — the model learns purely by plugging its own derivatives ($\hat{u}_t + \hat{u}\hat{u}_x - \nu \hat{u}_{xx} = 0$) into the PDE.
- **Why it matters:** (`3A`) Proves a single `NeuralAMR` gate collects *better* training data than a `5× Deep Ensemble` because it doesn't starve the `gap = 0` contact-onset boundary. (`3B`) Verifies that the $C^2$ quintic gate + 2-way conservation coupling avoids 2nd-derivative ($\hat{u}_{xx}$) blowups, cutting inference FLOPs `2.5×` and scanning candidates `7×–10×` faster without autograd (while honestly trailing dense `PINN-RAR` by `~2.6%` Rel $L_2$).

### Experiment 04 — Real Cameras (`ContactNets`) & Running Robots (`MuJoCo MPPI`) ([`04_real_robotics_contact.py`](experiments/04_real_robotics_contact.py))
![Experiment 04B: MuJoCo HalfCheetah & Hopper MPPI Closed-Loop Control](outputs/exp04b_mujoco_mppi_control.png)
- **What it tests:** (`4A`) **Real physical hardware data**: 570 real acrylic cube tosses recorded at 148 Hz by UPenn's Vicon motion-capture cameras; (`4B`) **Model-Based RL (`MPPI`)**: learning a dynamics model of MuJoCo `HalfCheetah` (`23D`) and `Hopper` (`14D`) in 15,000 steps and simulating `512 × 25 = 12,800` futures per control step to make the robot run!
- **Why it matters:** On noisy real Vicon tosses (`4A`), `NeuralAMR` using **25% of the dataset** beats a large dense `ResNet` trained on **100% of the dataset**. On `HalfCheetah` (`4B`), `NeuralAMR` **more than doubles running reward** (`537.9` vs `265.8` for uniform `ResNet-Large`) while running at **`48–67 Hz`** on GPU (vs `17.9 Hz` for a `5×` ensemble).

### Experiment 05 — Public CFD Benchmarks: Colliding Shocks & Airplane Wings ([`05_public_pde_shocks.py`](experiments/05_public_pde_shocks.py))
![Experiment 05B: AirfRANS Unstructured OpenFOAM Airfoil Boundary Layer](outputs/exp05b_airfrans_rans_airfoil.png)
- **What it tests:** (`5A`) **PDEBench Compressible Navier–Stokes** (colliding supersonic shock tubes) vs. **Fourier Neural Operator (`FNO`)**; (`5B`) **AirfRANS** (400 NACA airplane wings simulated in OpenFOAM with ~980,000 unstructured triangle mesh vertices).
- **Why it matters:** On discontinuous shocks (`5A`), spectral `FNO` suffers **Gibbs ringing** (wavy ripples on flat plateaus, like JPEG artifacts around sharp text) and loses to `NeuralAMR` by `29%`. On unstructured airplane wings (`5B`), FFT-grid `FNO` cannot even run directly, while `NeuralAMR` leaves `94.8%` of empty sky at `d=0` and zooms onto the `~5%` wing boundary layer and wake with zero wall labels.

### Experiment 06 — Real GPU Hardware Wall-Clock Crossover ([`06_hardware_crossover.py`](experiments/06_hardware_crossover.py))
- **What it tests:** Paper FLOPs vs. actual milliseconds on an **NVIDIA L4 Tensor-Core GPU**.
- **Why it matters:** Proves that zero-sync static `CUDAGraph` execution eliminates the `~3.9 ms` CPU–GPU stream-sync stall (`14.7×` speedup!), and pairs with [`query_roi`](src/manifold_amr/amr.py) so targeted `100%`-active shock/contact ROI queries never drop active tokens.

### Experiment 07 — Honest Battles & Plug-In Synergy With Domain SOTA ([`07_sota_head_to_head.py`](experiments/07_sota_head_to_head.py))
![Experiment 07E: Plug-In Synergy With ICML 2026 Transolver-3](outputs/exp07e_transolver3_airfrans.png)
- **What it tests:** Pits `NeuralAMR` against the reigning specialist of each field: `Instant-NGP` (`7A`), physics-structured `LCPContactNet` (`7B`), `ModernResUNet` & `CNO` (`7C`), and **`Transolver` (ICML 2024) & `Transolver-3` (ICML 2026)** (`7D`, `7E`).
- **Why it is the ultimate credibility builder:**
  1. **It tells the truth about where specialized models win:** `Instant-NGP` wins in 2D and collapses by $d \ge 5$; `LCPContactNet` wins single-body rigid contact when exact 3D polytope equations are built in; `ResUNet`/`CNO` win on dense regular grids; and full-mesh `Transolver` beats any single-point MLP by `~2.6×` on full airfoil meshes because air pressure depends on global circulation around the entire wing.
  2. **It proves [`NeuralAMRHead`](src/manifold_amr/amr.py) makes SOTA *even better* as a 3-line plug-in:** Because `Transolver-3` compresses the entire wing into `16` global "physics slice tokens" (like a bottlenecked summary token in NLP!), it softens razor-sharp leading-edge suction cliffs. Attaching [`NeuralAMRHead`](src/manifold_amr/amr.py) onto `Transolver-3` (**firing on just `2.7%` of wing vertices**, still `-17.3%` fewer FLOPs than `Transolver-1`) **cuts Near-Wall MSE by `23.1%`, Suction-Cliff MSE by `31.3%`, and achieves the best `10.18%` surface pressure error in the repository!**

### Experiment 08 — 5-Seed Orthogonal Component Ablations ([`08_component_ablations.py`](experiments/08_component_ablations.py))
![Experiment 08: 5-Seed Orthogonal Component Ablations](outputs/exp08_component_ablations.png)
- **What it tests:** Removes one mechanism at a time across 5 random seeds (`0..4`) on noisy 12D shocks (`8A`) and 12D frictional contact active learning (`8B`).
- **Why it matters:** Shows reviewers exactly what matters most: coarse-to-fine `detach` prevents `76.7%` noise-overfitting degradation, the $C^2$ quintic gate saves `2.9×` FLOPs over `Sigmoid`, zero-hook `Fixed-Depth (init_levels=2)` works just as cleanly as dynamic growth (getting the best `0.778` 20-step rollout), and Veach–Guibas MIS weights prevent `2.27×` free-flight bias during active learning.
