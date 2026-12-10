"""
Generates the two intuitive pedagogical diagrams used in `GUIDE.md`:
  1. `outputs/pedagogical_grid_vs_neural_amr.png` (Classical 2^D Spatial Quadtree AMR vs. Neural Manifold AMR)
  2. `outputs/pedagogical_gate_and_active_sampling.png` (C^2 Quintic Gate Smoothness & Level-Set Active Sampling)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap

REPO_ROOT = Path(__file__).resolve().parents[1]


def _shock_dist(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    curve = 0.38 * (x ** 2) + 0.42 * x - 0.18
    return np.abs(y - curve)


def _subdivide_quadtree(ax: Axes, x0: float, y0: float, size: float, depth: int, max_depth: int = 4) -> None:
    xs = np.linspace(x0, x0 + size, 7)
    ys = np.linspace(y0, y0 + size, 7)
    xx, yy = np.meshgrid(xs, ys)
    min_d = float(_shock_dist(xx, yy).min())
    thresh = 0.28 if depth == 0 else (0.16 if depth == 1 else (0.08 if depth == 2 else 0.04))
    if depth < max_depth and min_d < thresh:
        half = size / 2.0
        _subdivide_quadtree(ax, x0, y0, half, depth + 1, max_depth)
        _subdivide_quadtree(ax, x0 + half, y0, half, depth + 1, max_depth)
        _subdivide_quadtree(ax, x0, y0 + half, half, depth + 1, max_depth)
        _subdivide_quadtree(ax, x0 + half, y0 + half, half, depth + 1, max_depth)
    else:
        colors = ["#f8fafc", "#fef3c7", "#fed7aa", "#fca5a5", "#ef4444"]
        alphas = [0.6, 0.75, 0.85, 0.9, 0.92]
        lw = 0.6 if depth >= 3 else 0.9
        rect = patches.Rectangle(
            (x0, y0),
            size,
            size,
            linewidth=lw,
            edgecolor="#475569",
            facecolor=colors[min(depth, 4)],
            alpha=alphas[min(depth, 4)],
        )
        ax.add_patch(rect)


def generate_figures(out_dir: Path | None = None) -> None:
    target_dir = out_dir if out_dir is not None else (REPO_ROOT / "outputs")
    target_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#cbd5e1"
    plt.rcParams["axes.linewidth"] = 1.0

    # ==============================================================================
    # Figure 1: Classical Grid AMR vs. Neural Manifold AMR (Side-by-Side 2-Panel)
    # ==============================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    plt.subplots_adjust(wspace=0.22)

    ax = axes[0]
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    _subdivide_quadtree(ax, -1.0, -1.0, 2.0, 0, max_depth=4)

    xc = np.linspace(-1, 1, 300)
    yc = 0.38 * (xc ** 2) + 0.42 * xc - 0.18
    ax.plot(xc, yc, color="#7f1d1d", lw=2.5, ls="--", label="True Shock / Contact Cliff")
    ax.set_title("A. Classical Spatial AMR (2D Quadtree / 3D Octree)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Coordinate $x_1$", fontsize=10)
    ax.set_ylabel("Coordinate $x_2$", fontsize=10)
    ax.text(
        0.0,
        0.82,
        "Splits every axis in half: $2^D$ sub-boxes!\n"
        "• 2D: $2^2 = 4$ boxes   • 3D: $2^3 = 8$ boxes\n"
        "• 23D Robot: $2^{23} = 8,388,608$ boxes (OOM!)",
        ha="center",
        va="center",
        fontsize=9.0,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#94a3b8", alpha=0.95),
    )
    ax.legend(loc="lower right", fontsize=8.8, framealpha=0.95)

    ax = axes[1]
    gx = np.linspace(-1, 1, 300)
    gy = np.linspace(-1, 1, 300)
    gx_m, gy_m = np.meshgrid(gx, gy)
    d_curve = _shock_dist(gx_m, gy_m)
    g1_region = d_curve < 0.22
    g2_region = (d_curve < 0.075) & (gx_m > -0.25) & (gx_m < 0.75)

    bg = np.where(g2_region, 2.0, np.where(g1_region, 1.0, 0.0))
    cmap_amr = ListedColormap(["#f0fdf4", "#fed7aa", "#f87171"])
    ax.contourf(gx_m, gy_m, bg, levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap_amr, alpha=0.92)
    ax.contour(gx_m, gy_m, d_curve, levels=[0.22], colors=["#ea580c"], linewidths=2.0)
    ax.plot(xc, yc, color="#7f1d1d", lw=2.5, ls="--")

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    ax.set_title("B. Neural Manifold AMR (Learned Smooth Gates $g_d(x)$)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("State Dimension $x_1$ (up to $D = 24+$)", fontsize=10)
    ax.set_ylabel("State Dimension $x_2$", fontsize=10)

    ax.text(
        -0.42,
        -0.62,
        "Level 0 Only (~88% of space)\n$g_1(x) = 0 \\rightarrow$ Early Exit!\n(1× Cheap Coarse MLP)",
        fontsize=9.0,
        color="#14532d",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#dcfce7", edgecolor="#86efac"),
    )
    ax.annotate(
        "Level 1 Pocket $\\Omega_1$ (~10%)\n$g_1(x) > 0$: Medium Zoom",
        xy=(-0.45, -0.28),
        xytext=(-0.92, 0.18),
        arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.6),
        fontsize=8.8,
        color="#7c2d12",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffedd5", edgecolor="#fdba74"),
    )
    ax.annotate(
        "Level 2 Core $\\Omega_2$ (~2%)\n$g_2(x) > 0$: Sharp Cliff Zoom",
        xy=(0.30, 0.01),
        xytext=(0.05, -0.32),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.6),
        fontsize=8.8,
        color="#7f1d1d",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fee2e2", edgecolor="#fca5a5"),
    )
    ax.text(
        0.0,
        0.82,
        "No coordinate grid! Tiny neural gate carves\ncurved pockets directly in $\\mathbb{R}^D$:\n"
        "Cost scales linearly $O(D)$, working in 12D–24D+",
        ha="center",
        va="center",
        fontsize=9.0,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#94a3b8", alpha=0.95),
    )

    fig.savefig(target_dir / "pedagogical_grid_vs_neural_amr.png", bbox_inches="tight")
    plt.close(fig)

    # ==============================================================================
    # Figure 2: C^2 Quintic Gate Collar & Active Sampling Comparison (2-Panel)
    # ==============================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)
    plt.subplots_adjust(wspace=0.25)

    ax = axes[0]
    z = np.linspace(-1.2, 3.2, 500)
    sig = 1.0 / (1.0 + np.exp(-z))
    t = np.clip(2.5 * sig - 1.25, 0.0, 1.0)
    g_c2 = (t ** 3) * (10.0 - 15.0 * t + 6.0 * (t ** 2))
    g_hard = (z > 0.0).astype(float)
    g_relu = np.clip(z / np.log(9.0), 0.0, 1.0)

    ax.axvspan(-1.2, 0.0, color="#f1f5f9", alpha=0.8, label="Exact 0 Zone ($z \\leq 0 \\rightarrow$ Skip!)")
    ax.axvspan(0.0, float(np.log(9.0)), color="#fef3c7", alpha=0.55, label="Smooth Transition Collar")
    ax.axvspan(float(np.log(9.0)), 3.2, color="#dcfce7", alpha=0.55, label="Exact 1 Zone ($z \\geq 2.20$)")

    ax.plot(z, g_hard, ls=":", lw=2.0, color="#dc2626", label="Hard Early-Exit Step (Infinite derivative spike!)")
    ax.plot(z, g_relu, ls="--", lw=2.0, color="#d97706", label="Linear / ReLU Clamp (Sharp corner kink!)")
    ax.plot(z, g_c2, ls="-", lw=3.0, color="#2563eb", label="Quintic $C^2$ Gate $\\psi_{C^2}(t) = 6t^5 - 15t^4 + 10t^3$")

    ax.scatter([0.0, float(np.log(9.0))], [0.0, 1.0], color="#1d4ed8", s=55, zorder=5)
    ax.annotate(
        "Flat takeoff!\n$g'=0, g''=0$",
        xy=(0.0, 0.02),
        xytext=(-0.95, 0.30),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.4),
        fontsize=8.8,
        fontweight="bold",
        color="#1e3a8a",
    )
    ax.annotate(
        "Flat landing!\n$g'=0, g''=0$",
        xy=(float(np.log(9.0)), 0.98),
        xytext=(1.95, 0.62),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.4),
        fontsize=8.8,
        fontweight="bold",
        color="#1e3a8a",
    )

    ax.set_xlim(-1.2, 3.2)
    ax.set_ylim(-0.08, 1.12)
    ax.set_xlabel("Gate Raw Score (Logit $z_d$)", fontsize=10)
    ax.set_ylabel("Gate Multiplier $g_d(z_d) \\in [0, 1]$", fontsize=10)
    ax.set_title("A. Why $C^2$ Smooth Gates Matter for Physics Derivatives", fontsize=11.2, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=7.9, framealpha=0.95)
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    x = np.linspace(-1.0, 1.0, 500)
    gap = np.maximum(0.0, x - 0.25)
    force = 0.08 * np.sin(2.5 * x) + 4.2 * (gap ** 1.65)
    ax.plot(x, force, color="#0f172a", lw=2.8, label="True Physics (Free-Flight $\\rightarrow$ Impact Wall)")
    ax.axvline(0.25, color="#64748b", ls="--", lw=1.3)
    ax.text(0.22, 0.85, "Contact Onset\n(gap = 0)", ha="right", fontsize=8.8, color="#334155", fontweight="bold")

    rng = np.random.default_rng(7)
    u_pts = np.linspace(-0.95, 0.95, 18)
    ax.scatter(
        u_pts,
        np.full_like(u_pts, -0.28),
        color="#64748b",
        s=36,
        marker="o",
        label="1. Uniform Data (wastes ~85% on easy air)",
    )
    ens_pts = rng.uniform(0.62, 0.98, 18)
    ax.scatter(
        ens_pts,
        np.full_like(ens_pts, -0.52),
        color="#dc2626",
        s=40,
        marker="^",
        label="2. Greedy Ensemble Var (starves gap=0 corner!)",
    )
    amr_pts = np.concatenate([np.linspace(-0.9, 0.1, 5), np.linspace(0.16, 0.96, 13)])
    ax.scatter(
        amr_pts,
        np.full_like(amr_pts, -0.76),
        color="#16a34a",
        s=44,
        marker="*",
        label="3. NeuralAMR Gate + MIS (covers corner + wall!)",
    )

    ax.axvspan(0.14, 0.42, color="#fef08a", alpha=0.35)
    ax.set_xlim(-1.0, 1.05)
    ax.set_ylim(-0.98, 2.35)
    ax.set_xlabel("Robot State (Free-Flight Air $\\longrightarrow$ Ground Penetration)", fontsize=10)
    ax.set_ylabel("Contact Impulse / Force", fontsize=10)
    ax.set_title("B. Active Sampling: Why Level-Set Gates Beat Greedy Variance", fontsize=11.2, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.95)
    ax.grid(True, alpha=0.25)

    fig.savefig(target_dir / "pedagogical_gate_and_active_sampling.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Generated pedagogical diagrams in {target_dir}")


if __name__ == "__main__":
    generate_figures()
