"""Generate high-level conceptual architecture diagram for Neural AMR (outputs/manifold_amr_concept.png)."""

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#e7f5ff",
    edgecolor: str = "#1971c2",
    lw: float = 2.0,
    title_color: str = "#1a1a1a",
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.035",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    cy = y + h * (0.62 if subtitle else 0.50)
    ax.text(x + w / 2, cy, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=title_color, zorder=5)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=7.2, color="#495057", zorder=5)


def draw_arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    rad: float = 0.0,
    color: str = "#1971c2",
    lw: float = 1.9,
    ls: str = "-",
) -> None:
    arr = patches.FancyArrowPatch(
        p1,
        p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=4,
    )
    ax.add_patch(arr)


def generate_diagram() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.5), dpi=180)
    fig.patch.set_facecolor("white")

    # =========================================================================
    # Panel 1: Conflict + Kurtosis Subdivision Trigger
    # =========================================================================
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("1. Principled Subdivision Trigger", fontsize=11.5, fontweight="bold", pad=10, color="#1864ab")

    draw_box(
        ax, 0.14, 0.72, 0.72, 0.16,
        "Active Frontier Block (Depth d)",
        "Exact weighted gradient hooks: O(B·(D_in + D_out))",
        facecolor="#e7f5ff", edgecolor="#1971c2", title_color="#1864ab",
    )

    draw_box(
        ax, 0.06, 0.43, 0.40, 0.18,
        "Directional Conflict",
        "ρ = 1 − ||ḡ_w||² / E_w[||g_i||²] ≥ 0.78\n(Opposing sample pulls cancel)",
        facecolor="#fff4e6", edgecolor="#d9480f", title_color="#d9480f",
    )
    draw_box(
        ax, 0.54, 0.43, 0.40, 0.18,
        "Multi-Output Kurtosis",
        "κ_w = Σ α_k E[r_k⁴]/(E[r_k²])² ≥ 4.2\n(Universal κ = 3.0 on Gaussian noise)",
        facecolor="#f3f0ff", edgecolor="#6741d9", title_color="#5f3dc4",
    )

    draw_arrow(ax, (0.36, 0.71), (0.26, 0.62), color="#d9480f")
    draw_arrow(ax, (0.64, 0.71), (0.74, 0.62), color="#6741d9")

    draw_box(
        ax, 0.08, 0.17, 0.37, 0.15,
        "Both High → Subdivide!",
        "Spawn d → d+1 (0.0 loss jump)",
        facecolor="#d3f9d8", edgecolor="#2b8a3e", title_color="#1b4332",
    )
    draw_box(
        ax, 0.55, 0.17, 0.37, 0.15,
        "κ ≈ 3.0 → Noise / Smooth",
        "Refuse split (0 wasted FLOPs)",
        facecolor="#f8f9fa", edgecolor="#868e96", title_color="#495057",
    )
    draw_arrow(ax, (0.26, 0.42), (0.26, 0.33), color="#2b8a3e")
    draw_arrow(ax, (0.64, 0.42), (0.36, 0.33), color="#2b8a3e")
    draw_arrow(ax, (0.76, 0.42), (0.74, 0.33), color="#868e96", ls="--")

    ax.text(
        0.50, 0.06,
        "Separates localized multi-scale bottlenecks from uniform IID noise\nacross arbitrary output dimensions & sample weights (zero hardcoded quotas)",
        ha="center", va="center", fontsize=7.8, color="#495057",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9fa", "edgecolor": "#dee2e6"},
    )

    # =========================================================================
    # Panel 2: Decoupled Multi-Resolution Refinement & C^2 Quintic Skip
    # =========================================================================
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("2. Decoupled Refinement & C² Quintic Skip", fontsize=11.5, fontweight="bold", pad=10, color="#c92a2a")

    draw_box(
        ax, 0.12, 0.73, 0.54, 0.15,
        "Coarse Solver  y_{d-1}, h_{d-1}",
        "Stop-grad sg(·) prevents coarse/fine co-adaptation!",
        facecolor="#d3f9d8", edgecolor="#2b8a3e", title_color="#1b4332",
    )
    ax.text(0.03, 0.80, "x", ha="center", va="center", fontsize=10, fontweight="bold")
    draw_arrow(ax, (0.06, 0.80), (0.11, 0.80), color="#2b8a3e")

    sg_circ = patches.Circle((0.40, 0.62), 0.042, facecolor="#fff9db", edgecolor="#e67700", lw=1.8, zorder=5)
    ax.add_patch(sg_circ)
    ax.text(0.40, 0.62, "sg", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#d9480f", zorder=6)
    draw_arrow(ax, (0.40, 0.72), (0.40, 0.67), color="#e67700")

    draw_box(
        ax, 0.08, 0.37, 0.34, 0.18,
        "C² Quintic Zoom Gate",
        "g_d = ψ_C2(2.5σ(z_d)−1.25) = 0\nfor z_d ≤ 0 → EXIT EARLY",
        facecolor="#e7f5ff", edgecolor="#1971c2", title_color="#1864ab",
    )
    draw_box(
        ax, 0.47, 0.35, 0.44, 0.22,
        "3-Way Multi-Scale Core Δf_d",
        "¼ sin(ω_d z) ⊕ ¼ SiLU(ω_d z)/√ω_d ⊕ ½ SiLU(z)\nZero-init head → exact 0.0 birth jump",
        facecolor="#ffe3e3", edgecolor="#c92a2a", title_color="#a61e4d",
    )

    draw_arrow(ax, (0.36, 0.59), (0.25, 0.56), color="#1971c2")
    draw_arrow(ax, (0.44, 0.59), (0.63, 0.58), color="#c92a2a")
    draw_arrow(ax, (0.43, 0.46), (0.46, 0.46), color="#c92a2a")

    sum_circ = patches.Circle((0.84, 0.78), 0.045, facecolor="#f3f0ff", edgecolor="#6741d9", lw=2.0, zorder=5)
    ax.add_patch(sum_circ)
    ax.text(0.84, 0.78, "+", ha="center", va="center", fontsize=13, fontweight="bold", color="#5f3dc4", zorder=6)
    draw_arrow(ax, (0.67, 0.80), (0.79, 0.79), color="#2b8a3e")
    draw_arrow(ax, (0.82, 0.58), (0.84, 0.73), color="#c92a2a")
    draw_arrow(ax, (0.89, 0.78), (0.96, 0.78), color="#6741d9")
    ax.text(0.98, 0.78, "y_d", ha="center", va="center", fontsize=9.5, fontweight="bold")

    ax.text(
        0.50, 0.21,
        "Self-supervised BCE error indicator:  z_d > 0  ⇔  P(e_{d-1}(x) > τ_eff · EMA_MSE | x) > 1/3",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#c92a2a",
    )
    ax.text(
        0.50, 0.06,
        "Smooth ~85% domain exits at d=0 (1× FLOPs); ψ_C2(t) = 6t⁵−15t⁴+10t³\npreserves exact 0.0 & 1.0 with continuous ∇²_x y_hat for 2nd-order PINNs",
        ha="center", va="center", fontsize=7.7, color="#495057",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9fa", "edgecolor": "#dee2e6"},
    )

    # =========================================================================
    # Panel 3: Manifold-Localized AMR & Active Collocation in R^D
    # =========================================================================
    ax = axes[2]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("3. Manifold AMR & Active Querying in R^D", fontsize=11.5, fontweight="bold", pad=10, color="#2b8a3e")

    dom = patches.FancyBboxPatch(
        (0.10, 0.20), 0.80, 0.68,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor="#ebfbee", edgecolor="#2b8a3e", lw=2.0, zorder=1,
    )
    ax.add_patch(dom)

    ts = np.linspace(0.13, 0.87, 120)
    center_y = 0.30 + 0.52 * (ts - 0.13) + 0.09 * np.sin(5.0 * ts)
    ax.fill_between(
        ts,
        np.clip(center_y - 0.11, 0.21, 0.87),
        np.clip(center_y + 0.11, 0.21, 0.87),
        color="#ffe8cc",
        edgecolor="#fd7e14",
        linewidth=1.6,
        zorder=2,
    )

    sub_mask = (ts >= 0.44) & (ts <= 0.72)
    ts_sub = ts[sub_mask]
    cy_sub = center_y[sub_mask]
    ax.fill_between(
        ts_sub,
        cy_sub - 0.042,
        cy_sub + 0.042,
        color="#ffc9c9",
        edgecolor="#c92a2a",
        linewidth=2.0,
        zorder=3,
    )

    ax.text(
        0.28, 0.75,
        "Smooth Free-Flight (R^D)\nd = 0 only  (~85% states)\ng_1(x) = 0 → fast exit",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#2b8a3e", zorder=5,
    )
    ax.annotate(
        "Level-1 Stiff Pocket Ω_1\n(d = 1, ω_1 = 2.2 + MIS Active Query)",
        xy=(0.31, 0.47),
        xytext=(0.56, 0.27),
        ha="center",
        fontsize=7.7,
        fontweight="bold",
        color="#d9480f",
        arrowprops={"arrowstyle": "->", "color": "#d9480f", "lw": 1.6},
        zorder=6,
    )
    ax.annotate(
        "Nested Shock/Impact Core Ω_2 ⊂ Ω_1\n(d = 2, ω_2 = 4.84)",
        xy=(0.58, 0.62),
        xytext=(0.45, 0.82),
        ha="center",
        fontsize=7.8,
        fontweight="bold",
        color="#c92a2a",
        arrowprops={"arrowstyle": "->", "color": "#c92a2a", "lw": 1.6},
        zorder=6,
    )

    ax.text(
        0.50, 0.06,
        "Escapes 2^D octree blowup in D = 5–30 and focuses simulator/PDE queries\non g_1(x) > 0 with unbiased Multiple Importance Sampling (MIS) weights.",
        ha="center", va="center", fontsize=7.8, color="#495057",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9fa", "edgecolor": "#dee2e6"},
    )

    plt.tight_layout(w_pad=1.3)
    out = Path("outputs/manifold_amr_concept.png")
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Neural AMR concept diagram -> {out}")


if __name__ == "__main__":
    generate_diagram()
