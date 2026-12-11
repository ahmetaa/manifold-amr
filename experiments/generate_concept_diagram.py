"""
Generates the publication-grade hero overview diagram for `README.md`, `IDEA.md`, and `paper/`:
  - `outputs/manifold_amr_concept.png` (high-DPI raster banner for GitHub)
  - `paper/figures/fig1_overview.pdf` (if `paper/figures/` exists, vector PDF for LaTeX)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap

REPO_ROOT = Path(__file__).resolve().parents[1]


def _add_card(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    lw: float = 1.6,
    radius: float = 0.026,
    shadow: bool = True,
    zorder: int = 3,
) -> None:
    """Draw a rounded card whose outer bounding box is exact `(x, y, w, h)` (`pad=0`)."""
    if shadow:
        sh = patches.FancyBboxPatch(
            (x + 0.007, y - 0.009),
            w,
            h,
            boxstyle=f"round,pad=0.0,rounding_size={radius}",
            facecolor="#0f172a",
            edgecolor="none",
            alpha=0.07,
            zorder=zorder - 1,
        )
        ax.add_patch(sh)
    card = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(card)


def _arrow(
    ax: Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#334155",
    lw: float = 2.5,
    rad: float = 0.0,
    ls: str = "-",
    head_len: float = 8.8,
    head_wid: float = 5.4,
    zorder: int = 5,
) -> None:
    arr = patches.FancyArrowPatch(
        p1,
        p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"-|>,head_length={head_len},head_width={head_wid}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _naca0012_airfoil(n: int = 180) -> tuple[np.ndarray, np.ndarray]:
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * 0.12 * (
        0.2969 * np.sqrt(np.maximum(x, 1e-8))
        - 0.1260 * x
        - 0.3516 * (x ** 2)
        + 0.2843 * (x ** 3)
        - 0.1015 * (x ** 4)
    )
    xu = np.concatenate([x[::-1], x[1:]])
    yu = np.concatenate([yt[::-1], -yt[1:]])
    aoa = np.deg2rad(-7.0)
    xr = (xu - 0.35) * np.cos(aoa) - yu * np.sin(aoa)
    yr = (xu - 0.35) * np.sin(aoa) + yu * np.cos(aoa)
    return xr, yr


def generate_diagram(out_path: Path | None = None, pdf_path: Path | None = None) -> None:
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    fig = plt.figure(figsize=(17.2, 5.50), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    outer = gridspec.GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1.01, 1.27, 1.03],
        wspace=0.155,
        left=0.035,
        right=0.985,
        top=0.875,
        bottom=0.095,
    )

    # Top suptitle banner
    fig.text(
        0.51,
        0.955,
        "Manifold-Localized Neural AMR  —  $C^2$ Level-Set Error Gating & Unbiased MIS Active Collocation",
        ha="center",
        va="center",
        fontsize=13.2,
        fontweight="bold",
        color="#0f172a",
    )

    # =========================================================================
    # PANEL A: Continuous Manifold Zoom + Active MIS Sampling in R^D
    # =========================================================================
    ax_a = fig.add_subplot(outer[0])
    gx = np.linspace(-1.0, 1.0, 320)
    gy = np.linspace(-1.0, 1.0, 320)
    xx, yy = np.meshgrid(gx, gy)

    # Clean, calm smooth-bulk background (no contour lines!) so ONLY the learned
    # error-gate collars Omega_1 and Omega_2 appear as level-set boundaries.
    phi = yy - (0.34 * (xx ** 2) + 0.44 * xx - 0.14)
    core_env = np.exp(-((xx - 0.22) ** 2) / 0.20)
    gentle_bg = 0.5 * (yy + 1.0) + 0.18 * (1.0 - xx)
    cmap_bulk = LinearSegmentedColormap.from_list(
        "amr_clean_bulk", ["#eff6ff", "#f8fafc", "#e0f2fe"], N=256
    )
    ax_a.imshow(
        gentle_bg,
        extent=(-1.0, 1.0, -1.0, 1.0),
        origin="lower",
        cmap=cmap_bulk,
        aspect="auto",
        alpha=0.92,
        zorder=1,
    )

    # Subtle Cartesian reference grid contrasting rigid 2^D coordinate cells vs curved O(D) manifold
    for gl in np.linspace(-0.75, 0.75, 7):
        ax_a.axhline(gl, color="#94a3b8", lw=0.55, alpha=0.22, zorder=1)
        ax_a.axvline(gl, color="#94a3b8", lw=0.55, alpha=0.22, zorder=1)

    # Level-1 and Level-2 Gate Collars (warm amber -> deep red strictly inside active collars)
    d1_score = np.exp(-(phi ** 2) / 0.055) * (0.65 + 0.35 * core_env)
    d2_score = np.exp(-(phi ** 2) / 0.011) * core_env
    ax_a.contourf(xx, yy, d1_score, levels=[0.36, 2.0], colors=["#fed7aa"], alpha=0.78, zorder=2)
    ax_a.contour(xx, yy, d1_score, levels=[0.36], colors=["#ea580c"], linewidths=1.9, linestyles="-", zorder=3)
    ax_a.contourf(xx, yy, d2_score, levels=[0.46, 2.0], colors=["#fca5a5"], alpha=0.84, zorder=3)
    ax_a.contour(xx, yy, d2_score, levels=[0.46], colors=["#b91c1c"], linewidths=2.1, linestyles="-", zorder=4)

    xc = np.linspace(-1.0, 1.0, 250)
    yc = 0.34 * (xc ** 2) + 0.44 * xc - 0.14
    ax_a.plot(
        xc,
        yc,
        color="#7f1d1d",
        lw=2.3,
        ls="--",
        zorder=5,
        label="Shock / Contact Manifold",
    )

    # Scatter sample points: sparse uniform bulk + dense MIS active queries inside Omega_1
    rng = np.random.default_rng(19)
    unif_xy = rng.uniform(-0.94, 0.94, size=(42, 2))
    ax_a.scatter(
        unif_xy[:, 0],
        unif_xy[:, 1],
        s=22,
        color="#475569",
        alpha=0.72,
        edgecolors="white",
        linewidths=0.45,
        zorder=6,
        label="Phase-1 Uniform ($w_{\\mathrm{MIS}}$ anchor)",
    )
    act_x = rng.uniform(-0.85, 0.90, size=68)
    act_y = 0.34 * (act_x ** 2) + 0.44 * act_x - 0.14 + rng.normal(0.0, 0.085, size=68)
    keep = (act_y > -0.95) & (act_y < 0.95)
    ax_a.scatter(
        act_x[keep],
        act_y[keep],
        s=34,
        marker="*",
        color="#dc2626",
        edgecolors="#7f1d1d",
        linewidths=0.35,
        zorder=7,
        label="Phase-2 Active Gate ($g_1 > 0$)",
    )

    ax_a.text(
        -0.93,
        0.88,
        "Smooth Bulk (~88%)\n$g_1(x) = 0 \\rightarrow$ Early Exit ($1\\times$ FLOPs)",
        fontsize=8.2,
        fontweight="bold",
        color="#1e3a8a",
        va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#93c5fd", alpha=0.96),
        zorder=8,
    )
    ax_a.annotate(
        "Level-1 Collar $\\Omega_1$\n($g_1 > 0$, $\\omega_1 = 2.2$)",
        xy=(-0.50, -0.28),
        xytext=(-0.93, 0.25),
        fontsize=8.0,
        fontweight="bold",
        color="#9a3412",
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.75,head_width=0.42",
            connectionstyle="arc3,rad=0.10",
            color="#ea580c",
            lw=1.8,
        ),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff7ed", edgecolor="#fdba74", alpha=0.96),
        zorder=8,
    )
    ax_a.annotate(
        "Level-2 Shock Core $\\Omega_2$\n($g_1 g_2 > 0$, $\\omega_2 = 4.84$)",
        xy=(0.25, -0.02),
        xytext=(-0.08, -0.54),
        fontsize=8.0,
        fontweight="bold",
        color="#991b1b",
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.75,head_width=0.42",
            connectionstyle="arc3,rad=-0.10",
            color="#b91c1c",
            lw=1.8,
        ),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#fca5a5", alpha=0.96),
        zorder=8,
    )

    ax_a.set_xlim(-1.0, 1.0)
    ax_a.set_ylim(-1.0, 1.0)
    ax_a.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_a.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_a.tick_params(labelsize=8.0, colors="#475569")
    for sp in ax_a.spines.values():
        sp.set_edgecolor("#cbd5e1")
    ax_a.set_xlabel("Ambient State / Coordinate Space $\\mathbb{R}^D$ ($O(D)$ vs. $2^D$ Octrees)", fontsize=8.8, color="#1e293b")
    ax_a.set_title("A. Level-Set Manifold Zoom & MIS Active Collocation", fontsize=10.6, fontweight="bold", color="#0f172a", pad=8)
    ax_a.legend(loc="lower right", fontsize=7.15, framealpha=0.95, edgecolor="#cbd5e1")

    # =========================================================================
    # PANEL B: Architecture Schematic + Embedded C^2 Quintic Gate Curve
    # =========================================================================
    ax_b = fig.add_subplot(outer[1])
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.0)
    ax_b.axis("off")
    ax_b.set_title("B. Decoupled Multi-Scale Hierarchy & 3-Line Operator Head", fontsize=10.6, fontweight="bold", color="#0f172a", pad=8)

    # Outer subtle panel border
    _add_card(ax_b, 0.008, 0.012, 0.984, 0.972, facecolor="#f8fafc", edgecolor="#e2e8f0", lw=1.1, radius=0.025, shadow=False, zorder=1)

    # 1. Input x card (exact x: 0.024..0.134, y: 0.750..0.910)
    _add_card(ax_b, 0.024, 0.750, 0.110, 0.160, facecolor="#f1f5f9", edgecolor="#475569", lw=1.6, radius=0.022)
    ax_b.text(0.079, 0.855, "Input $x$", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f172a", zorder=6)
    ax_b.text(0.079, 0.792, "$x \\in \\mathbb{R}^D$", ha="center", va="center", fontsize=7.6, color="#475569", zorder=6)

    # Bold arrow: Input x -> Coarse Trunk
    _arrow(ax_b, (0.138, 0.830), (0.194, 0.830), color="#059669", lw=2.6)

    # 2. Coarse Trunk / Operator Backbone card (exact x: 0.198..0.734, y: 0.742..0.918)
    _add_card(ax_b, 0.198, 0.742, 0.536, 0.176, facecolor="#ecfdf5", edgecolor="#059669", lw=1.8, radius=0.025)
    ax_b.text(
        0.466,
        0.862,
        "Coarse Trunk $f_0(x)$  or  Backbone (Transolver-3)",
        ha="center",
        va="center",
        fontsize=7.75,
        fontweight="bold",
        color="#065f46",
        zorder=6,
    )
    ax_b.text(
        0.466,
        0.788,
        "Smooth bulk prediction $\\hat{y}_0(x)$ + latent features $h_0(x)$",
        ha="center",
        va="center",
        fontsize=7.25,
        color="#047857",
        zorder=6,
    )

    # Bold arrow: Coarse Trunk -> (+) sum node
    _arrow(ax_b, (0.738, 0.830), (0.798, 0.830), color="#059669", lw=2.6)
    ax_b.text(0.766, 0.874, "$\\hat{y}_0(x)$", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#065f46", zorder=7)

    # 3. Output Sum Circle (+, aspect-corrected true circle) & Final Prediction Badge
    sum_c = patches.Ellipse((0.830, 0.830), width=0.052, height=0.076, facecolor="#f5f3ff", edgecolor="#7c3aed", lw=2.0, zorder=6)
    ax_b.add_patch(sum_c)
    ax_b.text(0.830, 0.830, "$+$", ha="center", va="center", fontsize=12.0, fontweight="bold", color="#6d28d9", zorder=7)

    _arrow(ax_b, (0.860, 0.830), (0.914, 0.830), color="#7c3aed", lw=2.6)
    _add_card(ax_b, 0.918, 0.780, 0.058, 0.100, facecolor="#f5f3ff", edgecolor="#7c3aed", lw=1.5, radius=0.018, shadow=False)
    ax_b.text(0.947, 0.830, "$\\hat{y}_L(x)$", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#4c1d95", zorder=7)

    # 4. Stop-Gradient Badge (exact x: 0.353..0.583, y: 0.582..0.656)
    _arrow(ax_b, (0.468, 0.738), (0.468, 0.660), color="#d97706", lw=2.6)
    ax_b.text(0.506, 0.703, "$h_0(x)$", ha="left", va="center", fontsize=7.4, fontweight="bold", color="#b45309", zorder=7)

    _add_card(ax_b, 0.353, 0.582, 0.230, 0.074, facecolor="#fffbeb", edgecolor="#d97706", lw=1.6, radius=0.020, shadow=False)
    ax_b.text(
        0.468,
        0.619,
        "Stop-Grad $\\mathrm{sg}(h_0)$",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#b45309",
        zorder=6,
    )

    # Bold branching arrows from Stop-Grad -> Gate & Refinement Core
    _arrow(ax_b, (0.388, 0.578), (0.235, 0.494), color="#2563eb", lw=2.5, rad=0.08)
    _arrow(ax_b, (0.548, 0.578), (0.695, 0.494), color="#dc2626", lw=2.5, rad=-0.08)

    # 5. Localized C^2 Zoom Gate Card (exact x: 0.026..0.418, y: 0.172..0.488)
    _add_card(ax_b, 0.026, 0.172, 0.392, 0.316, facecolor="#eff6ff", edgecolor="#2563eb", lw=1.8, radius=0.025)
    ax_b.text(
        0.222,
        0.456,
        "$C^2$ Quintic Error Gate $g_d$",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color="#1e40af",
        zorder=6,
    )
    ax_b.text(
        0.222,
        0.412,
        "$\\psi_{C^2}(t) = 6t^5 - 15t^4 + 10t^3$   |   $\\chi^2_{K_{\\mathrm{eff}}}$ BCE",
        ha="center",
        va="center",
        fontsize=7.0,
        color="#1e3a8a",
        zorder=6,
    )

    # Embedded mini plot contrasting C^2 quintic compact-support knots vs standard Sigmoid & Step
    inset_g = ax_b.inset_axes((0.056, 0.210, 0.344, 0.174), zorder=7)
    ln9 = float(np.log(9.0))
    zz = np.linspace(-2.25, 3.45, 300)
    sig = 1.0 / (1.0 + np.exp(-zz))
    tt = np.clip(2.5 * sig - 1.25, 0.0, 1.0)
    gg = (tt ** 3) * (10.0 - 15.0 * tt + 6.0 * (tt ** 2))

    inset_g.axvspan(-2.25, 0.0, color="#dbeafe", alpha=0.72)
    inset_g.axvline(0.0, color="#94a3b8", ls="--", lw=0.8, alpha=0.7)
    inset_g.axvline(ln9, color="#94a3b8", ls="--", lw=0.8, alpha=0.7)
    inset_g.axhline(0.0, color="#cbd5e1", lw=0.7, zorder=1)

    # 1. Hard step (discontinuous derivative at z=0)
    inset_g.plot(zz, (zz > 0).astype(float), ":", color="#dc2626", lw=1.1, alpha=0.85, zorder=2)
    # 2. Standard Sigmoid sigma(z) > 0 everywhere (never hits 0 -> cannot skip FLOPs!)
    inset_g.plot(zz, sig, "--", color="#d97706", lw=1.65, zorder=3)
    # 3. C^2 Quintic Gate: exact flat 0 for z <= 0, exact flat 1 for z >= ln 9, C^2 knots at 0 and ln 9
    inset_g.plot(zz, gg, "-", color="#1d4ed8", lw=2.35, zorder=4)
    inset_g.plot([0.0, ln9], [0.0, 1.0], "o", color="#1d4ed8", markeredgecolor="#ffffff", markeredgewidth=0.7, markersize=4.8, zorder=5)

    inset_g.text(-1.14, 0.68, "Sigmoid $\\sigma(z)>0$\n(no skip)", ha="center", va="center", fontsize=5.85, fontweight="bold", color="#b45309")
    inset_g.text(-1.14, -0.155, "$g_d \\equiv 0$ (Skip!)", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#1e40af")
    inset_g.text(2.15, 0.30, "$C^2$ knots ($\\bullet$)\n$g'=g''=0$", ha="center", va="center", fontsize=5.9, color="#0f172a")

    inset_g.set_xlim(-2.25, 3.45)
    inset_g.set_ylim(-0.28, 1.16)
    inset_g.set_xticks([0.0, ln9])
    inset_g.set_xticklabels(["$0$", "$\\ln 9$"], fontsize=6.0, color="#1e293b")
    inset_g.set_yticks([0, 1])
    inset_g.tick_params(axis="y", labelsize=6.0, pad=1.5)
    inset_g.tick_params(axis="x", labelsize=6.0, pad=1.2, length=2.2)
    for sp in inset_g.spines.values():
        sp.set_edgecolor("#93c5fd")

    # Bold gating arrow: Gate -> Refinement Core (length 0.088!)
    _arrow(ax_b, (0.422, 0.330), (0.506, 0.330), color="#2563eb", lw=2.6)
    ax_b.text(
        0.463,
        0.378,
        "$g_d > 0$\ngate",
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color="#1d4ed8",
        zorder=7,
    )

    # 6. RefinementCore Card (exact x: 0.510..0.974, y: 0.172..0.488)
    _add_card(ax_b, 0.510, 0.172, 0.464, 0.316, facecolor="#fef2f2", edgecolor="#dc2626", lw=1.8, radius=0.025)
    ax_b.text(
        0.742,
        0.450,
        "Refinement Core $\\Delta f_d(x, \\mathrm{sg}(h_{d-1}))$",
        ha="center",
        va="center",
        fontsize=8.35,
        fontweight="bold",
        color="#991b1b",
        zorder=6,
    )
    ax_b.text(
        0.742,
        0.354,
        "$\\left[\\sin(\\omega_d z_{\\mathrm{w}}) \\;\\oplus\\; \\frac{\\mathrm{SiLU}(\\omega_d z_{\\mathrm{k}})}{\\sqrt{\\omega_d}} \\;\\oplus\\; \\mathrm{SiLU}(z_{\\mathrm{c}})\\right]$\n"
        "• Zero-init readout ($0.0$ split jump)\n"
        "• Zero-sync Triton + ROI-safe CUDAGraph",
        ha="center",
        va="center",
        fontsize=7.1,
        color="#7f1d1d",
        linespacing=1.35,
        zorder=6,
    )
    ax_b.text(
        0.742,
        0.214,
        "Executed ONLY where $g_d(x) > 0$ (2.4%–13% duty)",
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fee2e2", edgecolor="#fca5a5"),
        zorder=6,
    )

    # Bold residual arrow: Refinement Core -> (+) sum circle
    _arrow(ax_b, (0.830, 0.492), (0.830, 0.788), color="#dc2626", lw=2.7)
    ax_b.text(
        0.848,
        0.635,
        "$g_d \\cdot \\Delta f_d$",
        ha="left",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#fff1f2", edgecolor="#fecdd3"),
        zorder=7,
    )

    # 7. Bottom equation summary pill inside Panel B
    _add_card(ax_b, 0.026, 0.036, 0.948, 0.098, facecolor="#ffffff", edgecolor="#cbd5e1", lw=1.2, radius=0.020, shadow=False)
    ax_b.text(
        0.50,
        0.085,
        "$\\hat{y}_L(x) = f_0(x) + \\sum_{d=1}^{L} \\left(\\prod_{k=1}^{d} g_k(x, h_{k-1})\\right) \\Delta f_d(x, h_{d-1})$"
        "   |   Fixed-Depth ($0$ hooks) or Dynamic ($\\rho_{\\mathrm{conflict}}, \\kappa$)",
        ha="center",
        va="center",
        fontsize=7.05,
        color="#1e293b",
        zorder=6,
    )

    # =========================================================================
    # PANEL C: Empirical Payoff — Airfoil Boundary-Layer Zoom & 81 Hz Control
    # =========================================================================
    sub_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[2], height_ratios=[1.12, 0.92], hspace=0.34)

    # Top C1: AirfRANS Airfoil Unstructured Boundary-Layer Zoom (2.4% duty cycle)
    ax_c1 = fig.add_subplot(sub_c[0])
    xa, ya = _naca0012_airfoil(200)
    rng_af = np.random.default_rng(42)

    n_free = 420
    fx = rng_af.uniform(-0.62, 0.88, n_free)
    fy = rng_af.uniform(-0.36, 0.36, n_free)
    dists = np.min((fx[:, None] - xa[None, :]) ** 2 + (fy[:, None] - ya[None, :]) ** 2, axis=1)
    keep_f = dists > 0.0022
    ax_c1.scatter(fx[keep_f], fy[keep_f], s=6.5, color="#94a3b8", alpha=0.45, label="Freestream $d=0$ (97.6%)")

    idx_bl = rng_af.choice(len(xa), size=135, replace=True)
    le_idx = np.where(xa < -0.18)[0]
    idx_le = rng_af.choice(le_idx, size=75, replace=True)
    all_idx = np.concatenate([idx_bl, idx_le])
    normals_x = xa[all_idx] - (-0.10)
    normals_y = ya[all_idx] * 3.5
    n_len = np.hypot(normals_x, normals_y) + 1e-6
    offset = np.abs(rng_af.normal(0.012, 0.014, size=len(all_idx)))
    bx = xa[all_idx] + (normals_x / n_len) * offset
    by = ya[all_idx] + (normals_y / n_len) * offset
    ax_c1.scatter(bx, by, s=14, color="#dc2626", alpha=0.88, zorder=4, label="ActiveAMR Head (2.4% zoom)")

    ax_c1.fill(xa, ya, facecolor="#1e293b", edgecolor="#0f172a", lw=1.4, zorder=5)
    ax_c1.text(
        0.85,
        0.31,
        "Transolver-3 + NeuralAMRHead\n• $-22.1\\%$ Near-Wall MSE\n• $-30.1\\%$ Suction-Cliff MSE\n• $10.27\\%$ $p_{\\mathrm{wall}}$ Rel $L_2$",
        ha="right",
        va="top",
        fontsize=7.35,
        fontweight="bold",
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#fca5a5", alpha=0.95),
        zorder=6,
    )
    ax_c1.set_xlim(-0.62, 0.88)
    ax_c1.set_ylim(-0.35, 0.35)
    ax_c1.set_xticks([])
    ax_c1.set_yticks([])
    for sp in ax_c1.spines.values():
        sp.set_edgecolor("#cbd5e1")
    ax_c1.set_title("C1. AirfRANS CFD Plug-In (ICML'26 Transolver-3)", fontsize=9.8, fontweight="bold", color="#0f172a", pad=6)
    ax_c1.legend(loc="lower left", fontsize=7.1, framealpha=0.94, edgecolor="#cbd5e1")

    # Bottom C2: High-D Robotics Active Contact & Real-Time MPPI Control Comparison
    ax_c2 = fig.add_subplot(sub_c[1])
    methods = ["ResNet-L\n(Uniform)", "ResNet-L\n(+Ens Data)", "5× Deep\nEnsemble", "Tree-AMR\n(Active+MIS)"]
    returns = [296.0, 417.4, 553.7, 460.6]
    hz_vals = [49.4, 46.2, 17.1, 81.4]
    bar_cols = ["#94a3b8", "#60a5fa", "#fb923c", "#dc2626"]

    x_pos = np.arange(len(methods))
    bars = ax_c2.bar(x_pos, returns, width=0.54, color=bar_cols, alpha=0.90, edgecolor="#334155", linewidth=0.8)
    ax_c2.set_xticks(x_pos)
    ax_c2.set_xticklabels(methods, fontsize=7.6, color="#1e293b")
    ax_c2.set_ylabel("MPPI Return", fontsize=8.2, color="#1e293b")
    ax_c2.set_ylim(0, 710)
    ax_c2.tick_params(axis="y", labelsize=7.5, colors="#475569")
    ax_c2.grid(True, axis="y", alpha=0.28)
    for sp in ax_c2.spines.values():
        sp.set_edgecolor("#cbd5e1")
    for idx_b, (b, ret, hz) in enumerate(zip(bars, returns, hz_vals)):
        lbl = f"{ret:.0f}\n({hz:.0f} Hz)"
        ax_c2.text(
            b.get_x() + b.get_width() / 2.0,
            ret + 14,
            lbl,
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold" if idx_b == 3 else "normal",
            color="#991b1b" if idx_b == 3 else "#334155",
        )
    ax_c2.set_title("C2. 23D HalfCheetah GPU MPPI Return & Speed", fontsize=9.8, fontweight="bold", color="#0f172a", pad=6)

    target = out_path if out_path is not None else (REPO_ROOT / "outputs" / "manifold_amr_concept.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=220)
    if pdf_path is not None:
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved Neural AMR overview figure -> {target}")


if __name__ == "__main__":
    pdf_default = REPO_ROOT / "paper" / "figures" / "fig1_overview.pdf"
    generate_diagram(
        out_path=REPO_ROOT / "outputs" / "manifold_amr_concept.png",
        pdf_path=pdf_default if pdf_default.parent.exists() else None,
    )
