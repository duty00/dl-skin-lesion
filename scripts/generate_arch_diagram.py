"""Generate a clean 300-DPI architecture diagram comparing P1 (V1) and P2 (V2 Ours)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_PATH = Path(__file__).resolve().parent.parent / "paper" / "figures" / "fig0_architecture.png"


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str,
    ec: str,
    fontsize: float = 8.5,
    bold: bool = False,
    text_color: str = "#1c2833",
) -> tuple[float, float, float, float]:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=text_color,
    )
    return (x, y, w, h)


def draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#34495e",
    lw: float = 1.4,
    rad: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=5,head_width=3",
        color=color,
        linewidth=lw,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


def main() -> int:
    fig, axes = plt.subplots(
        2, 1, figsize=(12.0, 7.2), gridspec_kw={"height_ratios": [1.0, 1.38]}
    )

    # ------------------------------------------------------------------
    # Panel (a): V1 Joint Gated FiLM (P1, +419,911 params)
    # ------------------------------------------------------------------
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    bg_a = FancyBboxPatch(
        (0.01, 0.04),
        0.98,
        0.90,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#faf5ff",
        edgecolor="#8e44ad",
        linewidth=1.2,
        linestyle="--",
    )
    ax.add_patch(bg_a)
    ax.text(
        0.025,
        0.87,
        "(a) V1 Baseline Extension: Joint Reliability-Gated FiLM (P1, +419,911 params)",
        fontsize=10.5,
        fontweight="bold",
        color="#5b2c6f",
    )

    draw_box(ax, 0.03, 0.52, 0.14, 0.22, "Dermoscopic\nImage (224x224)", "#ebf5fb", "#2e86c1", bold=True)
    draw_box(ax, 0.21, 0.52, 0.17, 0.22, "ConvNeXt-Tiny\nBackbone\nv (768-d)", "#d6eaf8", "#2874a6", bold=True)
    draw_box(ax, 0.03, 0.14, 0.14, 0.22, "Metadata\n(age, sex, loc)\n+ mask m", "#fef5e7", "#d35400", bold=True)
    draw_box(ax, 0.21, 0.14, 0.17, 0.22, "Metadata MLP\n+ Modality Drop\n(p=0.3)", "#fdebd0", "#ca6f1e")
    draw_box(
        ax,
        0.43,
        0.31,
        0.23,
        0.34,
        "FiLM (gamma, beta)\n+ 768-d Gate Net\n(+420K params)\nv_fused = v + g*(v_mod - v)",
        "#f4ecf7",
        "#7d3c98",
        fontsize=8.2,
        bold=True,
    )
    draw_box(ax, 0.70, 0.37, 0.115, 0.22, "Linear Head\n+ Aux Visual\nLoss", "#ebdef0", "#6c3483")
    draw_box(
        ax,
        0.855,
        0.18,
        0.12,
        0.58,
        "Diagnosed V1\nIssue:\nFiLM perturbs\npretrained v;\njoint gate\nstuck ~0.51\n(F1=0.7177)",
        "#fdedec",
        "#c0392b",
        fontsize=7.6,
        text_color="#922b21",
    )

    draw_arrow(ax, (0.17, 0.63), (0.21, 0.63))
    draw_arrow(ax, (0.17, 0.25), (0.21, 0.25))
    draw_arrow(ax, (0.38, 0.63), (0.43, 0.54))
    draw_arrow(ax, (0.38, 0.25), (0.43, 0.40))
    draw_arrow(ax, (0.66, 0.48), (0.70, 0.48))
    draw_arrow(ax, (0.815, 0.48), (0.855, 0.48), color="#c0392b", lw=1.2)

    # ------------------------------------------------------------------
    # Panel (b): V2 Decoupled Uncertainty-Gated Clinical Prior Fusion (P2)
    # ------------------------------------------------------------------
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    bg_b = FancyBboxPatch(
        (0.01, 0.03),
        0.98,
        0.92,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#f4fbf6",
        edgecolor="#1e8449",
        linewidth=1.5,
    )
    ax.add_patch(bg_b)
    ax.text(
        0.025,
        0.89,
        "(b) V2 Proposed: Decoupled Uncertainty-Gated Clinical Prior Fusion (P2, +2,189 params)",
        fontsize=10.5,
        fontweight="bold",
        color="#145a32",
    )

    # Top Visual Branch
    draw_box(ax, 0.03, 0.60, 0.135, 0.20, "Dermoscopic\nImage\n(224x224 RGB)", "#ebf5fb", "#2e86c1", bold=True)
    draw_box(ax, 0.205, 0.60, 0.165, 0.20, "ConvNeXt-Tiny\nVisual Encoder\n(768-d -> 7 logits)", "#d6eaf8", "#2874a6", bold=True)
    draw_box(ax, 0.41, 0.63, 0.105, 0.14, "Visual Logits\nz_vis (7-d)", "#d4efdf", "#1e8449", bold=True)
    draw_box(
        ax,
        0.40,
        0.46,
        0.125,
        0.11,
        "Independent Loss\nL_LA-Focal(z_vis, y)\nBest epoch e_v",
        "#e8f8f5",
        "#117a65",
        fontsize=7.6,
    )

    # Bottom Metadata Branch
    draw_box(ax, 0.03, 0.13, 0.135, 0.21, "Clinical Meta\n(age, sex, loc)\n+ mask m in {0,1}^3", "#fef5e7", "#d35400", bold=True)
    draw_box(ax, 0.205, 0.13, 0.165, 0.21, "Modality Drop (p=0.3)\n+ 2-Layer Prior MLP\n(32-d, drop=0.4)", "#fdebd0", "#ca6f1e", bold=True)
    draw_box(ax, 0.41, 0.16, 0.105, 0.14, "Prior Logits\nz_meta (7-d)", "#fcf3cf", "#b7950b", bold=True)
    draw_box(
        ax,
        0.40,
        0.045,
        0.125,
        0.09,
        "0.5 * L_LA-Focal\nBest epoch e_m",
        "#fef9e7",
        "#b7950b",
        fontsize=7.5,
    )

    # Gate & Fusion Block
    draw_box(
        ax,
        0.565,
        0.47,
        0.185,
        0.21,
        "Visual Uncertainty\nu(x) = H(softmax(z_vis))\n        / log(7)",
        "#ebf5fb",
        "#2471a3",
        fontsize=7.9,
    )
    draw_box(
        ax,
        0.565,
        0.20,
        0.185,
        0.21,
        "6-Param Gate (cal. on val)\ng = sig(w_u*u + w_m^T m + b)\n     * I(sum(m) > 0)",
        "#e9f7ef",
        "#1e8449",
        fontsize=7.8,
        bold=True,
    )
    draw_box(
        ax,
        0.79,
        0.32,
        0.185,
        0.34,
        "Uncertainty-Gated\nResidual Fusion\n\nz_fused = z_vis\n  + alpha * g * z_meta\n\nFallback (m=0):\nz_fused == z_vis",
        "#d5f5e3",
        "#145a32",
        fontsize=8.2,
        bold=True,
    )

    # Arrows
    draw_arrow(ax, (0.165, 0.70), (0.205, 0.70))
    draw_arrow(ax, (0.37, 0.70), (0.41, 0.70))
    draw_arrow(ax, (0.462, 0.63), (0.462, 0.57), color="#117a65")
    draw_arrow(ax, (0.515, 0.71), (0.79, 0.59), color="#145a32", lw=1.6, rad=-0.12)
    draw_arrow(ax, (0.515, 0.66), (0.565, 0.58), color="#2471a3")

    draw_arrow(ax, (0.165, 0.23), (0.205, 0.23))
    draw_arrow(ax, (0.37, 0.23), (0.41, 0.23))
    draw_arrow(ax, (0.462, 0.16), (0.462, 0.135), color="#b7950b")
    draw_arrow(ax, (0.515, 0.20), (0.88, 0.32), color="#b7950b", lw=1.6, rad=0.28)

    # mask m -> gate and u(x) -> gate -> fusion
    draw_arrow(ax, (0.10, 0.34), (0.565, 0.33), color="#d35400", lw=1.2, rad=-0.09)
    ax.text(0.29, 0.40, "mask m", fontsize=7.6, color="#a04000", fontweight="bold")
    draw_arrow(ax, (0.657, 0.47), (0.657, 0.41), color="#2471a3")
    draw_arrow(ax, (0.75, 0.31), (0.79, 0.46), color="#1e8449", lw=1.6)

    plt.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PATH, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved architecture diagram to {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
