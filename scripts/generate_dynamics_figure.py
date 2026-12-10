"""Generate Figure 6: Asynchronous branch convergence and val-test generalization gap."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "runs"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUT_PATH = PROJECT_ROOT / "paper" / "figures" / "fig6_training_dynamics.png"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.dpi": 300,
    }
)


def main() -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=(11.8, 4.35), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )

    # ------------------------------------------------------------------
    # Panel (a): Asynchronous branch convergence in DUG-CPF (P2)
    # ------------------------------------------------------------------
    ax_vis = axes[0]
    ax_meta = ax_vis.twinx()

    seed_styles = [
        (42, "#1f77b4", (5, -14), (6, -13)),
        (123, "#2ca02c", (-34, 8), (-16, -14)),
        (2026, "#d62728", (4, 8), (-18, 9)),
    ]

    vis_lines = []
    meta_lines = []
    for seed, color, vis_off, meta_off in seed_styles:
        run_dir = RUNS_DIR / f"p2_dug_cpf_s{seed}"
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        val_best = json.loads((run_dir / "val_best_metrics.json").read_text(encoding="utf-8"))
        details = val_best["decoupled_details"]

        epochs = [int(row["epoch"]) for row in history]
        vis_f1 = [float(row["val_macro_f1"]) for row in history]
        meta_f1 = [float(row["val_meta_macro_f1"]) for row in history]
        ev = int(details["best_vis_epoch"])
        em = int(details["best_meta_epoch"])

        (lv,) = ax_vis.plot(
            epochs, vis_f1, color=color, linewidth=1.9, linestyle="-",
            label=f"Seed {seed} Visual ($e_v={ev}$)"
        )
        (lm,) = ax_meta.plot(
            epochs, meta_f1, color=color, linewidth=1.4, linestyle="--", alpha=0.82,
            label=f"Seed {seed} Meta ($e_m={em}$)"
        )
        vis_lines.append(lv)
        meta_lines.append(lm)

        ax_vis.scatter([ev], [vis_f1[ev - 1]], color=color, marker="o", s=50, zorder=5, edgecolor="white", linewidth=0.9)
        ax_meta.scatter([em], [meta_f1[em - 1]], color=color, marker="D", s=42, zorder=5, edgecolor="white", linewidth=0.9)

        ax_vis.annotate(
            f"$e_v={ev}$",
            xy=(ev, vis_f1[ev - 1]),
            xytext=vis_off,
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
            color=color,
        )
        ax_meta.annotate(
            f"$e_m={em}$",
            xy=(em, meta_f1[em - 1]),
            xytext=meta_off,
            textcoords="offset points",
            fontsize=7.8,
            color=color,
        )

    ax_vis.set_xlim(1, 20.5)
    ax_vis.set_xticks([1, 4, 8, 12, 16, 20])
    ax_vis.set_ylim(0.35, 0.87)
    ax_meta.set_ylim(0.025, 0.112)
    ax_vis.set_xlabel("Training Epoch")
    ax_vis.set_ylabel("Visual Branch Val Macro-F1 (solid)")
    ax_meta.set_ylabel("Clinical-Prior Branch Val Macro-F1 (dashed)", color="#444444")
    ax_vis.set_title("(a) Asynchronous Branch Convergence in DUG-CPF (P2)")
    ax_vis.grid(True, linestyle=":", alpha=0.45)

    handles = vis_lines + meta_lines
    labels = [h.get_label() for h in handles]
    ax_vis.legend(
        handles, labels, loc="lower right", ncol=2, frameon=True,
        facecolor="white", framealpha=0.92, fontsize=7.2, columnspacing=0.9
    )

    # ------------------------------------------------------------------
    # Panel (b): Validation-to-test generalization gap (3-seed mean)
    # ------------------------------------------------------------------
    ax_gap = axes[1]
    df = pd.read_csv(REPORTS_DIR / "summary_main.csv")

    models = [
        ("b1_convnext_ce", "B1\n(CE)"),
        ("b2_convnext_la_focal", "B2\n(LAF)"),
        ("b3_naive_concat", "B3\n(Concat)"),
        ("p1_proposed_rgf", "P1\n(FiLM V1)"),
        ("p2_dug_cpf", "P2\n(DUG-CPF)"),
    ]

    val_means, val_stds = [], []
    test_means, test_stds = [], []
    gaps = []
    for stem, _ in models:
        sub = df[df["config_stem"] == stem]
        vm, vs = float(sub["val_macro_f1"].mean()), float(sub["val_macro_f1"].std(ddof=1))
        tm, ts = float(sub["test_macro_f1"].mean()), float(sub["test_macro_f1"].std(ddof=1))
        val_means.append(vm)
        val_stds.append(vs)
        test_means.append(tm)
        test_stds.append(ts)
        gaps.append(tm - vm)

    x = np.arange(len(models))
    width = 0.34
    bars_val = ax_gap.bar(
        x - width / 2, val_means, width, yerr=val_stds, capsize=3,
        color="#4c72b0", edgecolor="#2f4b7c", label="Validation Macro-F1"
    )
    bars_test = ax_gap.bar(
        x + width / 2, test_means, width, yerr=test_stds, capsize=3,
        color="#55a868", edgecolor="#2d6a3e", label="Test Macro-F1"
    )

    for idx, (vm, vs, tm, ts, gap) in enumerate(zip(val_means, val_stds, test_means, test_stds, gaps)):
        top_y = max(vm + vs, tm + ts) + 0.008
        gap_color = "#c0392b" if abs(gap) >= 0.06 else "#333333"
        ax_gap.text(
            idx, top_y, f"$\\Delta={gap:+.3f}$",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=gap_color
        )

    ax_gap.set_xticks(x)
    ax_gap.set_xticklabels([label for _, label in models])
    ax_gap.set_ylim(0.65, 0.84)
    ax_gap.set_ylabel("Macro-F1 (3-seed mean $\\pm$ std)")
    ax_gap.set_title("(b) Validation-to-Test Generalization Gap")
    ax_gap.grid(axis="y", linestyle=":", alpha=0.45)
    ax_gap.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(pad=1.3)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
