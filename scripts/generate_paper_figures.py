"""Generate 5 publication-quality 300-DPI figures and Grad-CAM error analysis for the LNCS paper."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (  # noqa: E402
    CLASS_NAMES,
    HAM10000Dataset,
    build_transforms,
)
from src.utils import load_trained_run  # noqa: E402

FIG_DIR = PROJECT_ROOT / "paper" / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"
RUNS_DIR = PROJECT_ROOT / "runs"
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_CSV = DATA_DIR / "processed" / "splits.csv"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
    }
)

MODEL_ORDER = [
    ("b1_convnext_ce", "B1: Image + CE", "#7f8c8d"),
    ("b2_convnext_la_focal", "B2: Image + LA-Focal", "#1f77b4"),
    ("b3_naive_concat", "B3: Naive Concat", "#ff7f0e"),
    ("p1_proposed_rgf", "P1: Gated FiLM (V1)", "#9467bd"),
    ("p2_dug_cpf", "P2: Decoupled UGF (Ours)", "#2ca02c"),
]


class VisualBranchWrapper(nn.Module):
    """Thin wrapper exposing visual_encoder logits for pytorch-grad-cam."""

    def __init__(self, visual_encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = visual_encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


def plot_fig1_eda(splits_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # (a) Image-level vs unique-lesion counts per class
    img_counts = splits_df["dx"].value_counts()
    les_df = splits_df.drop_duplicates("lesion_id")
    les_counts = les_df["dx"].value_counts()
    order = img_counts.index.tolist()[::-1]

    y = np.arange(len(order))
    h = 0.36
    img_vals = [int(img_counts[c]) for c in order]
    les_vals = [int(les_counts[c]) for c in order]
    malignant = {"mel", "bcc", "akiec"}

    axes[0].barh(y + h / 2, img_vals, height=h, color="#2b5c8f", label="Images (N=10,015)")
    axes[0].barh(y - h / 2, les_vals, height=h, color="#7fb3d5", label="Unique Lesions (N=7,470)")
    axes[0].set_xscale("log")
    axes[0].set_xlim(40, 18000)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{c}*" if c in malignant else c for c in order], fontweight="bold")
    axes[0].set_xlabel("Sample Count (log scale)")
    axes[0].set_title("(a) Class Imbalance: 58.3x (Images) / 74.0x (Lesions)")
    axes[0].legend(loc="lower right", frameon=True)
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    for yi, iv, lv in zip(y, img_vals, les_vals):
        axes[0].text(iv * 1.08, yi + h / 2, f"{iv:,}", va="center", fontsize=8)
        axes[0].text(lv * 1.08, yi - h / 2, f"{lv:,}", va="center", fontsize=8, color="#333333")
    axes[0].text(
        0.52,
        0.22,
        "* malignant / premalignant",
        transform=axes[0].transAxes,
        fontsize=8,
        color="#a93226",
    )

    # (b) Multi-image lesions histogram
    per_les = splits_df.groupby("lesion_id").size().value_counts().sort_index()
    ks = per_les.index.tolist()
    vals = per_les.values.tolist()
    colors = ["#4a90e2" if k == 1 else "#e67e22" for k in ks]
    bars = axes[1].bar(ks, vals, color=colors, edgecolor="#333333", linewidth=0.6)
    axes[1].set_xticks(ks)
    axes[1].set_xlabel("Images per Unique Lesion (lesion_id)")
    axes[1].set_ylabel("Number of Unique Lesions")
    axes[1].set_title("(b) Multi-Image Lesions Motivating Grouped Splits")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    multi_cnt = sum(v for k, v in zip(ks, vals) if k > 1)
    multi_pct = 100.0 * multi_cnt / sum(vals)
    for bar, v in zip(bars, vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 80, f"{v:,}", ha="center", fontsize=8)
    axes[1].annotate(
        f"Multi-view lesions:\n{multi_cnt:,} / {sum(vals):,} ({multi_pct:.2f}%)\n-> leakage risk if split randomly",
        xy=(2.2, vals[1] if len(vals) > 1 else 1000),
        xytext=(2.6, max(vals) * 0.62),
        arrowprops={"arrowstyle": "->", "color": "#c0392b", "lw": 1.2},
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#fef5e7", "ec": "#e67e22"},
    )

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_eda.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fig2_robustness_multiseed() -> None:
    main_df = pd.read_csv(REPORTS_DIR / "summary_main.csv")
    miss_df = pd.read_csv(REPORTS_DIR / "summary_missing_meta.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))

    # (a) 3-seed mean +- std grouped bar chart
    metrics = [
        ("test_macro_f1", "Macro-F1"),
        ("test_bal_acc", "Balanced Acc."),
        ("test_mal_recall", "Malignant Recall"),
    ]
    x = np.arange(len(metrics))
    width = 0.15
    offsets = np.linspace(-2 * width, 2 * width, len(MODEL_ORDER))

    for off, (stem, label, color) in zip(offsets, MODEL_ORDER):
        sub = main_df[main_df["config_stem"] == stem]
        means = [float(sub[m].mean()) for m, _ in metrics]
        stds = [float(sub[m].std(ddof=1)) for m, _ in metrics]
        bars = axes[0].bar(
            x + off,
            means,
            width=width,
            yerr=stds,
            capsize=2.5,
            label=label,
            color=color,
            edgecolor="#222222",
            linewidth=0.5,
            error_kw={"elinewidth": 1.0},
        )
        for b, m_val, s_val in zip(bars, means, stds):
            axes[0].text(
                b.get_x() + b.get_width() / 2,
                m_val + s_val + 0.004,
                f"{m_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
            )

    axes[0].set_ylim(0.62, 0.875)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m[1] for m in metrics], fontweight="bold")
    axes[0].set_ylabel("Test Score (3-Seed Mean ± Std)")
    axes[0].set_title("(a) 3-Seed Performance Comparison on Lesion-Grouped Test")
    axes[0].legend(loc="lower right", frameon=True, ncol=1, fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # (b) Missing metadata stress test (0%, 25%, 50%, 100%)
    rates = [0, 25, 50, 100]
    cols = ["f1_m000", "f1_m025", "f1_m050", "f1_m100"]
    markers = ["o", "s", "^", "D", "P"]

    for (stem, label, color), mk in zip(MODEL_ORDER, markers):
        sub = miss_df[miss_df["config_stem"] == stem]
        means = np.array([float(sub[c].mean()) for c in cols])
        stds = np.array([float(sub[c].std(ddof=1)) for c in cols])
        lw = 2.4 if stem == "p2_dug_cpf" else 1.6
        ls = "--" if stem in ("b1_convnext_ce", "b2_convnext_la_focal") else "-"
        axes[1].plot(rates, means, marker=mk, linewidth=lw, linestyle=ls, color=color, label=label)
        axes[1].fill_between(rates, means - stds, means + stds, color=color, alpha=0.10)

    axes[1].set_xticks(rates)
    axes[1].set_xticklabels(["0%", "25%", "50%", "100%"])
    axes[1].set_ylim(0.685, 0.775)
    axes[1].set_xlabel("Missing Clinical Metadata Rate at Test Time")
    axes[1].set_ylabel("Test Macro-F1 (3-Seed Mean ± Std)")
    axes[1].set_title("(b) Robustness Under Synthetic Metadata Dropout")
    axes[1].legend(loc="lower left", frameon=True, fontsize=8)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_robustness_multiseed.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fig3_confusion_perclass() -> None:
    b1_m = json.loads((RUNS_DIR / "b1_convnext_ce_s42" / "test_metrics.json").read_text())[
        "results_by_missing_rate"
    ]["missing_0.00"]
    b2_m = json.loads((RUNS_DIR / "b2_convnext_la_focal_s42" / "test_metrics.json").read_text())[
        "results_by_missing_rate"
    ]["missing_0.00"]
    p2_m = json.loads((RUNS_DIR / "p2_dug_cpf_s42" / "test_metrics.json").read_text())[
        "results_by_missing_rate"
    ]["missing_0.00"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), gridspec_kw={"width_ratios": [1.1, 1.15]})

    cm = np.asarray(p2_m["confusion_matrix"], dtype=np.float64)
    cm_pct = 100.0 * cm / np.maximum(1.0, cm.sum(axis=1, keepdims=True))
    annot = np.empty_like(cm, dtype=object)
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            annot[i, j] = f"{cm_pct[i, j]:.1f}%\n({int(cm[i, j])})"

    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        annot_kws={"size": 7.2},
        ax=axes[0],
    )
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("True Class")
    axes[0].set_title("(a) P2 (Decoupled UGF, seed=42) Test Confusion Matrix")

    # (b) Per-class Recall comparison
    malignant = {"mel", "bcc", "akiec"}
    x = np.arange(len(CLASS_NAMES))
    w = 0.25
    b1_rec = [b1_m["per_class"][c]["recall"] for c in CLASS_NAMES]
    b2_rec = [b2_m["per_class"][c]["recall"] for c in CLASS_NAMES]
    p2_rec = [p2_m["per_class"][c]["recall"] for c in CLASS_NAMES]

    axes[1].bar(x - w, b1_rec, width=w, color="#7f8c8d", label="B1: Image + CE")
    axes[1].bar(x, b2_rec, width=w, color="#1f77b4", label="B2: Image + LA-Focal")
    axes[1].bar(x + w, p2_rec, width=w, color="#2ca02c", label="P2: Decoupled UGF (Ours)")

    for xi, r1, r2, r3 in zip(x, b1_rec, b2_rec, p2_rec):
        axes[1].text(xi - w, r1 + 0.012, f"{r1:.2f}", ha="center", fontsize=6.8, rotation=90)
        axes[1].text(xi, r2 + 0.012, f"{r2:.2f}", ha="center", fontsize=6.8, rotation=90)
        axes[1].text(xi + w, r3 + 0.012, f"{r3:.2f}", ha="center", fontsize=6.8, rotation=90)

    axes[1].set_ylim(0.0, 1.15)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{c}*" if c in malignant else c for c in CLASS_NAMES], fontweight="bold")
    axes[1].set_ylabel("Test Recall")
    axes[1].set_title("(b) Per-Class Recall (* = Malignant / Premalignant)")
    axes[1].legend(loc="lower right", frameon=True)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_confusion_perclass.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


@torch.no_grad()
def collect_p2_test_internals(test_df: pd.DataFrame) -> pd.DataFrame:
    run_dir = RUNS_DIR / "p2_dug_cpf_s42"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, meta_proc, model, _ = load_trained_run(run_dir, device)

    ds = HAM10000Dataset(test_df, DATA_DIR, meta_proc, build_transforms(224, is_train=False))
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

    rows: list[dict[str, Any]] = []
    offset = 0
    for batch in loader:
        images = batch["image"].to(device)
        meta = batch["meta"].to(device)
        meta_mask = batch["meta_mask"].to(device)
        out = model(images, meta, meta_mask)

        vis_logits = out["vis_logits"].float()
        meta_logits = out["meta_logits"].float()
        fused_logits, eff_gate = model.fuse_logits(vis_logits, meta_logits, meta_mask)

        vis_probs = torch.softmax(vis_logits, dim=1)
        fused_probs = torch.softmax(fused_logits, dim=1)
        entropy = -(vis_probs * torch.log(vis_probs.clamp_min(1e-8))).sum(dim=1) / math.log(
            len(CLASS_NAMES)
        )

        vis_pred = torch.argmax(vis_probs, dim=1).cpu().numpy()
        fused_pred = torch.argmax(fused_probs, dim=1).cpu().numpy()
        fused_conf = torch.max(fused_probs, dim=1).values.cpu().numpy()
        u_np = entropy.cpu().numpy()
        g_np = eff_gate.squeeze(1).cpu().numpy()

        bsz = images.size(0)
        for i in range(bsz):
            src_row = test_df.iloc[offset + i]
            rows.append(
                {
                    "image_id": str(src_row["image_id"]),
                    "rel_path": str(src_row["rel_path"]),
                    "dx": str(src_row["dx"]),
                    "target": int(src_row["dx_idx"]),
                    "age": src_row["age"],
                    "sex": src_row["sex"],
                    "localization": src_row["localization"],
                    "vis_pred": int(vis_pred[i]),
                    "fused_pred": int(fused_pred[i]),
                    "fused_conf": float(fused_conf[i]),
                    "vis_entropy": float(u_np[i]),
                    "eff_gate": float(g_np[i]),
                }
            )
        offset += bsz

    return pd.DataFrame(rows)


def reliability_curve(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray]:
    confs = np.max(probs, axis=1)
    accs = (np.argmax(probs, axis=1) == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confs, bin_accs = [], []
    for i in range(n_bins):
        mask = (confs >= edges[i]) & (confs <= edges[i + 1]) if i == 0 else (confs > edges[i]) & (confs <= edges[i + 1])
        if np.any(mask):
            bin_confs.append(float(np.mean(confs[mask])))
            bin_accs.append(float(np.mean(accs[mask])))
    return np.asarray(bin_confs), np.asarray(bin_accs)


def plot_fig4_gate_calibration_corruptions(p2_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # (a) Gate vs Visual Entropy u(x)
    u = p2_df["vis_entropy"].to_numpy()
    g = p2_df["eff_gate"].to_numpy()
    correct = (p2_df["fused_pred"] == p2_df["target"]).to_numpy()

    axes[0].scatter(u[correct], g[correct], s=9, alpha=0.35, color="#2ca02c", label="Correct")
    axes[0].scatter(u[~correct], g[~correct], s=11, alpha=0.45, color="#d62728", label="Misclassified")
    bins = np.linspace(0.0, float(u.max()) + 1e-6, 9)
    bx, by = [], []
    for i in range(len(bins) - 1):
        m = (u >= bins[i]) & (u < bins[i + 1])
        if np.sum(m) >= 5:
            bx.append(float(np.mean(u[m])))
            by.append(float(np.mean(g[m])))
    axes[0].plot(bx, by, color="#1b4f72", marker="o", linewidth=2.0, label="Binned Mean Gate")
    corr_val = float(np.corrcoef(u, g)[0, 1])
    axes[0].set_xlabel("Normalized Visual Entropy $u(x)$")
    axes[0].set_ylabel(r"Effective Gate $\alpha \cdot g(x)$")
    axes[0].set_title(f"(a) P2 Gate vs. Uncertainty (r={corr_val:.2f})")
    axes[0].legend(loc="lower right", frameon=True, fontsize=8)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # (b) Calibration Reliability Diagrams
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect Calibration")
    prob_cols = [f"prob_{c}" for c in CLASS_NAMES]
    for run_name, label, color in [
        ("b1_convnext_ce_s42", "B1: CE (ECE=0.138)", "#7f8c8d"),
        ("b2_convnext_la_focal_s42", "B2: LA-Focal (ECE=0.091)", "#1f77b4"),
        ("p2_dug_cpf_s42", "P2: DUG-CPF (ECE=0.102)", "#2ca02c"),
    ]:
        pdf = pd.read_csv(RUNS_DIR / run_name / "test_predictions.csv")
        bc, ba = reliability_curve(pdf["target"].to_numpy(), pdf[prob_cols].to_numpy(), n_bins=10)
        axes[1].plot(bc, ba, marker="o", linewidth=1.8, color=color, label=label)
    axes[1].set_xlim(0.25, 1.02)
    axes[1].set_ylim(0.25, 1.02)
    axes[1].set_xlabel("Predicted Confidence")
    axes[1].set_ylabel("Empirical Accuracy")
    axes[1].set_title("(b) Probability Calibration on Test Set")
    axes[1].legend(loc="upper left", frameon=True, fontsize=8)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    # (c) Image-corruption robustness
    corr_df = pd.read_csv(REPORTS_DIR / "corruption_summary.csv")
    corruptions = ["clean", "blur", "illum_shift", "hair_vignette"]
    corr_labels = ["Clean", "Blur", "Illum.\nShift", "Hair +\nVignette"]
    x = np.arange(len(corruptions))
    w = 0.15
    offsets = np.linspace(-2 * w, 2 * w, len(MODEL_ORDER))

    for off, (stem, label, color) in zip(offsets, MODEL_ORDER):
        run_name = f"{stem}_s42"
        sub = corr_df[corr_df["run_name"] == run_name].set_index("corruption")
        vals = [float(sub.loc[c, "macro_f1"]) for c in corruptions]
        axes[2].bar(x + off, vals, width=w, color=color, label=label, edgecolor="#222222", linewidth=0.4)

    axes[2].set_ylim(0.45, 0.80)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(corr_labels, fontweight="bold")
    axes[2].set_ylabel("Test Macro-F1 (seed=42)")
    axes[2].set_title("(c) Clinical Image-Noise Generalization")
    axes[2].legend(loc="lower left", frameon=True, fontsize=7.2)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_gate_calibration_corruptions.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fig5_gradcam_error_analysis(p2_df: pd.DataFrame) -> None:
    b1_df = pd.read_csv(RUNS_DIR / "b1_convnext_ce_s42" / "test_predictions.csv")
    merged = p2_df.copy()
    merged["b1_pred"] = b1_df["pred"].to_numpy()

    # Select 3 informative successes (malignant classes where P2 succeeded)
    succ_pool = merged[
        (merged["fused_pred"] == merged["target"]) & (merged["dx"].isin(["mel", "bcc", "akiec"]))
    ].copy()
    succ_pool["priority"] = (
        2 * (succ_pool["b1_pred"] != succ_pool["target"]).astype(int)
        + 2 * (succ_pool["vis_pred"] != succ_pool["target"]).astype(int)
        + succ_pool["vis_entropy"]
    )
    success_cases: list[pd.Series] = []
    for cls_name in ("mel", "bcc", "akiec"):
        sub = succ_pool[succ_pool["dx"] == cls_name].sort_values("priority", ascending=False)
        if not sub.empty:
            success_cases.append(sub.iloc[0])

    # Select 3 clinically informative failures of P2
    fail_pool = merged[merged["fused_pred"] != merged["target"]].copy()
    failure_cases: list[pd.Series] = []
    used_ids: set[str] = set()
    preferred_pairs = [("mel", "nv"), ("mel", "bkl"), ("bcc", "bkl"), ("akiec", "bkl"), ("df", "nv")]
    for true_cls, pred_cls in preferred_pairs:
        if len(failure_cases) >= 3:
            break
        pred_idx = CLASS_NAMES.index(pred_cls)
        sub = fail_pool[
            (fail_pool["dx"] == true_cls)
            & (fail_pool["fused_pred"] == pred_idx)
            & (~fail_pool["image_id"].isin(used_ids))
        ].sort_values("fused_conf", ascending=False)
        if not sub.empty:
            row = sub.iloc[0]
            failure_cases.append(row)
            used_ids.add(str(row["image_id"]))

    if len(failure_cases) < 3:
        rem = fail_pool[~fail_pool["image_id"].isin(used_ids)].sort_values("fused_conf", ascending=False)
        for _, row in rem.iterrows():
            if len(failure_cases) >= 3:
                break
            failure_cases.append(row)
            used_ids.add(str(row["image_id"]))

    selected = [("Success", r) for r in success_cases] + [("Failure", r) for r in failure_cases]

    # Set up GradCAM on P2 visual_encoder
    run_dir = RUNS_DIR / "p2_dug_cpf_s42"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, model, _ = load_trained_run(run_dir, device)

    vis_wrapper = VisualBranchWrapper(model.visual_encoder).to(device)
    vis_wrapper.eval()
    target_layers = [vis_wrapper.encoder.stages[-1]]
    eval_tf = build_transforms(224, is_train=False)

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 8.2))
    saved_cases: list[dict[str, Any]] = []

    with GradCAM(model=vis_wrapper, target_layers=target_layers) as cam:
        for ax, (kind, row) in zip(axes.flat, selected):
            img_path = DATA_DIR / str(row["rel_path"])
            with Image.open(img_path) as raw:
                rgb_pil = raw.convert("RGB").resize((224, 224), resample=Image.BILINEAR)
            rgb_float = np.asarray(rgb_pil, dtype=np.float32) / 255.0
            input_tensor = eval_tf(rgb_pil).unsqueeze(0).to(device)

            pred_idx = int(row["fused_pred"])
            grayscale_cam = cam(
                input_tensor=input_tensor, targets=[ClassifierOutputTarget(pred_idx)]
            )[0]
            cam_vis = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

            true_lbl = CLASS_NAMES[int(row["target"])]
            pred_lbl = CLASS_NAMES[pred_idx]
            b1_lbl = CLASS_NAMES[int(row["b1_pred"])]
            vis_lbl = CLASS_NAMES[int(row["vis_pred"])]
            age_str = "NA" if pd.isna(row["age"]) else f"{int(float(row['age']))}y"

            ax.imshow(cam_vis)
            ax.axis("off")
            tag_color = "#1e8449" if kind == "Success" else "#c0392b"
            ax.set_title(
                f"[{kind}] {row['image_id']}\n"
                f"True: {true_lbl} | P2: {pred_lbl} ({row['fused_conf']:.2f}) | B1: {b1_lbl}\n"
                f"Meta: {age_str}, {row['sex']}, {row['localization']} | u={row['vis_entropy']:.2f}, g={row['eff_gate']:.2f}",
                fontsize=8.3,
                color=tag_color,
                pad=4,
            )

            saved_cases.append(
                {
                    "kind": kind,
                    "image_id": str(row["image_id"]),
                    "true": true_lbl,
                    "p2_pred": pred_lbl,
                    "p2_vis_pred": vis_lbl,
                    "b1_pred": b1_lbl,
                    "fused_conf": round(float(row["fused_conf"]), 4),
                    "age": None if pd.isna(row["age"]) else float(row["age"]),
                    "sex": str(row["sex"]),
                    "localization": str(row["localization"]),
                    "vis_entropy": round(float(row["vis_entropy"]), 4),
                    "eff_gate": round(float(row["eff_gate"]), 4),
                }
            )

    plt.suptitle(
        "P2 (Decoupled UGF) Grad-CAM Error Analysis on Lesion-Grouped Test Set",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(FIG_DIR / "fig5_gradcam_error_analysis.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    (REPORTS_DIR / "gradcam_cases.json").write_text(
        json.dumps(saved_cases, indent=2), encoding="utf-8"
    )


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    splits_df = pd.read_csv(SPLITS_CSV)
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)

    plot_fig1_eda(splits_df)
    print("[FIG] Saved fig1_eda.png", flush=True)

    plot_fig2_robustness_multiseed()
    print("[FIG] Saved fig2_robustness_multiseed.png", flush=True)

    plot_fig3_confusion_perclass()
    print("[FIG] Saved fig3_confusion_perclass.png", flush=True)

    p2_df = collect_p2_test_internals(test_df)
    plot_fig4_gate_calibration_corruptions(p2_df)
    print("[FIG] Saved fig4_gate_calibration_corruptions.png", flush=True)

    plot_fig5_gradcam_error_analysis(p2_df)
    print("[FIG] Saved fig5_gradcam_error_analysis.png and gradcam_cases.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
