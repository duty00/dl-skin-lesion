# Decoupled Uncertainty-Gated Clinical Prior Fusion for Imbalanced Skin Lesion Classification

[![Python](https://img.shields.io/badge/Python-3.11.9-3776ab.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0%2Bcu124-ee4c2c.svg)](https://pytorch.org/)
[![timm](https://img.shields.io/badge/timm-1.0.31-orange.svg)](https://github.com/huggingface/pytorch-image-models)
[![Dataset](https://img.shields.io/badge/Dataset-HAM10000-2ca02c.svg)](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Paper:** [`paper/main.tex`](paper/main.tex) (Springer LNCS) · **Repository:** [`github.com/duty00/dl-skin-lesion`](https://github.com/duty00/dl-skin-lesion)

[Overview](#overview) | [Architecture](#architecture) | [Experiments](#experiment-matrix) | [Results](#results) | [Setup & Reproduction](#setup--reproduction) | [Paper & Citation](#checkpoints-attribution--citation)

---

## Overview

This repository provides a leakage-free, reproducible PyTorch study on 7-class dermatoscopic skin lesion classification (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) with patient clinical metadata (`age`, `sex`, `localization`) on **HAM10000** (`10,015` images across `7,470` unique lesions).

Working directly with HAM10000 highlights two common pitfalls in dermatology benchmarks: `26.18%` of unique lesions (`1,956 / 7,470`, up to `6` photographs per lesion) have multiple images, and benign nevi (`nv`) outnumber dermatofibroma (`df`) by `58.3x` at the image level (`74.01x` by lesion). To prevent evaluation leakage, all runs use a strict lesion-grouped `70 / 15 / 15` split and train-only metadata scaling.

Replacing standard cross-entropy with a **Logit-Adjusted Focal Loss** (`B2`) lifts Balanced Accuracy by `+5.86%` and cuts Expected Calibration Error (`0.1335 -> 0.0871`), though with high variance across random seeds. Our initial end-to-end gated FiLM fusion model (`P1`, `+419,911` params) perturbed pretrained `ConvNeXt-Tiny` features and lowered test Macro-F1 below `B2`. To avoid hurting the visual backbone, we designed **Decoupled Uncertainty-Gated Clinical Prior Fusion (`P2: DUG-CPF`, `+2,189` params)**, which separates visual and metadata training, keeps independent best-validation checkpoints per branch, and fits a 6-parameter validation gate that falls back identically to the visual branch when metadata is absent.

---

## Architecture

![Architecture Comparison P1 vs P2](paper/figures/fig0_architecture.png)

In **`P2` (`DecoupledUncertaintyGatedNet`)**:
1. **Decoupled Dual Branches:** A `ConvNeXt-Tiny` visual branch (`z_vis`) and a regularized 2-layer clinical prior MLP (`z_meta`, width `32`, dropout `0.4`, Modality Dropout `p=0.3`) optimize independent Logit-Adjusted Focal losses (`L_vis + 0.5 * L_meta`) with separate best-epoch selection (`e_v` vs. `e_m`).
2. **Uncertainty-Gated Residual Fusion:** Six scalar gate parameters (`w_u`, `w_mask[3]`, `bias`, `raw_alpha`) are calibrated solely on validation logits to scale `z_meta` using normalized visual entropy `u(x)` and metadata availability `m in {0,1}^3`. When all metadata is missing (`m = 0`), `z_fused == z_vis` holds identically (`max_diff = 0.00e+00`).

---

## Experiment Matrix

All 18 runs use ImageNet-pretrained `convnext_tiny` at `224x224` resolution, AdamW (`lr=1e-4`, `weight_decay=1e-2`), 2-epoch linear warmup + cosine decay, effective batch size `32`, AMP FP16, and early stopping (`patience=6`) on validation Macro-F1.

| ID | Config | Architecture | Loss | ModDrop (`p`) | Gate | Added Params | Seeds Run |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **B1** | [`configs/b1_convnext_ce.yaml`](configs/b1_convnext_ce.yaml) | `ImageOnlyNet` | Cross-Entropy | `0.0` | No | `0` (`27.83M`) | `42, 123, 2026` |
| **B2** | [`configs/b2_convnext_la_focal.yaml`](configs/b2_convnext_la_focal.yaml) | `ImageOnlyNet` | LA-Focal | `0.0` | No | `0` (`27.83M`) | `42, 123, 2026` |
| **B3** | [`configs/b3_naive_concat.yaml`](configs/b3_naive_concat.yaml) | `NaiveConcatFusionNet` | LA-Focal | `0.0` | No | `+6,208` | `42, 123, 2026` |
| **P1** | [`configs/p1_proposed_rgf.yaml`](configs/p1_proposed_rgf.yaml) | `ReliabilityGatedFusionNet` | LA-Focal | `0.3` | `768-d` | `+419,911` | `42, 123, 2026` |
| **A1** | [`configs/a1_no_moddrop.yaml`](configs/a1_no_moddrop.yaml) | `ReliabilityGatedFusionNet` | LA-Focal | `0.0` | `768-d` | `+419,911` | `42` |
| **A2** | [`configs/a2_ce_loss.yaml`](configs/a2_ce_loss.yaml) | `ReliabilityGatedFusionNet` | Cross-Entropy | `0.3` | `768-d` | `+419,911` | `42` |
| **A3** | [`configs/a3_no_gate.yaml`](configs/a3_no_gate.yaml) | `ReliabilityGatedFusionNet` | LA-Focal | `0.3` | Off | `+111,175` | `42` |
| **P2** | [`configs/p2_dug_cpf.yaml`](configs/p2_dug_cpf.yaml) | `DecoupledUncertaintyGatedNet` | LA-Focal | `0.3` | `6-param` | **`+2,189`** | `42, 123, 2026` |

---

## Results

### Main 3-Seed Test Comparison (`N = 1,485` Lesion-Grouped Test Images, `mean ± std`)

| Model | Macro-F1 | Balanced Acc. | Malignant Recall | ECE ($\downarrow$) | F1 @ 100% Missing Meta | T4 Latency (`bs=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** (`Image + CE`) | `0.7290 ± 0.0101` | `0.7127 ± 0.0160` | `0.6876 ± 0.0086` | `0.1335` | `0.7290 ± 0.0101` | `6.07–6.14 ms` |
| **B2** (`Image + LA-Focal`) | **`0.7406 ± 0.0301`** | `0.7713 ± 0.0367` | `0.7120 ± 0.0546` | **`0.0871`** | **`0.7406 ± 0.0301`** | `6.34–6.74 ms` |
| **B3** (`Naive Concat`) | `0.7235 ± 0.0180` | `0.7582 ± 0.0217` | **`0.7397 ± 0.0136`** | `0.0920` | `0.7132 ± 0.0193` | `6.14–6.34 ms` |
| **P1** (`Gated FiLM V1`) | `0.7177 ± 0.0043` | `0.7443 ± 0.0046` | `0.6974 ± 0.0262` | `0.1009` | `0.7105 ± 0.0102` | `6.41–6.68 ms` |
| **P2** (`Decoupled UGF, Ours`) | `0.7269 ± 0.0131` | **`0.7739 ± 0.0065`** | `0.7342 ± 0.0073` | `0.0946` | `0.7254 ± 0.0067` | `6.53–6.88 ms` |

### Clinical Image-Corruption Generalization (`seed=42`, Macro-F1 / Balanced Acc.)

| Model | Clean | Blur (`sigma=1.5`) | Illum. Shift | Hair + Vignette |
| :--- | :---: | :---: | :---: | :---: |
| **B1** (`Image + CE`) | `0.7352 / 0.7113` | `0.5462 / 0.5425` | `0.7152 / 0.6812` | `0.6912 / 0.6597` |
| **B2** (`Image + LA-Focal`) | **`0.7587`** / `0.7767` | `0.6268 / 0.6589` | **`0.7305 / 0.7374`** | **`0.7043`** / `0.7103` |
| **B3** (`Naive Concat`) | `0.7088 / 0.7393` | `0.5898 / 0.5960` | `0.7059 / 0.7147` | `0.7003 / 0.7046` |
| **P1** (`Gated FiLM V1`) | `0.7226 / 0.7459` | **`0.6450 / 0.6680`** | `0.7250 / 0.7312` | `0.7005 / 0.7234` |
| **P2** (`Decoupled UGF`) | `0.7377` / **`0.7783`** | `0.6007 / 0.6388` | `0.7092 / 0.7264` | `0.6992` / **`0.7309`** |

**Key Observations:**
- Image-only `B2` attains the highest 3-seed average Macro-F1 (`0.7406`), but varies sharply across seeds (`seed=2026` drops to `0.7058` Macro-F1 and `0.6506` Malignant Recall).
- `P2` reaches the highest Balanced Accuracy (`0.7739 ± 0.0065`, `5.6x` lower std than `B2`), tightest Malignant Recall (`0.7342 ± 0.0073`, `7.5x` lower std than `B2`), the highest Balanced Accuracy under synthetic `hair_vignette` noise (`0.7309`), and minimal degradation when all metadata is removed (`-0.0015` vs. `-0.0103` for `B3`).
- On ambiguous melanoma `ISIC_0025891` (female, 65y, lower extremity), both `B1` and `P2`'s visual-only branch predicted `nv`, whereas `P2`'s gated clinical prior recovered `mel`.

<p align="center">
  <img src="paper/figures/fig2_robustness_multiseed.png" alt="3-Seed Comparison and Missing Metadata Stress Test" width="100%"/>
</p>
<p align="center">
  <img src="paper/figures/fig3_confusion_perclass.png" alt="Confusion Matrix and Per-Class Recall" width="100%"/>
</p>
<p align="center">
  <img src="paper/figures/fig5_gradcam_error_analysis.png" alt="Grad-CAM Error Analysis" width="100%"/>
</p>

---

## Repository Structure

```text
.
├── configs/                        # Experiment YAML configs (B1-B3, P1, A1-A3, P2)
├── data/
│   └── processed/splits.csv        # Fixed lesion-grouped 70/15/15 split (seed=42)
├── notebooks/
│   └── kaggle_run_ham10000.ipynb   # Resumable Kaggle GPU runner (T4 x2 / P100)
├── paper/
│   ├── figures/                    # 300-DPI paper figures (fig0..fig5)
│   ├── main.tex                    # Springer LNCS manuscript
│   └── references.bib
├── reports/                        # EDA, split audit, 18-run CSV/MD summaries, corruption & Grad-CAM JSON
├── scripts/
│   ├── inspect_ham10000.py         # Dataset integrity & imbalance audit
│   ├── create_splits.py            # Lesion-grouped stratified split generator
│   ├── verify_pipeline.py          # Unit tests for models, losses, AMP, and zero-meta fallback
│   ├── run_experiments.py          # Resumable orchestrator & table aggregator
│   ├── eval_corruptions.py         # Blur / illumination / hair+vignette evaluation
│   ├── generate_arch_diagram.py    # Generates paper/figures/fig0_architecture.png
│   └── generate_paper_figures.py   # Generates paper/figures/fig1..fig5.png
├── src/
│   ├── __init__.py
│   ├── dataset.py                  # Train-only MetadataProcessor, transforms, HAM10000Dataset
│   ├── losses.py                   # CE, Weighted CE, LogitAdjustedFocalLoss
│   ├── models.py                   # ImageOnly, NaiveConcat, ReliabilityGated, DecoupledUncertaintyGated
│   ├── metrics.py                  # Macro-F1, BalAcc, MalRecall, AUROC, ECE, latency/VRAM
│   ├── utils.py                    # Seeding, class counts, checkpoint loading
│   ├── train.py                    # AMP training loop + decoupled branch & val-gate calibration
│   └── evaluate.py                 # Standardized val/test eval & missing-metadata sweep
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Setup & Reproduction

### 1. Download Dataset
Raw HAM10000 images are excluded from Git due to repository size limits and the **CC-BY-NC 4.0** license. Download `HAM10000_metadata.csv`, `HAM10000_images_part_1.zip`, and `HAM10000_images_part_2.zip` from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) or [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T) and extract into `data/`:

```text
data/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/*.jpg
├── HAM10000_images_part_2/*.jpg
└── processed/splits.csv          # Already tracked in repo
```

### 2. Install Environment
Verified on **Python 3.11.9**, **PyTorch 2.6.0+cu124**, **timm 1.0.31**, and **RTX 2050 4 GB**:

```powershell
git clone https://github.com/duty00/dl-skin-lesion.git
cd dl-skin-lesion
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 3. Run Pipeline End-to-End

```bash
# Step 1 & 2: Inspect data integrity and verify lesion-grouped splits
python scripts/inspect_ham10000.py --data-dir data --out reports/eda_summary.json
python scripts/create_splits.py --data-dir data --out-csv data/processed/splits.csv --report reports/split_summary.json --seed 42

# Step 3: Fast unit check (all 5 architectures, losses, AMP backward, and 0%-metadata fallback)
python scripts/verify_pipeline.py

# Step 4: Run experiment suites (resumable; skips completed checkpoints/metrics)
python scripts/run_experiments.py --suite main --batch-size 32 --grad-accum-steps 1
python scripts/run_experiments.py --suite multiseed --batch-size 32 --grad-accum-steps 1
python scripts/run_experiments.py --suite v2 --batch-size 32 --grad-accum-steps 1

# Or train & evaluate a single run on a 4 GB GPU:
python src/train.py --config configs/p2_dug_cpf.yaml --seed 42 --batch-size 16 --grad-accum-steps 2
python src/evaluate.py --run-dir runs/p2_dug_cpf_s42 --split test --missing-meta-rates 0.0 0.25 0.5 1.0 --measure-efficiency

# Step 5: Evaluate clinical image corruptions and regenerate all paper figures (requires seed-42 best.pt)
python scripts/eval_corruptions.py
python scripts/generate_arch_diagram.py
python scripts/generate_paper_figures.py
```

For multi-run training on Kaggle GPU (`T4 x2` or `P100`), use [`notebooks/kaggle_run_ham10000.ipynb`](notebooks/kaggle_run_ham10000.ipynb) with Kaggle's hosted `kmader/skin-cancer-mnist-ham10000` dataset.

---

## Checkpoints, Attribution & Citation

- **Checkpoints:** Binary weights (`runs/*/best.pt`, ~106 MB each) and raw per-run logs stay local via `.gitignore`; all aggregated metrics, missing-metadata sweeps, corruption tables, and Grad-CAM case records are stored in `reports/`.
- **Attribution:**

| Component | Source / License | Usage |
| :--- | :--- | :--- |
| Original training, fusion, orchestration & analysis code | **Author ([MIT License](LICENSE))** | `src/`, `scripts/`, `configs/`, `notebooks/`, `paper/` |
| `ConvNeXt-Tiny` & ImageNet weights | [`timm`](https://github.com/huggingface/pytorch-image-models) (Apache-2.0) | Visual encoder in `src/models.py` |
| Grad-CAM saliency maps | [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam) (MIT) | Qualitative analysis in `scripts/generate_paper_figures.py` |
| HAM10000 dataset | Tschandl et al., *Scientific Data* 2018 (CC-BY-NC 4.0) | External benchmark (not redistributed) |

```bibtex
@misc{duy2026ham10000dugcpf,
  title  = {Decoupled Uncertainty-Gated Clinical Prior Fusion for Imbalanced Skin Lesion Classification},
  author = {Nhat Duy},
  year   = {2026},
  note   = {CO3133 Deep Learning and Applications Project, GitHub: https://github.com/duty00/dl-skin-lesion}
}
```
