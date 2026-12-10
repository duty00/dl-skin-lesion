# Decoupled Uncertainty-Gated Clinical Prior Fusion for Imbalanced Skin Lesion Classification (HAM10000)

[![Course](https://img.shields.io/badge/CO3133-Deep%20Learning%20Bootcamp-1f4e78.svg)](#co3133-assignment-compliance)
[![Python](https://img.shields.io/badge/Python-3.11.9-3776ab.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0%2Bcu124-ee4c2c.svg)](https://pytorch.org/)
[![timm](https://img.shields.io/badge/timm-1.0.31-orange.svg)](https://github.com/huggingface/pytorch-image-models)
[![Dataset](https://img.shields.io/badge/Dataset-HAM10000%20(10%2C015)-2ca02c.svg)](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Official Repository:** [`github.com/duty00/dl-skin-lesion`](https://github.com/duty00/dl-skin-lesion) · **Paper Draft (LNCS):** [`paper/main.tex`](paper/main.tex)

[Overview](#1-problem--key-contributions) · [Architecture](#2-proposed-architecture-v1--v2) · [Experiment Matrix](#3-experiment-matrix--results-18-runs) · [Compliance](#4-co3133-assignment-compliance) · [Reproduction](#5-data-access-setup--reproduction) · [Attribution](#6-model-checkpoints--attribution)

---

## 1. Problem & Key Contributions

Automated 7-class dermatoscopic triage (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) on **HAM10000** (`10,015` images across `7,470` unique lesions) faces four practical failure modes:

1. **Severe Long-Tail Imbalance:** Benign nevi (`nv`) comprise `66.95%` of images (`72.33%` of lesions), creating a **58.3x** image-level (**74.01x** lesion-level) imbalance over rare classes (`df`, `vasc`) and causing standard Cross-Entropy classifiers to miss malignant lesions (`mel`, `bcc`, `akiec`).
2. **Multi-Image Lesion Leakage:** `1,956 / 7,470` unique lesions (`26.18%`, up to `6` views per lesion) have multiple images; naive image-level random splits leak views of the same lesion across `train`/`val`/`test`.
3. **Joint Multimodal Overfitting (V1 Finding):** Adding a heavy end-to-end gated FiLM module (`P1`, `+419,911` params) perturbs pretrained `ConvNeXt-Tiny` representations and degrades test generalization relative to an image-only `Logit-Adjusted Focal` baseline (`B2`) when trained on `5,230` lesions.
4. **Incomplete Clinical Metadata at Deployment:** Patient records (`age`, `sex`, `localization`) contain missing/`unknown` entries and may be partially or wholly absent during inference.

### Our Solution (`P2: Decoupled Uncertainty-Gated Clinical Prior Fusion`, `+2,189` params)
- **Long-Tail Objective:** `LogitAdjustedFocalLoss` ($\tau=1.0, \gamma=1.5$) computed strictly from training-split priors.
- **Decoupled Dual-Branch Optimization:** Visual (`ConvNeXt-Tiny`) and clinical prior (`2-layer MLP` with Modality Dropout $p=0.3$) branches optimize independent losses and keep independent best-validation checkpoints (`e_v` vs `e_m`), preventing metadata overfitting from corrupting visual features.
- **6-Parameter Uncertainty-Aware Gate:** Calibrated solely on `val` logits using normalized visual entropy $u(x)$ and metadata presence mask $\mathbf{m} \in \{0,1\}^3$, with an **exact mathematical fallback** ($z_{\text{fused}} \equiv z_{\text{vis}}$) when all metadata is missing ($\mathbf{m} = \mathbf{0}$).

---

## 2. Proposed Architecture (V1 → V2)

![Architecture Comparison P1 vs P2](paper/figures/fig0_architecture.png)

---

## 3. Experiment Matrix & Results (18 Runs)

### Full Experiment Matrix

| ID | Config | Architecture | Loss | ModDrop ($p$) | Gate | Added Params | Seeds Run |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **B1** | `configs/b1_convnext_ce.yaml` | `ImageOnlyNet` | Cross-Entropy | `0.0` | No | `0` (`27.83M`) | `42, 123, 2026` |
| **B2** | `configs/b2_convnext_la_focal.yaml` | `ImageOnlyNet` | LA-Focal | `0.0` | No | `0` (`27.83M`) | `42, 123, 2026` |
| **B3** | `configs/b3_naive_concat.yaml` | `NaiveConcatFusionNet` | LA-Focal | `0.0` | No | `+6,208` | `42, 123, 2026` |
| **P1** | `configs/p1_proposed_rgf.yaml` | `ReliabilityGatedFusionNet` | LA-Focal | `0.3` | `768-d` | `+419,911` | `42, 123, 2026` |
| **A1** | `configs/a1_no_moddrop.yaml` | `ReliabilityGatedFusionNet` | LA-Focal | `0.0` | `768-d` | `+419,911` | `42` |
| **A2** | `configs/a2_ce_loss.yaml` | `ReliabilityGatedFusionNet` | Cross-Entropy | `0.3` | `768-d` | `+419,911` | `42` |
| **A3** | `configs/a3_no_gate.yaml` | `ReliabilityGatedFusionNet` | LA-Focal | `0.3` | Off | `+111,175` | `42` |
| **P2** | `configs/p2_dug_cpf.yaml` | `DecoupledUncertaintyGatedNet` | LA-Focal | `0.3` | `6-param` | **`+2,189`** | `42, 123, 2026` |

### Main 3-Seed Test Comparison (`1,485` Lesion-Grouped Test Images, `mean ± std`)

| Model | Macro-F1 | Balanced Acc. | Malignant Recall | ECE ($\downarrow$) | F1 @ 100% Missing Meta | T4 Latency (`bs=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** (`Image + CE`) | `0.7290 ± 0.0101` | `0.7127 ± 0.0160` | `0.6876 ± 0.0086` | `0.1335` | `0.7290 ± 0.0101` | `6.07–6.14 ms` |
| **B2** (`Image + LA-Focal`) | **`0.7406 ± 0.0301`** | `0.7713 ± 0.0367` | `0.7120 ± 0.0546` | **`0.0871`** | **`0.7406 ± 0.0301`** | `6.34–6.74 ms` |
| **B3** (`Naive Concat`) | `0.7235 ± 0.0180` | `0.7582 ± 0.0217` | **`0.7397 ± 0.0136`** | `0.0920` | `0.7132 ± 0.0193` | `6.14–6.34 ms` |
| **P1** (`Gated FiLM V1`) | `0.7177 ± 0.0043` | `0.7443 ± 0.0046` | `0.6974 ± 0.0262` | `0.1009` | `0.7105 ± 0.0102` | `6.41–6.68 ms` |
| **P2** (`Decoupled UGF, Ours`) | `0.7269 ± 0.0131` | **`0.7739 ± 0.0065`** | `0.7342 ± 0.0073` | `0.0946` | `0.7254 ± 0.0067` | `6.53–6.88 ms` |

### Clinical Image-Corruption Generalization (`seed=42`, Macro-F1 / Balanced Acc.)

| Model | Clean | Blur ($\sigma=1.5$) | Illumination Shift | Hair + Vignette |
| :--- | :---: | :---: | :---: | :---: |
| **B1** (`Image + CE`) | `0.7352 / 0.7113` | `0.5462 / 0.5425` | `0.7152 / 0.6812` | `0.6912 / 0.6597` |
| **B2** (`Image + LA-Focal`) | **`0.7587`** / `0.7767` | `0.6268 / 0.6589` | **`0.7305 / 0.7374`** | **`0.7043`** / `0.7103` |
| **B3** (`Naive Concat`) | `0.7088 / 0.7393` | `0.5898 / 0.5960` | `0.7059 / 0.7147` | `0.7003 / 0.7046` |
| **P1** (`Gated FiLM V1`) | `0.7226 / 0.7459` | **`0.6450 / 0.6680`** | `0.7250 / 0.7312` | `0.7005 / 0.7234` |
| **P2** (`Decoupled UGF, Ours`) | `0.7377` / **`0.7783`** | `0.6007 / 0.6388` | `0.7092 / 0.7264` | `0.6992` / **`0.7309`** |

**Highlights:**
- **`P2` achieves the highest 3-seed Balanced Accuracy (`0.7739 ± 0.0065`, `5.6x` lower std than `B2`) and lowest-variance Malignant Recall (`0.7342 ± 0.0073`, `+4.66%` over `B1`, `+2.22%` over `B2` with `7.5x` lower std)**, while keeping the highest Balanced Accuracy under `hair_vignette` artifacts (`0.7309`).
- **Grad-CAM Rescue (`reports/gradcam_cases.json`):** On melanoma `ISIC_0025891` (female, 65y, lower extremity), both `B1` and `P2`'s visual-only branch mispredict `nv`, while `P2`'s gated clinical prior (`u=0.35, g=0.73`) rescues `mel`.

![3-Seed Comparison and Missing Metadata Stress Test](paper/figures/fig2_robustness_multiseed.png)
![Grad-CAM Error Analysis](paper/figures/fig5_gradcam_error_analysis.png)

---

## 4. CO3133 Assignment Compliance

| Bootcamp Step | Implemented Artifacts |
| :--- | :--- |
| **Step 1: Problem & EDA** | `scripts/inspect_ham10000.py`, `reports/eda_summary.json`, `docs/research_plan.md`, `paper/figures/fig1_eda.png` |
| **Step 2: Leakage-Free Protocol** | `scripts/create_splits.py`, `data/processed/splits.csv` (`0` lesion/image overlap in `reports/split_summary.json`), train-only `MetadataProcessor` in `src/dataset.py` |
| **Step 3: Metrics & Calibration** | `src/metrics.py` (`Macro-F1`, `Balanced Acc.`, `Malignant Recall`, `AUROC`, `ECE`, `Params / Latency / Peak VRAM`) |
| **Step 4: Generalization & Error Analysis** | 18 runs (`B1`–`B3`, `P1`–`P2` × 3 seeds + `A1`–`A3`), missing-metadata stress test (`0%→100%`), `scripts/eval_corruptions.py`, `scripts/generate_paper_figures.py` |
| **Step 5: Reproducible Codebase** | Modular `src/`, `configs/*.yaml`, `scripts/verify_pipeline.py`, `scripts/run_experiments.py`, logged histories & predictions in `runs/` |
| **Step 6: LNCS Paper** | `paper/main.tex`, `paper/references.bib`, `paper/figures/fig0..fig5.png`, `paper/OVERLEAF_GUIDE.md` |

---

## 5. Data Access, Setup & Reproduction

### Dataset Download (Not Included in Git)
Raw HAM10000 images are omitted to respect its **CC-BY-NC 4.0** license and Git file size limits:
- **Kaggle:** https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000 (`HAM10000_metadata.csv`, `HAM10000_images_part_1.zip`, `HAM10000_images_part_2.zip`; ignore `hmnist_*.csv`).
- **Harvard Dataverse:** https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T

Extract into `data/`:
```text
data/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/*.jpg
├── HAM10000_images_part_2/*.jpg
└── processed/splits.csv          # Tracked in repository
```

### Local Environment (Verified: Python 3.11.9, PyTorch 2.6.0+cu124, RTX 2050 4 GB)
```powershell
git clone https://github.com/duty00/dl-skin-lesion.git
cd dl-skin-lesion
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### Kaggle GPU Runner (`T4 x2` / `P100`)
Run `python scripts/pack_kaggle_bundle.py`, upload `kaggle_code_bundle.zip` + `notebooks/kaggle_run_ham10000.ipynb` alongside `kmader/skin-cancer-mnist-ham10000`, enable GPU + Internet + Persistence (`Files only`), and execute Cells 1–6.

### Reproduction Order
```bash
# 1. Data integrity & EDA audit
python scripts/inspect_ham10000.py --data-dir data --out reports/eda_summary.json

# 2. Leakage-free lesion-grouped split
python scripts/create_splits.py --data-dir data --out-csv data/processed/splits.csv --report reports/split_summary.json --seed 42

# 3. Unit tests (all 5 architectures, losses, AMP backward, and exact 0%-metadata fallback)
python scripts/verify_pipeline.py

# 4. Run full suites (resumable: skips completed checkpoints/metrics)
python scripts/run_experiments.py --suite main --batch-size 32 --grad-accum-steps 1
python scripts/run_experiments.py --suite multiseed --batch-size 32 --grad-accum-steps 1
python scripts/run_experiments.py --suite v2 --batch-size 32 --grad-accum-steps 1

# Or train & evaluate a single run on 4 GB VRAM:
python src/train.py --config configs/p2_dug_cpf.yaml --seed 42 --batch-size 16 --grad-accum-steps 2
python src/evaluate.py --run-dir runs/p2_dug_cpf_s42 --split test --missing-meta-rates 0.0 0.25 0.5 1.0 --measure-efficiency

# 5. Image-corruption test & paper figures (requires seed-42 best.pt checkpoints)
python scripts/eval_corruptions.py
python scripts/generate_arch_diagram.py
python scripts/generate_paper_figures.py
```

---

## 6. Model Checkpoints & Attribution

### Checkpoints
Binary weights (`runs/<run_name>/best.pt`, ~106 MB each) are excluded via `.gitignore`, while all run configs, `metadata_processor.json`, training curves, metric JSONs, and per-sample `test_predictions.csv` are tracked under `runs/`. To run `eval_corruptions.py` or `generate_paper_figures.py` without retraining, place the seed-42 `best.pt` files (`b1_convnext_ce_s42`, `b2_convnext_la_focal_s42`, `b3_naive_concat_s42`, `p1_proposed_rgf_s42`, `p2_dug_cpf_s42`) in `runs/<run_name>/best.pt` from your Kaggle Output archive (or `<CHECKPOINT_RELEASE_LINK>`).

### Attribution of Original vs. Reused Components

| Component | Source / License | Role |
| :--- | :--- | :--- |
| **Pipeline, losses, fusion models, orchestrator, evaluation & plotting** | **Original code ([MIT License](LICENSE))** | `src/*.py`, `scripts/*.py`, `configs/*.yaml`, `notebooks/*.ipynb`, `paper/` |
| **ConvNeXt-Tiny & ImageNet weights** | [`timm`](https://github.com/huggingface/pytorch-image-models) (Apache-2.0) | Visual backbone instantiated in `src/models.py` |
| **Grad-CAM visualization** | [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam) (MIT) | Used in `scripts/generate_paper_figures.py` |
| **HAM10000 Dataset** | Tschandl et al., *Scientific Data* 2018 (CC-BY-NC 4.0) | External dataset; not redistributed |

### Citation
```bibtex
@misc{duy2026ham10000dugcpf,
  title  = {Decoupled Uncertainty-Gated Clinical Prior Fusion for Imbalanced Skin Lesion Classification},
  author = {Nhat Duy},
  year   = {2026},
  note   = {CO3133 Deep Learning Bootcamp Project, GitHub: https://github.com/duty00/dl-skin-lesion}
}
```
