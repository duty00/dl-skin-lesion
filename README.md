# Decoupled Uncertainty-Gated Clinical Prior Fusion for Imbalanced Skin Lesion Classification (HAM10000)

Research codebase for **CO3133 – Deep Learning and Applications** investigating leakage-free, imbalance-aware, and missing-metadata-robust 7-class dermatoscopic skin lesion classification (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) on **HAM10000** (`10,015` images, `7,470` unique lesions).

---

## 1. Problem & Key Contributions

Dermatoscopic triage on HAM10000 presents four practical challenges:
1. **Severe Long-Tail Class Imbalance:** `nv` accounts for `66.95%` of images (`72.33%` of lesions), producing a **58.3x** image-level (**74.01x** lesion-level) imbalance ratio over rare classes (`df`, `vasc`) and causing standard Cross-Entropy models to under-detect malignant/premalignant lesions (`mel`, `bcc`, `akiec`).
2. **Multi-Image Lesion Leakage:** `1,956 / 7,470` unique lesions (`26.18%`, up to `6` views/lesion) appear multiple times; random image-level splits leak views of the same lesion across `train`/`val`/`test`.
3. **Joint-Fusion Overfitting (V1 Finding):** Heavy joint multimodal gating (`P1: Reliability-Gated FiLM`, `+419,911` params) degrades generalization relative to an image-only `Logit-Adjusted Focal` baseline (`B2`) when trained end-to-end on `5,230` training lesions.
4. **Incomplete Clinical Metadata at Inference:** Patient metadata (`age`, `sex`, `localization`) contains missing/`unknown` entries and may be unavailable during deployment.

### Our Method (`P2: Decoupled Uncertainty-Gated Clinical Prior Fusion`, `+2,189` params)
- **Long-Tail Objective:** `LogitAdjustedFocalLoss` ($\tau=1.0, \gamma=1.5$) computed strictly from training-split class priors (`B2` / `P2`).
- **Decoupled Dual-Branch Optimization:** Separate visual (`ConvNeXt-Tiny`) and regularized clinical prior (`meta_prior_net` with Modality Dropout $p=0.3$) branches trained with independent best-epoch selection to prevent metadata overfitting from corrupting pretrained visual features.
- **6-Parameter Uncertainty-Aware Gate:** Calibrated solely on `val` logits to modulate clinical prior strength $\alpha \cdot g(u(x), \text{mask})$ using normalized visual entropy $u(x)$ and metadata presence indicators, with an exact mathematical fallback ($z_{\text{fused}} \equiv z_{\text{vis}}$) when all metadata is missing.

---

## 2. Experimental Results Summary (18 Runs, Lesion-Grouped Test Set)

### Main 3-Seed Comparison (Seeds `42`, `123`, `2026` — `mean ± std`)

| Model | Loss | Added Params | Macro-F1 | Balanced Acc. | Malignant Recall | F1 @ 100% Missing Meta | Inference Latency (T4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** (`ImageOnlyNet`) | CE | `0` (`27.83M`) | `0.7290 ± 0.0101` | `0.7127 ± 0.0160` | `0.6876 ± 0.0086` | `0.7290 ± 0.0101` | `6.07–6.14 ms` |
| **B2** (`ImageOnlyNet`) | LA-Focal | `0` (`27.83M`) | **`0.7406 ± 0.0301`** | `0.7713 ± 0.0367` | `0.7120 ± 0.0546` | **`0.7406 ± 0.0301`** | `6.34–6.74 ms` |
| **B3** (`NaiveConcatFusionNet`) | LA-Focal | `+6,208` | `0.7235 ± 0.0180` | `0.7582 ± 0.0217` | **`0.7397 ± 0.0136`** | `0.7132 ± 0.0193` | `6.14–6.34 ms` |
| **P1** (`ReliabilityGatedFusionNet`, V1) | LA-Focal | `+419,911` | `0.7177 ± 0.0043` | `0.7443 ± 0.0046` | `0.6974 ± 0.0262` | `0.7105 ± 0.0102` | `6.41–6.68 ms` |
| **P2** (`DecoupledUncertaintyGatedNet`, V2) | LA-Focal | **`+2,189`** | `0.7269 ± 0.0131` | **`0.7739 ± 0.0065`** | `0.7342 ± 0.0073` | `0.7254 ± 0.0067` | `6.53–6.88 ms` |

**Key Takeaways:**
- **`P2` achieves the highest Balanced Accuracy (`0.7739 ± 0.0065`, `5.6x` lower std than `B2`) and lowest-variance Malignant Recall (`0.7342 ± 0.0073`, `+4.66%` over `B1`, `+2.22%` over `B2` with `7.5x` lower std)** while adding only `2,189` parameters.
- **Metadata Dropout Resilience:** Under `100%` synthetic missing metadata, `P2` retains `0.7254 ± 0.0067` Macro-F1 (`-0.0015` drop), outperforming `B3` (`0.7132`) and `P1` (`0.7105`).
- **Clinical Image-Noise Generalization (`reports/corruption_summary.csv`, `seed=42`):** Under `hair_vignette` artifacts, `P2` preserves the highest Balanced Accuracy (`0.7309` vs `0.6597` `B1`, `0.7103` `B2`, `0.7046` `B3`, `0.7234` `P1`).
- **Ablations (`A1`–`A3`, `seed=42`):** Removing Modality Dropout (`A1`: `0.7144`), LA-Focal (`A2`: `0.7142`), or gating (`A3`: `0.7295`) in `P1` confirms both the importance of long-tail logit adjustment and why heavy joint gating hurts generalization compared to `P2`.
- **Qualitative Grad-CAM Rescue (`reports/gradcam_cases.json`):** On ambiguous melanoma `ISIC_0025891` (female, 65y, lower extremity), both `B1` and `P2`'s visual-only branch misclassify as `nv`, whereas `P2`'s uncertainty-gated clinical prior (`u=0.35, g=0.73`) correctly classifies `mel`.

![3-Seed Comparison and Missing Metadata Stress Test](paper/figures/fig2_robustness_multiseed.png)
![Grad-CAM Error Analysis](paper/figures/fig5_gradcam_error_analysis.png)

---

## 3. Repository Structure

```text
.
├── configs/                        # Aligned YAML configs (B1-B3, P1, A1-A3, P2)
├── data/
│   └── processed/
│       └── splits.csv              # Leakage-free lesion-grouped 70/15/15 split (seed=42)
├── docs/
│   └── research_plan.md            # Problem formulation, hypotheses, and protocol
├── notebooks/
│   └── kaggle_run_ham10000.ipynb   # Resumable Kaggle GPU runner notebook
├── paper/
│   └── figures/                    # Publication 300-DPI figures (fig1..fig5)
├── reports/
│   ├── eda_summary.json            # Step 1 dataset integrity & imbalance audit
│   ├── split_summary.json          # Step 2 zero-leakage verification
│   ├── summary_main.csv            # All 18 runs test metrics + efficiency
│   ├── summary_missing_meta.csv    # 0%/25%/50%/100% missing-metadata stress test
│   ├── summary_multiseed.csv       # 3-seed mean/std summary across B1-B3, P1, P2
│   ├── summary_tables.md           # Formatted Markdown tables
│   ├── corruption_summary.csv      # Clean/Blur/IllumShift/HairVignette metrics
│   └── gradcam_cases.json          # Selected Grad-CAM success/failure case records
├── runs/                           # 18 run directories (configs, histories, metrics, predictions)
├── scripts/
│   ├── inspect_ham10000.py         # Step 1 EDA & integrity check
│   ├── create_splits.py            # Step 2 lesion-grouped split generator
│   ├── verify_pipeline.py          # Fast unit tests for models, losses, and zero-meta fallback
│   ├── run_experiments.py          # Resumable multi-run orchestrator & table aggregator
│   ├── eval_corruptions.py         # Step 4 image-corruption robustness evaluator
│   ├── generate_paper_figures.py   # Generates all 5 paper figures & Grad-CAM grid
│   └── pack_kaggle_bundle.py       # Packages lightweight code bundle for Kaggle
├── src/
│   ├── __init__.py
│   ├── dataset.py                  # Leakage-free MetadataProcessor, transforms, HAM10000Dataset
│   ├── losses.py                   # CE, Weighted CE, LogitAdjustedFocalLoss
│   ├── models.py                   # ImageOnlyNet, NaiveConcatFusionNet, ReliabilityGatedFusionNet, DecoupledUncertaintyGatedNet
│   ├── metrics.py                  # Macro-F1, BalAcc, MalRecall, AUROC, ECE, latency/VRAM profiler
│   ├── utils.py                    # Shared seeding, class-count, and checkpoint-loading helpers
│   ├── train.py                    # AMP training loop + decoupled branch & val-gate calibration
│   └── evaluate.py                 # Standardized val/test evaluation + missing-metadata sweep
├── LICENSE
├── README.md
└── requirements.txt
```

---

## 4. Data Access & Leakage-Free Setup

Raw HAM10000 images are **not** committed to Git (respecting the **CC-BY-NC 4.0** license and repository size limits). Download the dataset from either official source:

- **Kaggle:** https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000  
  Download `HAM10000_metadata.csv`, `HAM10000_images_part_1.zip`, and `HAM10000_images_part_2.zip` (skip `hmnist_*.csv`).
- **Harvard Dataverse (Official Archive, CC-BY-NC 4.0):** https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T

Extract into `data/`:
```text
data/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/*.jpg
├── HAM10000_images_part_2/*.jpg
└── processed/splits.csv          # Already tracked in repo
```

---

## 5. Environment Setup

### Local (Windows / Linux with CUDA GPU)
Verified with **Python 3.11.9**, **PyTorch 2.6.0+cu124**, **timm 1.0.31**, and **RTX 2050 4 GB**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### Kaggle GPU (`T4 x2` / `P100`)
1. Generate or upload `kaggle_code_bundle.zip` via `python scripts/pack_kaggle_bundle.py`.
2. Import [notebooks/kaggle_run_ham10000.ipynb](notebooks/kaggle_run_ham10000.ipynb), attach `kmader/skin-cancer-mnist-ham10000` and the code bundle, enable GPU + Internet + Persistence (`Files only`), and run Cells 1–6.

---

## 6. Reproducing All Results (Execution Order)

```bash
# 1. Step 1 EDA & data integrity audit (10,015 images, 7,470 lesions)
python scripts/inspect_ham10000.py --data-dir data --out reports/eda_summary.json

# 2. Step 2 leakage-free lesion-grouped split (0 lesion_id overlap verified)
python scripts/create_splits.py --data-dir data --out-csv data/processed/splits.csv --report reports/split_summary.json --seed 42

# 3. Fast unit test (all 5 model architectures, losses, AMP backward, and 0%-metadata fallback)
python scripts/verify_pipeline.py

# 4. Run full experimental suites (resumable; skips completed checkpoints/metrics)
python scripts/run_experiments.py --suite main --batch-size 32 --grad-accum-steps 1
python scripts/run_experiments.py --suite multiseed --batch-size 32 --grad-accum-steps 1
python scripts/run_experiments.py --suite v2 --batch-size 32 --grad-accum-steps 1

# Or train & evaluate a single configuration (e.g., P2 on 4 GB VRAM):
python src/train.py --config configs/p2_dug_cpf.yaml --seed 42 --batch-size 16 --grad-accum-steps 2
python src/evaluate.py --run-dir runs/p2_dug_cpf_s42 --split test --missing-meta-rates 0.0 0.25 0.5 1.0 --measure-efficiency

# 5. Image-corruption generalization test (requires seed-42 best.pt checkpoints)
python scripts/eval_corruptions.py

# 6. Regenerate all 5 publication figures & Grad-CAM grid (requires seed-42 best.pt checkpoints)
python scripts/generate_paper_figures.py
```

---

## 7. Model Checkpoints

Binary model checkpoints (`runs/<run_name>/best.pt`, ~106 MB each) are excluded via `.gitignore`.
- Every run's hyperparameters, train-fitted `metadata_processor.json`, training history, `val`/`test` metric JSONs, and per-sample `test_predictions.csv` are tracked directly in `runs/`.
- To reproduce `eval_corruptions.py` or `generate_paper_figures.py` without retraining, place the seed-42 `best.pt` files (`b1_convnext_ce_s42`, `b2_convnext_la_focal_s42`, `b3_naive_concat_s42`, `p1_proposed_rgf_s42`, `p2_dug_cpf_s42`) inside `runs/<run_name>/best.pt` from Kaggle Output or `<CHECKPOINT_RELEASE_LINK>`.

---

## 8. Attribution & Licensing

| Component | Source / License | Usage in This Repository |
| :--- | :--- | :--- |
| **Core pipeline, losses, fusion models, orchestrator, evaluation & figure scripts** | **Original implementation (MIT License)** | `src/*.py`, `scripts/*.py`, `configs/*.yaml`, `notebooks/*.ipynb` |
| **ConvNeXt-Tiny backbone & ImageNet weights** | [`timm`](https://github.com/huggingface/pytorch-image-models) (Apache-2.0) | Loaded via `timm.create_model("convnext_tiny", ...)` in `src/models.py` |
| **Grad-CAM visualization** | [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam) (MIT) | Used in `scripts/generate_paper_figures.py` |
| **HAM10000 dataset** | Tschandl et al., *Scientific Data* 2018 (CC-BY-NC 4.0) | Downloaded externally; not redistributed |
| **PyTorch, torchvision, scikit-learn, pandas, matplotlib, seaborn, Pillow** | Upstream open-source licenses | Standard training, metrics, and visualization stack |
