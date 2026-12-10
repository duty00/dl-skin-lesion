# HAM10000 Skin Lesion Classification with Uncertainty-Gated Clinical Prior Fusion

Course research project for **CO3133 – Deep Learning and Applications** investigating class imbalance, multi-image lesion leakage, and incomplete patient metadata (`age`, `sex`, `localization`) on the HAM10000 dermatoscopic dataset (`10,015` images, `7,470` unique lesions).

When working on HAM10000, two issues show up immediately: `26.18%` of unique lesions (`1,956 / 7,470`, up to `6` images per lesion) appear multiple times, and benign nevi (`nv`) outnumber dermatofibroma (`df`) by `58.3x` at the image level (`74.01x` by lesion). To prevent evaluation leakage, all experiments use a strict lesion-grouped 70/15/15 split and train-only metadata scaling. Replacing standard cross-entropy with a Logit-Adjusted Focal Loss (`B2`) lifts Balanced Accuracy by `+5.86%`, though with high variance across random seeds. Adding our first end-to-end gated FiLM fusion module (`P1`, `+419,911` params) actually hurt test Macro-F1 by perturbing pretrained `ConvNeXt-Tiny` features. To fix this, we decoupled visual and clinical-prior training (`P2`, `+2,189` params) with independent best-epoch selection and a 6-parameter uncertainty gate calibrated on the validation set.

## Architecture

![Architecture Comparison P1 vs P2](paper/figures/fig0_architecture.png)

In `P2` (`DecoupledUncertaintyGatedNet`), the visual encoder (`ConvNeXt-Tiny`) and a small 2-layer metadata MLP (with Modality Dropout `p=0.3`) optimize separate Logit-Adjusted Focal losses and save their best validation checkpoints independently. After training, six scalar gate parameters are fit on validation logits so clinical priors contribute only when metadata is present and visual entropy `u(x)` is higher; when metadata is completely missing, the output falls back identically to `z_vis`.

## Results (18 Runs, Lesion-Grouped Test Set)

### 3-Seed Main Comparison (Seeds `42`, `123`, `2026` — `mean ± std`)

| Model | Loss | Added Params | Macro-F1 | Balanced Acc. | Malignant Recall | ECE | F1 @ 100% Missing Meta | T4 Latency (`bs=1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** (`ImageOnlyNet`) | CE | `0` (`27.83M`) | `0.7290 ± 0.0101` | `0.7127 ± 0.0160` | `0.6876 ± 0.0086` | `0.1335` | `0.7290 ± 0.0101` | `6.07–6.14 ms` |
| **B2** (`ImageOnlyNet`) | LA-Focal | `0` (`27.83M`) | **`0.7406 ± 0.0301`** | `0.7713 ± 0.0367` | `0.7120 ± 0.0546` | **`0.0871`** | **`0.7406 ± 0.0301`** | `6.34–6.74 ms` |
| **B3** (`NaiveConcatFusionNet`) | LA-Focal | `+6,208` | `0.7235 ± 0.0180` | `0.7582 ± 0.0217` | **`0.7397 ± 0.0136`** | `0.0920` | `0.7132 ± 0.0193` | `6.14–6.34 ms` |
| **P1** (`ReliabilityGatedFusionNet`, V1) | LA-Focal | `+419,911` | `0.7177 ± 0.0043` | `0.7443 ± 0.0046` | `0.6974 ± 0.0262` | `0.1009` | `0.7105 ± 0.0102` | `6.41–6.68 ms` |
| **P2** (`DecoupledUncertaintyGatedNet`, V2) | LA-Focal | `+2,189` | `0.7269 ± 0.0131` | **`0.7739 ± 0.0065`** | `0.7342 ± 0.0073` | `0.0946` | `0.7254 ± 0.0067` | `6.53–6.88 ms` |

While image-only `B2` gets the highest 3-seed average Macro-F1 (`0.7406`), its variance across seeds is large (`seed=2026` drops to `0.7058` Macro-F1 and `0.6506` Malignant Recall). `P2` gives the highest Balanced Accuracy (`0.7739 ± 0.0065`, 5.6x lower std than `B2`), steady Malignant Recall (`0.7342 ± 0.0073`, 7.5x lower std than `B2`), and holds `0.7254 ± 0.0067` Macro-F1 when all metadata is dropped at test time (`-0.0015` drop vs. `-0.0103` for `B3`).

### Clinical Image-Corruption Generalization (`seed=42`, Macro-F1 / Balanced Acc.)

| Model | Clean | Blur (`sigma=1.5`) | Illum. Shift | Hair + Vignette |
| :--- | :---: | :---: | :---: | :---: |
| **B1** (`Image + CE`) | `0.7352 / 0.7113` | `0.5462 / 0.5425` | `0.7152 / 0.6812` | `0.6912 / 0.6597` |
| **B2** (`Image + LA-Focal`) | **`0.7587`** / `0.7767` | `0.6268 / 0.6589` | **`0.7305 / 0.7374`** | **`0.7043`** / `0.7103` |
| **B3** (`Naive Concat`) | `0.7088 / 0.7393` | `0.5898 / 0.5960` | `0.7059 / 0.7147` | `0.7003 / 0.7046` |
| **P1** (`Gated FiLM V1`) | `0.7226 / 0.7459` | **`0.6450 / 0.6680`** | `0.7250 / 0.7312` | `0.7005 / 0.7234` |
| **P2** (`Decoupled UGF`) | `0.7377` / **`0.7783`** | `0.6007 / 0.6388` | `0.7092 / 0.7264` | `0.6992` / **`0.7309`** |

Ablation runs (`A1`–`A3` in `configs/`) and Grad-CAM case studies (`reports/gradcam_cases.json`) are detailed in `paper/main.tex`. On ambiguous melanoma `ISIC_0025891` (female, 65y, lower extremity), both `B1` and `P2`'s visual-only branch predicted `nv`, whereas `P2`'s gated clinical prior recovered `mel`.

![3-Seed Comparison and Missing Metadata Stress Test](paper/figures/fig2_robustness_multiseed.png)
![Grad-CAM Error Analysis](paper/figures/fig5_gradcam_error_analysis.png)

## Project Layout

```text
.
├── configs/                        # YAML configs for B1-B3, P1, A1-A3, and P2
├── data/
│   └── processed/splits.csv        # Fixed lesion-grouped 70/15/15 split (seed=42)
├── notebooks/
│   └── kaggle_run_ham10000.ipynb   # Resumable Kaggle GPU runner
├── paper/
│   ├── figures/                    # Paper figures (fig0..fig5, 300 DPI)
│   ├── main.tex                    # Springer LNCS manuscript
│   └── references.bib
├── reports/                        # EDA, split check, 18-run summaries, corruption & Grad-CAM logs
├── scripts/
│   ├── inspect_ham10000.py         # Step 1 dataset audit
│   ├── create_splits.py            # Step 2 lesion-grouped split generator
│   ├── verify_pipeline.py          # Unit tests for models, losses, and zero-meta fallback
│   ├── run_experiments.py          # Resumable experiment runner and summary aggregator
│   ├── eval_corruptions.py         # Synthetic blur / lighting / hair+vignette evaluation
│   ├── generate_arch_diagram.py    # Generates paper/figures/fig0_architecture.png
│   └── generate_paper_figures.py   # Generates paper/figures/fig1..fig5.png
├── src/
│   ├── dataset.py                  # Train-only MetadataProcessor, transforms, HAM10000Dataset
│   ├── losses.py                   # CE, Weighted CE, LogitAdjustedFocalLoss
│   ├── models.py                   # ImageOnly, NaiveConcat, ReliabilityGated, DecoupledUncertaintyGated
│   ├── metrics.py                  # Macro-F1, BalAcc, MalRecall, AUROC, ECE, latency/VRAM
│   ├── utils.py                    # Seeding, train class counts, checkpoint loading
│   ├── train.py                    # AMP training loop + decoupled branch & val-gate calibration
│   └── evaluate.py                 # Val/test evaluation and missing-metadata sweep
├── LICENSE
├── README.md
└── requirements.txt
```

## Setup & Data

1. **Download HAM10000** (not tracked in Git due to size and its CC-BY-NC 4.0 license) from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) or [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T) (`HAM10000_metadata.csv`, `HAM10000_images_part_1.zip`, `HAM10000_images_part_2.zip`), and extract them into `data/`:
   ```text
   data/
   ├── HAM10000_metadata.csv
   ├── HAM10000_images_part_1/*.jpg
   ├── HAM10000_images_part_2/*.jpg
   └── processed/splits.csv
   ```
2. **Install dependencies** (tested with Python 3.11.9, PyTorch `2.6.0+cu124`, `timm 1.0.31`):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   pip install -r requirements.txt
   ```

## How to Run

```bash
# 1. Inspect raw dataset and verify lesion-grouped split
python scripts/inspect_ham10000.py --data-dir data --out reports/eda_summary.json
python scripts/create_splits.py --data-dir data --out-csv data/processed/splits.csv --report reports/split_summary.json --seed 42

# 2. Run unit checks (shapes, AMP backward pass, and 0%-metadata fallback)
python scripts/verify_pipeline.py

# 3. Run full experiment suites (resumable; skips existing checkpoints/metrics)
python scripts/run_experiments.py --suite main --batch-size 32 --grad-accum-steps 1
python scripts/run_experiments.py --suite multiseed --batch-size 32 --grad-accum-steps 1
python scripts/run_experiments.py --suite v2 --batch-size 32 --grad-accum-steps 1

# Or run a single model on a 4 GB GPU:
python src/train.py --config configs/p2_dug_cpf.yaml --seed 42 --batch-size 16 --grad-accum-steps 2
python src/evaluate.py --run-dir runs/p2_dug_cpf_s42 --split test --missing-meta-rates 0.0 0.25 0.5 1.0 --measure-efficiency

# 4. Run image-corruption evaluation and regenerate all paper figures
python scripts/eval_corruptions.py
python scripts/generate_arch_diagram.py
python scripts/generate_paper_figures.py
```

For Kaggle GPU (`T4 x2` or `P100`), use `notebooks/kaggle_run_ham10000.ipynb` alongside the hosted HAM10000 dataset.

## Notes on Checkpoints & Credits

- Raw model checkpoints (`runs/*/best.pt`, ~106 MB each) and per-run prediction logs stay local via `.gitignore`; all aggregated experiment tables are tracked in `reports/`.
- Built with PyTorch, `timm` (`convnext_tiny` pretrained weights, Apache-2.0), `pytorch-grad-cam` (MIT), `scikit-learn`, and the HAM10000 dataset (Tschandl et al., *Scientific Data* 2018, CC-BY-NC 4.0). Original code is released under the [MIT License](LICENSE).
