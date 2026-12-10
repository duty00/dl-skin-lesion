"""Step 4 image-corruption generalization test on the 1,485 HAM10000 test images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    MetadataProcessor,
)
from src.losses import build_loss  # noqa: E402
from src.train import evaluate_loader  # noqa: E402
from src.utils import compute_train_class_counts, load_trained_run  # noqa: E402

DEFAULT_RUNS = [
    "b1_convnext_ce_s42",
    "b2_convnext_la_focal_s42",
    "b3_naive_concat_s42",
    "p1_proposed_rgf_s42",
    "p2_dug_cpf_s42",
]
CORRUPTIONS = ["clean", "blur", "illum_shift", "hair_vignette"]


def apply_hair_vignette(img: Image.Image, seed: int) -> Image.Image:
    """Apply deterministic synthetic dermoscopic hairs and dark corner vignette."""
    rng = np.random.default_rng(seed)
    w, h = img.size
    arr = np.asarray(img, dtype=np.float32)

    # Radial dark corner vignette.
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    dist = np.sqrt(((xx - cx) / max(1.0, cx)) ** 2 + ((yy - cy) / max(1.0, cy)) ** 2)
    vignette = np.clip(1.0 - 0.55 * np.clip(dist - 0.55, 0.0, 1.5) ** 1.6, 0.25, 1.0)
    arr = arr * vignette[..., None]
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    # 8 thin dark hair-like curves/lines.
    draw = ImageDraw.Draw(out)
    for _ in range(8):
        x0 = float(rng.uniform(0, w))
        y0 = float(rng.uniform(0, h))
        angle = float(rng.uniform(0, 2.0 * np.pi))
        length = float(rng.uniform(w * 0.35, w * 0.95))
        xm = x0 + 0.5 * length * np.cos(angle) + float(rng.uniform(-18, 18))
        ym = y0 + 0.5 * length * np.sin(angle) + float(rng.uniform(-18, 18))
        x1 = x0 + length * np.cos(angle)
        y1 = y0 + length * np.sin(angle)
        shade = int(rng.integers(15, 55))
        width = int(rng.integers(1, 3))
        draw.line([(x0, y0), (xm, ym), (x1, y1)], fill=(shade, shade, shade), width=width)
    return out


class CorruptedHAM10000Dataset(Dataset):
    """Deterministic corrupted-image dataset for test robustness evaluation."""

    def __init__(
        self,
        df: pd.DataFrame,
        data_dir: Path,
        meta_proc: MetadataProcessor,
        corruption: str,
        img_size: int = 224,
        seed: int = 42,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.meta_proc = meta_proc
        self.corruption = corruption
        self.img_size = img_size
        self.seed = seed
        self.to_tensor_norm = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        img_path = self.data_dir / str(row["rel_path"])
        with Image.open(img_path) as raw_img:
            img = raw_img.convert("RGB").resize(
                (self.img_size, self.img_size), resample=Image.BILINEAR
            )

        if self.corruption == "blur":
            img = img.filter(ImageFilter.GaussianBlur(radius=1.5))
        elif self.corruption == "illum_shift":
            img = TF.adjust_brightness(img, 0.75)
            img = TF.adjust_contrast(img, 1.25)
        elif self.corruption == "hair_vignette":
            img = apply_hair_vignette(img, seed=self.seed + idx)
        elif self.corruption != "clean":
            raise ValueError(f"Unknown corruption: {self.corruption}")

        tensor_img = self.to_tensor_norm(img)
        meta_vec, meta_mask = self.meta_proc.transform_row(
            row.get("age"), row.get("sex"), row.get("localization")
        )
        return {
            "image": tensor_img,
            "meta": torch.from_numpy(meta_vec),
            "meta_mask": torch.from_numpy(meta_mask),
            "label": int(row["dx_idx"]),
            "image_id": str(row["image_id"]),
            "lesion_id": str(row["lesion_id"]),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate seed-42 models under test corruptions.")
    parser.add_argument("--runs", type=str, nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--splits-csv", type=Path, default=PROJECT_ROOT / "data/processed/splits.csv"
    )
    parser.add_argument("--runs-root", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    splits_df = pd.read_csv(args.splits_csv)
    train_df = splits_df[splits_df["split"] == "train"].reset_index(drop=True)
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    train_counts = compute_train_class_counts(train_df)

    all_results: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for run_name in args.runs:
        run_dir = args.runs_root / run_name
        cfg, meta_proc, model, _ = load_trained_run(run_dir, device)
        model_cfg = cfg["model"]

        criterion = build_loss(cfg["loss"], train_counts).to(device)
        img_size = int(cfg.get("data", {}).get("img_size", 224))
        all_results[run_name] = {}

        for corr in CORRUPTIONS:
            ds = CorruptedHAM10000Dataset(
                test_df, args.data_dir, meta_proc, corruption=corr, img_size=img_size, seed=42
            )
            loader = DataLoader(
                ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=use_amp
            )
            metrics, _ = evaluate_loader(model, loader, criterion, device, use_amp)
            all_results[run_name][corr] = metrics
            csv_rows.append(
                {
                    "run_name": run_name,
                    "arch": model_cfg["arch"],
                    "corruption": corr,
                    "macro_f1": metrics["macro_f1"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "malignant_mean_recall": metrics["malignant_mean_recall"],
                    "accuracy": metrics["accuracy"],
                    "ece": metrics["ece"],
                }
            )
            print(
                f"[{run_name:<24} | {corr:<13}] f1={metrics['macro_f1']:.4f} | "
                f"bal_acc={metrics['balanced_accuracy']:.4f} | mal_rec={metrics['malignant_mean_recall']:.4f}",
                flush=True,
            )

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.reports_dir / "corruption_results.json"
    out_csv = args.reports_dir / "corruption_summary.csv"
    out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(out_csv, index=False)
    print(f"[SAVED] {out_json} and {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
