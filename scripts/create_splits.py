"""Step 2 leakage-free lesion-grouped stratified split generator for HAM10000.

Runs with Python 3.11 standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLIT_NAMES = ("train", "val", "test")


def is_inside_processed(path: Path, root: Path) -> bool:
    """Return True if path lies inside a 'processed' subdirectory of root."""
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        rel_parts = path.parts
    return "processed" in rel_parts


def index_images(data_dir: Path) -> dict[str, str]:
    """Map image_id (stem) to POSIX relative path under data_dir, asserting uniqueness."""
    image_map: dict[str, str] = {}
    duplicates: list[str] = []
    for path in sorted(data_dir.rglob("*")):
        if is_inside_processed(path, data_dir):
            continue
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            stem = path.stem
            rel = path.relative_to(data_dir).as_posix()
            if stem in image_map:
                duplicates.append(stem)
            else:
                image_map[stem] = rel
    if duplicates:
        raise ValueError(f"Duplicate image stems found on disk: {duplicates[:10]}")
    return image_map


def build_lesion_splits(
    rows: list[dict[str, str]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[dict[str, str], dict[str, int]]:
    """Assign each unique lesion_id to train/val/test stratified by dx."""
    lesion_dxs: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        les_id = row["lesion_id"].strip()
        dx = row["dx"].strip()
        lesion_dxs[les_id].add(dx)

    conflicts = {k: sorted(v) for k, v in lesion_dxs.items() if len(v) != 1}
    if conflicts:
        raise ValueError(f"Conflicting dx labels for lesion_id(s): {list(conflicts.items())[:5]}")

    unique_dxs = sorted({next(iter(v)) for v in lesion_dxs.values()})
    class_to_idx = {dx: i for i, dx in enumerate(unique_dxs)}

    lesions_by_dx: dict[str, list[str]] = defaultdict(list)
    for les_id, dxs in lesion_dxs.items():
        lesions_by_dx[next(iter(dxs))].append(les_id)

    rng = random.Random(seed)
    lesion_to_split: dict[str, str] = {}

    for dx in unique_dxs:
        lesions = sorted(lesions_by_dx[dx])
        rng.shuffle(lesions)
        n = len(lesions)
        n_val = max(1, round(n * val_ratio))
        n_test = max(1, round(n * test_ratio))
        n_train = n - n_val - n_test
        if n_train < 1:
            raise ValueError(f"Class '{dx}' has too few lesions ({n}) for requested ratios.")

        for les_id in lesions[:n_val]:
            lesion_to_split[les_id] = "val"
        for les_id in lesions[n_val : n_val + n_test]:
            lesion_to_split[les_id] = "test"
        for les_id in lesions[n_val + n_test :]:
            lesion_to_split[les_id] = "train"

    return lesion_to_split, class_to_idx


def verify_zero_leakage(output_rows: list[dict[str, object]], expected_count: int) -> None:
    """Assert disjoint lesion_ids and image_ids across splits and complete coverage."""
    if len(output_rows) != expected_count:
        raise AssertionError(f"Row count mismatch: {len(output_rows)} != {expected_count}")

    lesions_per_split: dict[str, set[str]] = {s: set() for s in SPLIT_NAMES}
    images_per_split: dict[str, set[str]] = {s: set() for s in SPLIT_NAMES}

    for r in output_rows:
        s = str(r["split"])
        lesions_per_split[s].add(str(r["lesion_id"]))
        images_per_split[s].add(str(r["image_id"]))

    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        les_overlap = lesions_per_split[a] & lesions_per_split[b]
        img_overlap = images_per_split[a] & images_per_split[b]
        if les_overlap:
            raise AssertionError(f"Lesion leakage between {a} and {b}: {len(les_overlap)}")
        if img_overlap:
            raise AssertionError(f"Image leakage between {a} and {b}: {len(img_overlap)}")


def build_split_summary(
    output_rows: list[dict[str, object]],
    class_to_idx: dict[str, int],
    seed: int,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, object]:
    """Compute per-split image & unique-lesion breakdowns."""
    splits_info: dict[str, object] = {}
    classes = sorted(class_to_idx.keys())

    for split_name in SPLIT_NAMES:
        s_rows = [r for r in output_rows if r["split"] == split_name]
        img_counts = Counter(str(r["dx"]) for r in s_rows)
        les_seen: dict[str, str] = {str(r["lesion_id"]): str(r["dx"]) for r in s_rows}
        les_counts = Counter(les_seen.values())
        total_imgs = len(s_rows)
        total_les = len(les_seen)

        per_class = {
            dx: {
                "images": img_counts[dx],
                "images_pct": round(100.0 * img_counts[dx] / total_imgs, 2) if total_imgs else 0.0,
                "lesions": les_counts[dx],
                "lesions_pct": round(100.0 * les_counts[dx] / total_les, 2) if total_les else 0.0,
            }
            for dx in classes
        }
        splits_info[split_name] = {
            "total_images": total_imgs,
            "total_lesions": total_les,
            "per_class": per_class,
        }

    return {
        "seed": seed,
        "ratios": {
            "train": round(1.0 - val_ratio - test_ratio, 4),
            "val": val_ratio,
            "test": test_ratio,
        },
        "class_to_idx": class_to_idx,
        "leakage_check": "PASSED",
        "total_images": len(output_rows),
        "total_lesions": sum(splits_info[s]["total_lesions"] for s in SPLIT_NAMES),
        "splits": splits_info,
    }


def print_summary(summary: dict[str, object], out_csv: Path, report_path: Path) -> None:
    """Print readable split summary table."""
    print("=" * 72)
    print("HAM10000 STEP 2 LEAKAGE-FREE SPLIT REPORT")
    print("=" * 72)
    print(f"Seed          : {summary['seed']}")
    print(f"Class mapping : {summary['class_to_idx']}")
    print(f"Leakage check : {summary['leakage_check']} (0 lesion_id & 0 image_id overlap)")
    print(f"Output CSV    : {out_csv}")
    print(f"Output JSON   : {report_path}")

    print("\n--- Split Totals ---")
    for s in SPLIT_NAMES:
        info = summary["splits"][s]
        pct_img = round(100.0 * info["total_images"] / summary["total_images"], 2)
        pct_les = round(100.0 * info["total_lesions"] / summary["total_lesions"], 2)
        print(
            f"  {s:<5} : {info['total_images']:>5} images ({pct_img:>5.2f}%) | "
            f"{info['total_lesions']:>5} unique lesions ({pct_les:>5.2f}%)"
        )

    print("\n--- Per-Class Breakdown (Images / Lesions) ---")
    header = f"  {'class':<7} {'train (img/les)':>18} {'val (img/les)':>16} {'test (img/les)':>16}"
    print(header)
    for dx in sorted(summary["class_to_idx"].keys()):
        tr = summary["splits"]["train"]["per_class"][dx]
        va = summary["splits"]["val"]["per_class"][dx]
        te = summary["splits"]["test"]["per_class"][dx]
        print(
            f"  {dx:<7} "
            f"{tr['images']:>5} / {tr['lesions']:<5}      "
            f"{va['images']:>4} / {va['lesions']:<4}     "
            f"{te['images']:>4} / {te['lesions']:<4}"
        )
    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create leakage-free lesion-grouped train/val/test splits for HAM10000."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-csv", type=Path, default=Path("data/processed/splits.csv"))
    parser.add_argument("--report", type=Path, default=Path("reports/split_summary.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    args = parser.parse_args()

    meta_csv = args.data_dir / "HAM10000_metadata.csv"
    if not meta_csv.is_file():
        print(f"[ERROR] Metadata CSV not found: {meta_csv}", file=sys.stderr)
        return 1

    with meta_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    image_map = index_images(args.data_dir)
    missing = [r["image_id"].strip() for r in rows if r["image_id"].strip() not in image_map]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} images on disk, e.g. {missing[:5]}")

    lesion_to_split, class_to_idx = build_lesion_splits(
        rows, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed
    )

    output_rows: list[dict[str, object]] = []
    for row in rows:
        les_id = row["lesion_id"].strip()
        img_id = row["image_id"].strip()
        dx = row["dx"].strip()
        output_rows.append(
            {
                "lesion_id": les_id,
                "image_id": img_id,
                "rel_path": image_map[img_id],
                "dx": dx,
                "dx_idx": class_to_idx[dx],
                "dx_type": (row.get("dx_type") or "").strip(),
                "age": (row.get("age") or "").strip(),
                "sex": (row.get("sex") or "").strip(),
                "localization": (row.get("localization") or "").strip(),
                "split": lesion_to_split[les_id],
            }
        )

    verify_zero_leakage(output_rows, len(rows))

    fieldnames = [
        "lesion_id",
        "image_id",
        "rel_path",
        "dx",
        "dx_idx",
        "dx_type",
        "age",
        "sex",
        "localization",
        "split",
    ]
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    summary = build_split_summary(
        output_rows,
        class_to_idx=class_to_idx,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print_summary(summary, args.out_csv, args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
