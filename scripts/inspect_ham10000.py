"""Step 1 EDA & data-integrity inspection script for HAM10000.

Runs with Python 3.11 standard library only (Pillow is optional for resolution checks).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    Image = None

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MISSING_TOKENS = {"", "na", "nan", "null", "none", "unknown"}


def is_inside_processed(path: Path, root: Path) -> bool:
    """Return True if path lies inside a 'processed' subdirectory of root."""
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        rel_parts = path.parts
    return "processed" in rel_parts


def find_metadata_csv(data_dir: Path) -> Path | None:
    """Locate HAM10000_metadata.csv or a CSV containing image_id and lesion_id."""
    preferred = data_dir / "HAM10000_metadata.csv"
    if preferred.is_file():
        return preferred

    for csv_path in sorted(data_dir.rglob("*.csv")):
        if is_inside_processed(csv_path, data_dir) or csv_path.name == "splits.csv":
            continue
        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                header = {col.strip() for col in next(reader, [])}
        except OSError:
            continue
        if {"image_id", "lesion_id"}.issubset(header):
            return csv_path
    return None


def discover_images(data_dir: Path) -> dict[str, list[Path]]:
    """Recursively index image files by stem (image_id), skipping processed/."""
    image_map: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(data_dir.rglob("*")):
        if is_inside_processed(path, data_dir):
            continue
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_map[path.stem].append(path)
    return dict(image_map)


def compute_distribution(counts: Counter[str]) -> dict[str, object]:
    """Build sorted counts, percentages, and imbalance ratio."""
    total = sum(counts.values())
    sorted_items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    classes = [
        {
            "label": label,
            "count": count,
            "pct": round(100.0 * count / total, 2) if total else 0.0,
        }
        for label, count in sorted_items
    ]
    ratio = None
    if sorted_items and sorted_items[-1][1] > 0:
        ratio = round(sorted_items[0][1] / sorted_items[-1][1], 2)
    return {"total": total, "classes": classes, "imbalance_ratio": ratio}


def is_missing_value(val: str | None) -> bool:
    """Return True if a metadata string represents a missing or unknown entry."""
    if val is None:
        return True
    return val.strip().lower() in MISSING_TOKENS


def inspect_metadata(rows: list[dict[str, str]]) -> dict[str, object]:
    """Compute lesion grouping, label consistency, class balance, and completeness."""
    total_rows = len(rows)
    image_ids = [r.get("image_id", "").strip() for r in rows]
    lesion_to_images: dict[str, list[str]] = defaultdict(list)
    lesion_to_dx: dict[str, set[str]] = defaultdict(set)
    image_dx_counts: Counter[str] = Counter()
    dx_type_counts: Counter[str] = Counter()
    sex_counts: Counter[str] = Counter()
    loc_counts: Counter[str] = Counter()

    for row in rows:
        img_id = row.get("image_id", "").strip()
        les_id = row.get("lesion_id", "").strip()
        dx = row.get("dx", "").strip()
        if les_id:
            lesion_to_images[les_id].append(img_id)
            if dx:
                lesion_to_dx[les_id].add(dx)
        if dx:
            image_dx_counts[dx] += 1
        dx_type_counts[(row.get("dx_type") or "").strip() or "MISSING"] += 1
        sex_counts[(row.get("sex") or "").strip() or "MISSING"] += 1
        loc_counts[(row.get("localization") or "").strip() or "MISSING"] += 1

    multi_image_lesions = sum(1 for imgs in lesion_to_images.values() if len(imgs) > 1)
    max_imgs_per_lesion = max((len(imgs) for imgs in lesion_to_images.values()), default=0)
    unique_lesions = len(lesion_to_images)

    conflicting_lesions = {
        les_id: sorted(dxs)
        for les_id, dxs in lesion_to_dx.items()
        if len(dxs) > 1
    }

    lesion_dx_counts: Counter[str] = Counter()
    for dxs in lesion_to_dx.values():
        if len(dxs) == 1:
            lesion_dx_counts[next(iter(dxs))] += 1

    completeness: dict[str, dict[str, object]] = {}
    for col in ("age", "sex", "localization", "dx_type"):
        missing = sum(1 for r in rows if is_missing_value(r.get(col)))
        unknown = sum(
            1 for r in rows if (r.get(col) or "").strip().lower() == "unknown"
        )
        empty = missing - unknown
        completeness[col] = {
            "missing_or_unknown": missing,
            "empty_or_na": empty,
            "unknown_literal": unknown,
            "pct": round(100.0 * missing / total_rows, 2) if total_rows else 0.0,
        }

    ages: list[float] = []
    invalid_ages = 0
    for r in rows:
        raw_age = (r.get("age") or "").strip()
        if is_missing_value(raw_age):
            continue
        try:
            ages.append(float(raw_age))
        except ValueError:
            invalid_ages += 1

    age_stats = {
        "valid_count": len(ages),
        "invalid_count": invalid_ages,
        "min": min(ages) if ages else None,
        "max": max(ages) if ages else None,
        "mean": round(sum(ages) / len(ages), 2) if ages else None,
    }

    return {
        "total_rows": total_rows,
        "unique_image_ids": len(set(filter(None, image_ids))),
        "duplicate_metadata_image_ids": total_rows - len(set(image_ids)),
        "unique_lesion_ids": unique_lesions,
        "multi_image_lesions": {
            "count": multi_image_lesions,
            "pct": round(100.0 * multi_image_lesions / unique_lesions, 2)
            if unique_lesions
            else 0.0,
            "max_images_per_lesion": max_imgs_per_lesion,
        },
        "conflicting_lesion_labels": {
            "count": len(conflicting_lesions),
            "examples": dict(list(conflicting_lesions.items())[:10]),
        },
        "class_distribution_images": compute_distribution(image_dx_counts),
        "class_distribution_lesions": compute_distribution(lesion_dx_counts),
        "metadata_completeness": completeness,
        "dx_type_counts": dict(dx_type_counts.most_common()),
        "sex_counts": dict(sex_counts.most_common()),
        "localization_counts": dict(loc_counts.most_common()),
        "age_stats": age_stats,
    }


def check_image_resolutions(
    image_paths: list[Path], sample_limit: int
) -> dict[str, object]:
    """Sample images with Pillow if available to inspect resolutions and modes."""
    if Image is None:
        return {
            "status": "PIL not installed (skipped resolution check)",
            "checked": 0,
            "resolutions": {},
            "modes": {},
        }

    resolutions: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    errors: list[str] = []
    sampled = image_paths[: max(0, sample_limit)]

    for path in sampled:
        try:
            with Image.open(path) as img:
                resolutions[f"{img.width}x{img.height}"] += 1
                modes[img.mode] += 1
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path.name}: {exc}")

    return {
        "status": "checked",
        "checked": len(sampled),
        "resolutions": dict(resolutions.most_common()),
        "modes": dict(modes.most_common()),
        "read_errors": errors[:10],
    }


def print_report(summary: dict[str, object]) -> None:
    """Print a concise, human-readable EDA summary to stdout."""
    meta = summary["metadata"]
    align = summary["alignment"]
    res = summary["image_check"]

    print("=" * 68)
    print("HAM10000 STEP 1 EDA & INTEGRITY REPORT")
    print("=" * 68)
    print(f"Data dir      : {summary['data_dir']}")
    print(f"Metadata CSV  : {summary['metadata_csv']}")
    print(f"Total rows    : {meta['total_rows']}")
    print(f"Unique images : {meta['unique_image_ids']}")
    print(f"Unique lesions: {meta['unique_lesion_ids']}")

    multi = meta["multi_image_lesions"]
    print(
        f"Multi-image lesions: {multi['count']} ({multi['pct']}%, max {multi['max_images_per_lesion']} imgs/lesion)"
    )
    print(
        "  -> Leakage risk: random image-level split WILL leak same-lesion views across train/val/test."
    )
    print(
        f"Conflicting lesion labels (noise): {meta['conflicting_lesion_labels']['count']}"
    )

    print("\n--- Image-Metadata Alignment ---")
    print(f"Discovered image files : {align['total_image_files']}")
    print(f"Matched metadata IDs   : {align['matched_count']}")
    print(f"Missing image files    : {align['missing_image_count']}")
    print(f"Orphan image files     : {align['orphan_image_count']}")
    print(f"Duplicate image stems  : {align['duplicate_stem_count']}")

    print("\n--- Class Distribution (Image Level vs. Unique Lesion Level) ---")
    les_map = {
        c["label"]: c for c in meta["class_distribution_lesions"]["classes"]
    }
    for cls in meta["class_distribution_images"]["classes"]:
        lbl = cls["label"]
        l_info = les_map.get(lbl, {"count": 0, "pct": 0.0})
        print(
            f"  {lbl:<8} imgs={cls['count']:>5} ({cls['pct']:>5.2f}%) | lesions={l_info['count']:>5} ({l_info['pct']:>5.2f}%)"
        )
    print(
        f"Imbalance ratio (max/min): {meta['class_distribution_images']['imbalance_ratio']}x (images), "
        f"{meta['class_distribution_lesions']['imbalance_ratio']}x (lesions)"
    )

    print("\n--- Metadata Completeness ---")
    for col, info in meta["metadata_completeness"].items():
        print(
            f"  {col:<14} missing/unknown={info['missing_or_unknown']:>4} ({info['pct']:>5.2f}%) "
            f"[empty={info['empty_or_na']}, unknown={info['unknown_literal']}]"
        )
    age = meta["age_stats"]
    print(
        f"  age range      valid={age['valid_count']}, min={age['min']}, max={age['max']}, mean={age['mean']}"
    )
    print(f"  dx_type        {meta['dx_type_counts']}")
    print(f"  sex            {meta['sex_counts']}")

    print("\n--- Image Resolution Check ---")
    print(f"Status: {res['status']} (sampled {res['checked']})")
    if res["resolutions"]:
        print(f"Resolutions: {res['resolutions']}")
        print(f"Color modes: {res['modes']}")
    print("=" * 68)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect HAM10000 metadata, image alignment, leakage groups, and class balance."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing HAM10000_metadata.csv and extracted image folders.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/eda_summary.json"),
        help="Output JSON path for structured EDA summary.",
    )
    parser.add_argument(
        "--sample-images",
        type=int,
        default=200,
        help="Maximum number of images to inspect with Pillow (if installed).",
    )
    args = parser.parse_args()

    if not args.data_dir.exists():
        print(
            f"[MISSING DATASET] Directory not found: {args.data_dir}\n"
            "Please place HAM10000_metadata.csv and extracted image folders in data/.",
            file=sys.stderr,
        )
        return 1

    csv_path = find_metadata_csv(args.data_dir)
    if csv_path is None:
        print(
            f"[MISSING DATASET] Could not find HAM10000_metadata.csv inside: {args.data_dir}",
            file=sys.stderr,
        )
        return 1

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    image_map = discover_images(args.data_dir)
    meta_image_ids = {r.get("image_id", "").strip() for r in rows if r.get("image_id")}
    disk_image_ids = set(image_map.keys())

    matched_ids = meta_image_ids & disk_image_ids
    missing_ids = sorted(meta_image_ids - disk_image_ids)
    orphan_ids = sorted(disk_image_ids - meta_image_ids)
    duplicate_stems = {k: [str(p) for p in v] for k, v in image_map.items() if len(v) > 1}

    matched_paths = [image_map[img_id][0] for img_id in sorted(matched_ids)]

    summary: dict[str, object] = {
        "data_dir": str(args.data_dir),
        "metadata_csv": str(csv_path),
        "metadata": inspect_metadata(rows),
        "alignment": {
            "total_image_files": sum(len(v) for v in image_map.values()),
            "unique_image_stems_on_disk": len(disk_image_ids),
            "matched_count": len(matched_ids),
            "missing_image_count": len(missing_ids),
            "missing_image_examples": missing_ids[:10],
            "orphan_image_count": len(orphan_ids),
            "orphan_image_examples": orphan_ids[:10],
            "duplicate_stem_count": len(duplicate_stems),
            "duplicate_stem_examples": dict(list(duplicate_stems.items())[:10]),
        },
        "image_check": check_image_resolutions(matched_paths, args.sample_images),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print_report(summary)
    print(f"Saved JSON summary to: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
