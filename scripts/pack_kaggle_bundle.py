"""Package lightweight code, configs, scripts, and leakage-free splits for Kaggle."""

from __future__ import annotations

import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUNDLE_PATH = PROJECT_ROOT / "kaggle_code_bundle.zip"


def collect_bundle_files() -> list[Path]:
    files: list[Path] = []
    for folder, pattern in (("src", "*.py"), ("configs", "*.yaml"), ("scripts", "*.py")):
        folder_path = PROJECT_ROOT / folder
        if folder_path.is_dir():
            for p in sorted(folder_path.rglob(pattern)):
                if "__pycache__" not in p.parts:
                    files.append(p)

    for rel in ("data/processed/splits.csv", "requirements.txt", "README.md"):
        p = PROJECT_ROOT / rel
        if p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Required bundle file missing: {p}")

    return files


def main() -> int:
    files = collect_bundle_files()
    with zipfile.ZipFile(BUNDLE_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            arcname = p.relative_to(PROJECT_ROOT).as_posix()
            zf.write(p, arcname=arcname)

    size_kb = BUNDLE_PATH.stat().st_size / 1024.0
    print(f"Created {BUNDLE_PATH} ({size_kb:.1f} KB, {len(files)} files):")
    for p in files:
        print(f"  - {p.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
