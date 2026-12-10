"""Resumable experiment orchestrator and result table aggregator for HAM10000."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MAIN_CONFIGS = [
    "b1_convnext_ce",
    "b2_convnext_la_focal",
    "b3_naive_concat",
    "p1_proposed_rgf",
    "a1_no_moddrop",
    "a2_ce_loss",
    "a3_no_gate",
]
MULTISEED_CONFIGS = [
    "b1_convnext_ce",
    "b3_naive_concat",
    "p1_proposed_rgf",
]
V2_RUNS = [
    ("b2_convnext_la_focal", 123),
    ("b2_convnext_la_focal", 2026),
    ("p2_dug_cpf", 42),
    ("p2_dug_cpf", 123),
    ("p2_dug_cpf", 2026),
]


def resolve_config_path(spec: str) -> Path:
    """Resolve config stem or path under configs/."""
    p = Path(spec)
    if p.is_file():
        return p
    if not spec.endswith(".yaml"):
        candidate = PROJECT_ROOT / "configs" / f"{spec}.yaml"
        if candidate.is_file():
            return candidate
    candidate = PROJECT_ROOT / "configs" / spec
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"Could not find config: {spec}")


def build_run_plan(
    suite: str,
    configs: list[str] | None,
    seeds: list[int] | None,
) -> list[tuple[Path, int]]:
    """Return ordered list of (config_path, seed) pairs for the selected suite."""
    plan: list[tuple[Path, int]] = []
    if suite == "main":
        for name in MAIN_CONFIGS:
            plan.append((resolve_config_path(name), 42))
    elif suite == "multiseed":
        for seed in (123, 2026):
            for name in MULTISEED_CONFIGS:
                plan.append((resolve_config_path(name), seed))
    elif suite == "v2":
        for name, seed in V2_RUNS:
            plan.append((resolve_config_path(name), seed))
    elif suite == "all":
        for name in MAIN_CONFIGS:
            plan.append((resolve_config_path(name), 42))
        for seed in (123, 2026):
            for name in MULTISEED_CONFIGS:
                plan.append((resolve_config_path(name), seed))
        for name, seed in V2_RUNS:
            plan.append((resolve_config_path(name), seed))
    elif suite == "custom":
        if not configs:
            raise ValueError("--configs is required when --suite custom")
        seed_list = seeds if seeds else [42]
        for seed in seed_list:
            for name in configs:
                plan.append((resolve_config_path(name), int(seed)))
    else:
        raise ValueError(f"Unknown suite: {suite}")
    return plan


def run_subprocess(cmd: list[str], env: dict[str, str]) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, check=True)


def execute_single_run(
    config_path: Path,
    seed: int,
    args: argparse.Namespace,
    env: dict[str, str],
) -> None:
    run_name = f"{config_path.stem}_s{seed}"
    run_dir = args.output_root / run_name
    skip_existing = not args.no_skip_existing

    ckpt_path = run_dir / "best.pt"
    if skip_existing and ckpt_path.is_file():
        print(f"[SKIP TRAIN] Found existing checkpoint: {ckpt_path}", flush=True)
    else:
        train_cmd = [
            sys.executable,
            str(PROJECT_ROOT / "src/train.py"),
            "--config",
            str(config_path),
            "--data-dir",
            str(args.data_dir),
            "--splits-csv",
            str(args.splits_csv),
            "--output-root",
            str(args.output_root),
            "--run-name",
            run_name,
            "--seed",
            str(seed),
            "--batch-size",
            str(args.batch_size),
            "--grad-accum-steps",
            str(args.grad_accum_steps),
            "--num-workers",
            str(args.num_workers),
        ]
        if args.epochs is not None:
            train_cmd.extend(["--epochs", str(args.epochs)])
        if args.max_batches is not None:
            train_cmd.extend(["--max-batches", str(args.max_batches)])
        run_subprocess(train_cmd, env)

    val_json = run_dir / "val_metrics.json"
    if skip_existing and val_json.is_file():
        print(f"[SKIP EVAL VAL] Found existing: {val_json}", flush=True)
    else:
        val_cmd = [
            sys.executable,
            str(PROJECT_ROOT / "src/evaluate.py"),
            "--run-dir",
            str(run_dir),
            "--split",
            "val",
            "--data-dir",
            str(args.data_dir),
            "--splits-csv",
            str(args.splits_csv),
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--measure-efficiency",
        ]
        run_subprocess(val_cmd, env)

    test_json = run_dir / "test_metrics.json"
    if skip_existing and test_json.is_file():
        print(f"[SKIP EVAL TEST] Found existing: {test_json}", flush=True)
    else:
        test_cmd = [
            sys.executable,
            str(PROJECT_ROOT / "src/evaluate.py"),
            "--run-dir",
            str(run_dir),
            "--split",
            "test",
            "--data-dir",
            str(args.data_dir),
            "--splits-csv",
            str(args.splits_csv),
            "--missing-meta-rates",
            "0.0",
            "0.25",
            "0.5",
            "1.0",
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--measure-efficiency",
        ]
        run_subprocess(test_cmd, env)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _infer_config_stem(run_name: str) -> str:
    if "_s" in run_name:
        prefix, suffix = run_name.rsplit("_s", 1)
        if suffix.isdigit():
            return prefix
    return run_name


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format DataFrame as a clean GitHub-flavored Markdown table without extra deps."""
    if df.empty:
        return "_No runs found._"
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append("N/A" if pd.isna(v) else f"{v:.4f}")
            elif v is None or (isinstance(v, float) and pd.isna(v)):
                vals.append("N/A")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def aggregate_results(output_root: Path, reports_dir: Path) -> None:
    """Scan runs/*/test_metrics.json and generate summary CSVs and Markdown tables."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    main_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []

    if output_root.exists():
        run_dirs = sorted(p for p in output_root.iterdir() if p.is_dir())
    else:
        run_dirs = []

    for run_dir in run_dirs:
        test_data = _load_json(run_dir / "test_metrics.json")
        if test_data is None:
            continue

        cfg_path = run_dir / "config.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        run_meta = _load_json(run_dir / "run_meta.json") or {}
        val_best = _load_json(run_dir / "val_best_metrics.json") or {}

        run_name = run_dir.name
        config_stem = _infer_config_stem(run_name)
        model_cfg = cfg.get("model", {})
        loss_cfg = cfg.get("loss", {})
        seed = int(run_meta.get("seed", cfg.get("train", {}).get("seed", -1)))

        rates = test_data.get("results_by_missing_rate", {})
        m000 = rates.get("missing_0.00")
        if m000 is None and rates:
            m000 = next(iter(rates.values()))
        m000 = m000 or {}

        eff = test_data.get("efficiency", {})

        arch_name = model_cfg.get("arch", "unknown")
        use_gate = (
            True
            if arch_name == "decoupled_ugf"
            else model_cfg.get("use_reliability_gate", False)
        )

        main_rows.append(
            {
                "run_name": run_name,
                "config_stem": config_stem,
                "arch": arch_name,
                "loss": loss_cfg.get("name", "unknown"),
                "modality_dropout_p": model_cfg.get("modality_dropout_p", 0.0),
                "use_reliability_gate": use_gate,
                "seed": seed,
                "val_macro_f1": val_best.get("macro_f1"),
                "test_macro_f1": m000.get("macro_f1"),
                "test_bal_acc": m000.get("balanced_accuracy"),
                "test_mal_recall": m000.get("malignant_mean_recall"),
                "test_acc": m000.get("accuracy"),
                "test_auroc": m000.get("macro_auroc"),
                "test_ece": m000.get("ece"),
                "params": eff.get("total_params"),
                "latency_ms": eff.get("latency_ms_per_image"),
                "peak_vram_mb": eff.get("peak_vram_mb"),
            }
        )

        m025 = rates.get("missing_0.25", {})
        m050 = rates.get("missing_0.50", {})
        m100 = rates.get("missing_1.00", {})
        f1_0 = m000.get("macro_f1")
        f1_100 = m100.get("macro_f1")
        f1_drop = (
            round(float(f1_0) - float(f1_100), 6)
            if f1_0 is not None and f1_100 is not None
            else None
        )
        missing_rows.append(
            {
                "run_name": run_name,
                "config_stem": config_stem,
                "arch": model_cfg.get("arch", "unknown"),
                "seed": seed,
                "f1_m000": f1_0,
                "f1_m025": m025.get("macro_f1"),
                "f1_m050": m050.get("macro_f1"),
                "f1_m100": f1_100,
                "f1_drop_0_to_100": f1_drop,
                "mal_rec_m000": m000.get("malignant_mean_recall"),
                "mal_rec_m100": m100.get("malignant_mean_recall"),
            }
        )

    main_df = pd.DataFrame(main_rows)
    missing_df = pd.DataFrame(missing_rows)

    main_csv = reports_dir / "summary_main.csv"
    missing_csv = reports_dir / "summary_missing_meta.csv"
    main_df.to_csv(main_csv, index=False)
    missing_df.to_csv(missing_csv, index=False)

    # Multi-seed summary for configs with >= 2 seeds.
    multiseed_rows: list[dict[str, Any]] = []
    if not main_df.empty:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        missing_by_run = {r["run_name"]: r for r in missing_rows}
        for row in main_rows:
            grouped[str(row["config_stem"])].append(row)

        for stem, items in sorted(grouped.items()):
            if len(items) < 2:
                continue
            f1s = [float(x["test_macro_f1"]) for x in items if x["test_macro_f1"] is not None]
            bals = [float(x["test_bal_acc"]) for x in items if x["test_bal_acc"] is not None]
            mals = [float(x["test_mal_recall"]) for x in items if x["test_mal_recall"] is not None]
            f1_100s = [
                float(missing_by_run[x["run_name"]]["f1_m100"])
                for x in items
                if missing_by_run.get(x["run_name"], {}).get("f1_m100") is not None
            ]
            multiseed_rows.append(
                {
                    "config_stem": stem,
                    "n_seeds": len(items),
                    "macro_f1_mean": round(float(np.mean(f1s)), 6) if f1s else None,
                    "macro_f1_std": round(float(np.std(f1s, ddof=1)), 6) if len(f1s) > 1 else 0.0,
                    "bal_acc_mean": round(float(np.mean(bals)), 6) if bals else None,
                    "bal_acc_std": round(float(np.std(bals, ddof=1)), 6) if len(bals) > 1 else 0.0,
                    "mal_recall_mean": round(float(np.mean(mals)), 6) if mals else None,
                    "mal_recall_std": round(float(np.std(mals, ddof=1)), 6) if len(mals) > 1 else 0.0,
                    "f1_m100_mean": round(float(np.mean(f1_100s)), 6) if f1_100s else None,
                    "f1_m100_std": round(float(np.std(f1_100s, ddof=1)), 6)
                    if len(f1_100s) > 1
                    else 0.0,
                }
            )

    multiseed_df = pd.DataFrame(multiseed_rows)
    multiseed_csv = reports_dir / "summary_multiseed.csv"
    multiseed_df.to_csv(multiseed_csv, index=False)

    md_parts = [
        "# HAM10000 Experiment Summary Tables\n",
        "## 1. Main Comparison & Ablations (Test Set, 0% Synthetic Missing Metadata)\n",
        _df_to_markdown(main_df),
        "\n\n## 2. Missing-Metadata Stress Test (Test Set)\n",
        _df_to_markdown(missing_df),
        "\n\n## 3. Multi-Seed Variability (Mean / Std across Seeds)\n",
        _df_to_markdown(multiseed_df),
        "\n",
    ]
    md_path = reports_dir / "summary_tables.md"
    md_path.write_text("\n".join(md_parts), encoding="utf-8")
    print(f"\n[SUMMARY SAVED] {main_csv}, {missing_csv}, {multiseed_csv}, {md_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run and summarize HAM10000 baseline, proposed, and ablation experiments."
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="main",
        choices=["main", "multiseed", "v2", "all", "custom"],
    )
    parser.add_argument("--configs", type=str, nargs="*", default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--splits-csv", type=Path, default=PROJECT_ROOT / "data/processed/splits.csv"
    )
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    if not args.summarize_only:
        plan = build_run_plan(args.suite, args.configs, args.seeds)
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        print(f"[ORCHESTRATOR] Suite={args.suite} | Total runs={len(plan)}", flush=True)
        for idx, (cfg_path, seed) in enumerate(plan, start=1):
            print(
                f"\n==================== [{idx}/{len(plan)}] {cfg_path.stem} (seed={seed}) ====================",
                flush=True,
            )
            execute_single_run(cfg_path, seed, args, env)

    aggregate_results(args.output_root, args.reports_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
