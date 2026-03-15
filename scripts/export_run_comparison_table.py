from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a comparison table for multiple run directories.")
    parser.add_argument(
        "--run_dirs",
        nargs="+",
        required=True,
        help="One or more run directories containing config.json and run_summary.csv",
    )
    parser.add_argument(
        "--out_prefix",
        type=Path,
        required=True,
        help="Output prefix without extension",
    )
    return parser.parse_args()


def read_summary_csv(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        raise ValueError(f"No rows found in summary csv: {path}")
    return rows[0]


def load_run(run_dir: Path) -> dict[str, object]:
    config_path = run_dir / "config.json"
    summary_path = run_dir / "run_summary.csv"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    summary = read_summary_csv(summary_path)

    context_source = str(config.get("context_source", "labeled"))
    context_frames = int(config.get("context_frames", 1))
    edge_mode = str(config.get("context_edge_mode", "n/a"))
    img_size = tuple(config.get("img_size", []))

    experiment = {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "context_source": context_source,
        "context_frames": context_frames,
        "edge_mode": edge_mode,
        "context_desc": build_context_desc(context_source, context_frames, edge_mode),
        "img_size": "x".join(str(v) for v in img_size),
        "in_channels": int(config.get("in_channels", 0)),
        "batch_size": int(config.get("batch_size", 0)),
        "train_samples": int(config.get("train_samples", 0)),
        "val_samples": int(config.get("val_samples", 0)),
        "lr": float(config.get("lr", 0.0)),
        "weight_decay": float(config.get("weight_decay", 0.0)),
        "ce_weights": str(config.get("ce_weights", "")),
        "dice_weights": str(config.get("dice_weights", "")),
        "best_mean_fg_iou": float(summary["best_mean_fg_iou"]),
        "best_mean_fg_iou_epoch": int(summary["best_mean_fg_iou_epoch"]),
        "best_mean_iou_sella_at_best_mean": float(summary["best_mean_fg_iou_iou_sella"]),
        "best_mean_iou_clival_at_best_mean": float(summary["best_mean_fg_iou_iou_clival_recess"]),
        "best_mean_precision": float(summary["best_mean_fg_iou_mean_fg_precision"]),
        "best_mean_precision_sella": float(summary["best_mean_fg_iou_precision_sella"]),
        "best_mean_precision_clival": float(summary["best_mean_fg_iou_precision_clival_recess"]),
        "best_iou_sella": float(summary["best_iou_sella"]),
        "best_iou_sella_epoch": int(summary["best_iou_sella_epoch"]),
        "best_iou_sella_mean_fg_iou": float(summary["best_iou_sella_mean_fg_iou"]),
        "best_iou_clival_recess": float(summary["best_iou_clival_recess"]),
        "best_iou_clival_recess_epoch": int(summary["best_iou_clival_recess_epoch"]),
        "best_iou_clival_mean_fg_iou": float(summary["best_iou_clival_recess_mean_fg_iou"]),
    }
    experiment["note"] = build_note(experiment)
    return experiment


def build_context_desc(context_source: str, context_frames: int, edge_mode: str) -> str:
    if context_source == "5fps":
        return f"5FPS + {context_frames}-frame ({edge_mode})"
    return f"Sparse labeled + {context_frames}-frame"


def build_note(experiment: dict[str, object]) -> str:
    run_name = str(experiment["run_name"])
    if "5fpsctx3" in run_name:
        return "Best overall. Denser 5FPS context improved both sella and clival IoU."
    if "5fpsctx5" in run_name:
        return "Longer temporal window did not help further; likely more temporal noise/redundancy."
    return "Baseline sparse-context run used for weight tuning reference."


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def set_widths(sheet) -> None:
    for column_cells in sheet.columns:
        max_len = 0
        col_letter = column_cells[0].column_letter
        for cell in column_cells:
            value = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(value))
        sheet.column_dimensions[col_letter].width = min(max(max_len + 2, 12), 40)


def highlight_best(sheet, headers: list[str], metric_keys: list[str]) -> None:
    green_fill = PatternFill(fill_type="solid", fgColor="E2F0D9")
    for metric in metric_keys:
        col_idx = headers.index(metric) + 1
        values = []
        for row_idx in range(2, sheet.max_row + 1):
            value = sheet.cell(row=row_idx, column=col_idx).value
            if isinstance(value, (int, float)):
                values.append(float(value))
        if not values:
            continue
        best_value = max(values)
        for row_idx in range(2, sheet.max_row + 1):
            cell = sheet.cell(row=row_idx, column=col_idx)
            if isinstance(cell.value, (int, float)) and abs(float(cell.value) - best_value) < 1e-12:
                cell.fill = green_fill


def percent_format(sheet, headers: list[str], metric_keys: list[str]) -> None:
    for metric in metric_keys:
        col_idx = headers.index(metric) + 1
        for row_idx in range(2, sheet.max_row + 1):
            sheet.cell(row=row_idx, column=col_idx).number_format = "0.00%"


def write_rows_sheet(workbook: Workbook, title: str, rows: list[dict[str, object]], metric_keys: list[str]) -> None:
    sheet = workbook.create_sheet(title)
    if not rows:
        return
    headers = list(rows[0].keys())
    sheet.append(headers)
    for row in rows:
        sheet.append([row.get(header, "") for header in headers])

    header_fill = PatternFill(fill_type="solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in sheet[1]:
        cell.fill = header_fill
        cell.font = header_font

    percent_format(sheet, headers, metric_keys)
    highlight_best(sheet, headers, metric_keys)
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    set_widths(sheet)


def export_xlsx(path: Path, runs: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    workbook.remove(workbook.active)

    baseline = runs[0]
    summary_rows = []
    for run in runs:
        summary_rows.append(
            {
                "run_name": run["run_name"],
                "context_desc": run["context_desc"],
                "img_size": run["img_size"],
                "in_channels": run["in_channels"],
                "train_samples": run["train_samples"],
                "val_samples": run["val_samples"],
                "best_mean_fg_iou": run["best_mean_fg_iou"],
                "best_mean_fg_iou_epoch": run["best_mean_fg_iou_epoch"],
                "sella_iou_at_best_mean": run["best_mean_iou_sella_at_best_mean"],
                "clival_iou_at_best_mean": run["best_mean_iou_clival_at_best_mean"],
                "best_iou_sella": run["best_iou_sella"],
                "best_iou_sella_epoch": run["best_iou_sella_epoch"],
                "best_iou_clival_recess": run["best_iou_clival_recess"],
                "best_iou_clival_recess_epoch": run["best_iou_clival_recess_epoch"],
                "delta_mean_vs_baseline": run["best_mean_fg_iou"] - baseline["best_mean_fg_iou"],
                "delta_sella_vs_baseline": run["best_iou_sella"] - baseline["best_iou_sella"],
                "delta_clival_vs_baseline": run["best_iou_clival_recess"] - baseline["best_iou_clival_recess"],
                "note": run["note"],
            }
        )

    metric_keys_summary = [
        "best_mean_fg_iou",
        "sella_iou_at_best_mean",
        "clival_iou_at_best_mean",
        "best_iou_sella",
        "best_iou_clival_recess",
        "delta_mean_vs_baseline",
        "delta_sella_vs_baseline",
        "delta_clival_vs_baseline",
    ]
    write_rows_sheet(workbook, "summary", summary_rows, metric_keys_summary)

    write_rows_sheet(
        workbook,
        "best_mean_epoch",
        [
            {
                "run_name": run["run_name"],
                "context_desc": run["context_desc"],
                "epoch": run["best_mean_fg_iou_epoch"],
                "mean_fg_iou": run["best_mean_fg_iou"],
                "sella_iou": run["best_mean_iou_sella_at_best_mean"],
                "clival_iou": run["best_mean_iou_clival_at_best_mean"],
                "mean_precision": run["best_mean_precision"],
                "sella_precision": run["best_mean_precision_sella"],
                "clival_precision": run["best_mean_precision_clival"],
            }
            for run in runs
        ],
        ["mean_fg_iou", "sella_iou", "clival_iou", "mean_precision", "sella_precision", "clival_precision"],
    )

    write_rows_sheet(
        workbook,
        "single_class_best",
        [
            {
                "run_name": run["run_name"],
                "context_desc": run["context_desc"],
                "best_iou_sella": run["best_iou_sella"],
                "best_iou_sella_epoch": run["best_iou_sella_epoch"],
                "mean_iou_at_best_sella": run["best_iou_sella_mean_fg_iou"],
                "best_iou_clival_recess": run["best_iou_clival_recess"],
                "best_iou_clival_epoch": run["best_iou_clival_recess_epoch"],
                "mean_iou_at_best_clival": run["best_iou_clival_mean_fg_iou"],
            }
            for run in runs
        ],
        ["best_iou_sella", "mean_iou_at_best_sella", "best_iou_clival_recess", "mean_iou_at_best_clival"],
    )

    write_rows_sheet(
        workbook,
        "config_compare",
        [
            {
                "run_name": run["run_name"],
                "context_source": run["context_source"],
                "context_frames": run["context_frames"],
                "edge_mode": run["edge_mode"],
                "in_channels": run["in_channels"],
                "img_size": run["img_size"],
                "batch_size": run["batch_size"],
                "train_samples": run["train_samples"],
                "val_samples": run["val_samples"],
                "lr": run["lr"],
                "weight_decay": run["weight_decay"],
                "ce_weights": run["ce_weights"],
                "dice_weights": run["dice_weights"],
            }
            for run in runs
        ],
        [],
    )

    notes_sheet = workbook.create_sheet("notes")
    notes_sheet.append(["item", "value"])
    notes_sheet.append(["baseline_run", baseline["run_name"]])
    notes_sheet.append(["best_overall_run", max(runs, key=lambda item: item["best_mean_fg_iou"])["run_name"]])
    notes_sheet.append(["best_sella_run", max(runs, key=lambda item: item["best_iou_sella"])["run_name"]])
    notes_sheet.append(["best_clival_run", max(runs, key=lambda item: item["best_iou_clival_recess"])["run_name"]])
    notes_sheet.append(["strict_5frame_fold1_train_samples", "454 (vs pad 505)"])
    notes_sheet.append(["strict_5frame_fold1_val_samples", "117 (vs pad 130)"])
    notes_sheet.append(
        [
            "interpretation",
            "5FPS + 3-frame gave the best overall trade-off. 5FPS + 5-frame did not beat it, likely because the longer temporal window introduced more temporal noise/redundancy than useful context.",
        ]
    )
    set_widths(notes_sheet)

    workbook.save(path)


def main() -> int:
    args = parse_args()
    run_dirs = [Path(item) for item in args.run_dirs]
    runs = [load_run(run_dir) for run_dir in run_dirs]
    write_csv(args.out_prefix.with_suffix(".csv"), runs)
    export_xlsx(args.out_prefix.with_suffix(".xlsx"), runs)
    print(f"Wrote: {args.out_prefix.with_suffix('.csv')}")
    print(f"Wrote: {args.out_prefix.with_suffix('.xlsx')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
