from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Excel report and annotated visuals for one endoscopy run")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--xlsx_name", type=str, default="analysis_report.xlsx")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_epoch_rows(run_dir: Path) -> list[dict[str, float]]:
    csv_path = run_dir / "epoch_metrics.csv"
    rows: list[dict[str, float]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            parsed: dict[str, float] = {}
            for key, value in row.items():
                if key == "epoch":
                    parsed[key] = int(value)
                else:
                    parsed[key] = float(value)
            parsed["class_gap_iou"] = abs(parsed["val_iou_sella"] - parsed["val_iou_clival_recess"])
            parsed["min_two_iou"] = min(parsed["val_iou_sella"], parsed["val_iou_clival_recess"])
            rows.append(parsed)
    if not rows:
        raise RuntimeError(f"No rows found in {csv_path}")
    return rows


def pick_max(rows: list[dict[str, float]], key: str) -> dict[str, float]:
    return max(rows, key=lambda row: row[key])


def pick_min(rows: list[dict[str, float]], key: str) -> dict[str, float]:
    return min(rows, key=lambda row: row[key])


def compute_report_payload(rows: list[dict[str, float]]) -> dict[str, Any]:
    top5 = sorted(rows, key=lambda row: row["val_mean_fg_iou"], reverse=True)[:5]
    pre_restart_rows = [row for row in rows if int(row["epoch"]) <= 49]
    post_restart_rows = [row for row in rows if int(row["epoch"]) >= 50]

    scenario_rows = [
        ("Best overall mean IoU", pick_max(rows, "val_mean_fg_iou"), "Best all-around checkpoint"),
        ("Best sella IoU", pick_max(rows, "val_iou_sella"), "Strongest sella, but not best overall"),
        (
            "Best clival recess IoU",
            pick_max(rows, "val_iou_clival_recess"),
            "Best checkpoint for the harder class",
        ),
        ("Highest mean precision", pick_max(rows, "val_mean_fg_precision"), "Most conservative predictions"),
        ("Lowest val loss", pick_min(rows, "val_loss"), "Earliest strong and balanced checkpoint"),
        (
            "Best balanced two-class IoU",
            pick_max(rows, "min_two_iou"),
            "Best protection for the weaker class",
        ),
        (
            "Best pre-restart",
            pick_max(pre_restart_rows or rows, "val_mean_fg_iou"),
            "Best checkpoint before warm restart",
        ),
        (
            "Best post-restart",
            pick_max(post_restart_rows or rows, "val_mean_fg_iou"),
            "Best checkpoint after warm restart",
        ),
        ("Worst overall mean IoU", pick_min(rows, "val_mean_fg_iou"), "Worst validation checkpoint"),
    ]

    summary_keys = [
        "val_iou_sella",
        "val_iou_clival_recess",
        "val_mean_fg_iou",
        "val_precision_sella",
        "val_precision_clival_recess",
        "val_mean_fg_precision",
        "val_loss",
        "class_gap_iou",
        "min_two_iou",
    ]
    top5_mean = {"epoch": "", "lr": "", "note": "Top-5 mean"}
    top5_std = {"epoch": "", "lr": "", "note": "Top-5 std"}
    for key in summary_keys:
        values = [float(row[key]) for row in top5]
        top5_mean[key] = statistics.mean(values)
        top5_std[key] = statistics.pstdev(values)

    return {
        "scenario_rows": scenario_rows,
        "top5": top5,
        "top5_mean": top5_mean,
        "top5_std": top5_std,
    }


def pct(value: float) -> float:
    return float(value) * 100.0


def add_multiline_banner(image: np.ndarray, lines: list[str]) -> np.ndarray:
    lines = [str(line).strip() for line in lines if str(line).strip()]
    if not lines:
        return image
    line_height = 34
    top_padding = 14
    bottom_padding = 12
    banner_h = top_padding + bottom_padding + line_height * len(lines)
    canvas = np.full((image.shape[0] + banner_h, image.shape[1], 3), 14, dtype=np.uint8)
    canvas[banner_h:] = image
    for idx, line in enumerate(lines):
        y = top_padding + (idx + 1) * line_height - 8
        cv2.putText(
            canvas,
            line,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
    return canvas


def build_visual_lines(summary: dict[str, Any]) -> list[str]:
    tag = str(summary.get("tag", "epoch_visual"))
    epoch = int(summary.get("epoch", 0))
    metrics = dict(summary.get("val_metrics", {}))
    title = (
        f"{tag.replace('_', ' ')} | epoch {epoch} | "
        f"val loss {float(metrics.get('loss', 0.0)):.4f} | "
        f"mean IoU {pct(float(metrics.get('mean_fg_iou', 0.0))):.2f} | "
        f"mean precision {pct(float(metrics.get('mean_fg_precision', 0.0))):.2f}"
    )
    iou_line = (
        f"IoU: sella {pct(float(metrics.get('iou_sella', 0.0))):.2f} | "
        f"clival recess {pct(float(metrics.get('iou_clival_recess', 0.0))):.2f}"
    )
    precision_line = (
        f"Precision: sella {pct(float(metrics.get('precision_sella', 0.0))):.2f} | "
        f"clival recess {pct(float(metrics.get('precision_clival_recess', 0.0))):.2f}"
    )
    return [title, iou_line, precision_line]


def annotate_visual_folder(tag_dir: Path) -> None:
    summary_path = tag_dir / "summary.json"
    if not summary_path.exists():
        return
    summary = read_json(summary_path)
    raw_dir = tag_dir / "_raw"
    raw_dir.mkdir(exist_ok=True)

    original_pngs = sorted(path for path in tag_dir.glob("*.png"))
    raw_pngs = sorted(path for path in raw_dir.glob("*.png"))
    if not raw_pngs and original_pngs:
        for image_path in original_pngs:
            raw_copy = raw_dir / image_path.name
            raw_copy.write_bytes(image_path.read_bytes())
        raw_pngs = sorted(path for path in raw_dir.glob("*.png"))

    lines = build_visual_lines(summary)
    for source_path in raw_pngs:
        bgr = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        annotated = add_multiline_banner(rgb, lines)
        out_path = tag_dir / source_path.name
        cv2.imwrite(str(out_path), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

    summary["annotated_visuals"] = True
    summary["raw_backup_dir"] = str(raw_dir)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def set_cell_style(cell, *, bold: bool = False, fill: PatternFill | None = None, align: str = "center") -> None:
    cell.font = Font(bold=bold, name="Calibri")
    cell.alignment = Alignment(horizontal=align, vertical="center", wrap_text=True)
    thin = Side(border_style="thin", color="000000")
    cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)
    if fill is not None:
        cell.fill = fill


def build_summary_sheet(
    wb: Workbook,
    run_name: str,
    payload: dict[str, Any],
) -> None:
    ws = wb.active
    ws.title = "Summary"
    ws.merge_cells("A1:M1")
    ws["A1"] = run_name
    set_cell_style(ws["A1"], bold=True, fill=PatternFill("solid", fgColor="D9EAD3"))

    ws.merge_cells("A2:A3")
    ws.merge_cells("B2:D2")
    ws.merge_cells("E2:G2")
    ws.merge_cells("H2:H3")
    ws.merge_cells("I2:I3")
    ws.merge_cells("J2:J3")
    ws.merge_cells("K2:K3")
    ws.merge_cells("L2:L3")
    ws.merge_cells("M2:M3")

    header_fill = PatternFill("solid", fgColor="D9D9D9")
    sub_fill = PatternFill("solid", fgColor="EDEDED")
    headers = {
        "A2": "Scenario",
        "B2": "IoU (%)",
        "E2": "Precision (%)",
        "H2": "Val Loss",
        "I2": "LR",
        "J2": "Gap (%)",
        "K2": "Min IoU (%)",
        "L2": "Epoch",
        "M2": "Notes",
        "B3": "sella",
        "C3": "clival recess",
        "D3": "mean",
        "E3": "sella",
        "F3": "clival recess",
        "G3": "mean",
    }
    for ref, value in headers.items():
        ws[ref] = value
        set_cell_style(ws[ref], bold=True, fill=header_fill if ref.endswith("2") else sub_fill)

    row_idx = 4
    green_fill = PatternFill("solid", fgColor="A9D18E")
    darker_fill = PatternFill("solid", fgColor="8CC152")
    for scenario_name, row, note in payload["scenario_rows"]:
        row_fill = darker_fill if scenario_name == "Best overall mean IoU" else green_fill
        values = [
            scenario_name,
            pct(row["val_iou_sella"]),
            pct(row["val_iou_clival_recess"]),
            pct(row["val_mean_fg_iou"]),
            pct(row["val_precision_sella"]),
            pct(row["val_precision_clival_recess"]),
            pct(row["val_mean_fg_precision"]),
            float(row["val_loss"]),
            float(row["lr"]),
            pct(row["class_gap_iou"]),
            pct(row["min_two_iou"]),
            int(row["epoch"]),
            note,
        ]
        for col_idx, value in enumerate(values, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            set_cell_style(cell, bold=(scenario_name == "Best overall mean IoU"), fill=row_fill, align="left" if col_idx in (1, 13) else "center")
        row_idx += 1

    row_idx += 1
    for label, row in (("Top-5 mean", payload["top5_mean"]), ("Top-5 std", payload["top5_std"])):
        values = [
            label,
            pct(row["val_iou_sella"]),
            pct(row["val_iou_clival_recess"]),
            pct(row["val_mean_fg_iou"]),
            pct(row["val_precision_sella"]),
            pct(row["val_precision_clival_recess"]),
            pct(row["val_mean_fg_precision"]),
            float(row["val_loss"]),
            "",
            pct(row["class_gap_iou"]),
            pct(row["min_two_iou"]),
            "",
            label,
        ]
        for col_idx, value in enumerate(values, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            set_cell_style(cell, bold=True, fill=green_fill, align="left" if col_idx in (1, 13) else "center")
        row_idx += 1

    ws.freeze_panes = "A4"
    widths = {
        "A": 28,
        "B": 11,
        "C": 14,
        "D": 11,
        "E": 11,
        "F": 14,
        "G": 11,
        "H": 11,
        "I": 12,
        "J": 11,
        "K": 12,
        "L": 9,
        "M": 34,
    }
    for col_letter, width in widths.items():
        ws.column_dimensions[col_letter].width = width
    for row_num in range(1, row_idx):
        ws.row_dimensions[row_num].height = 24


def build_top5_sheet(wb: Workbook, top5: list[dict[str, float]]) -> None:
    ws = wb.create_sheet("Top5")
    headers = [
        "Rank",
        "Epoch",
        "LR",
        "Val Loss",
        "Sella IoU (%)",
        "Clival IoU (%)",
        "Mean IoU (%)",
        "Sella Precision (%)",
        "Clival Precision (%)",
        "Mean Precision (%)",
        "Gap (%)",
        "Min IoU (%)",
    ]
    header_fill = PatternFill("solid", fgColor="D9D9D9")
    for col_idx, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        set_cell_style(cell, bold=True, fill=header_fill)

    green_fill = PatternFill("solid", fgColor="C6E0B4")
    for rank, row in enumerate(top5, start=1):
        values = [
            rank,
            int(row["epoch"]),
            float(row["lr"]),
            float(row["val_loss"]),
            pct(row["val_iou_sella"]),
            pct(row["val_iou_clival_recess"]),
            pct(row["val_mean_fg_iou"]),
            pct(row["val_precision_sella"]),
            pct(row["val_precision_clival_recess"]),
            pct(row["val_mean_fg_precision"]),
            pct(row["class_gap_iou"]),
            pct(row["min_two_iou"]),
        ]
        for col_idx, value in enumerate(values, start=1):
            cell = ws.cell(row=rank + 1, column=col_idx, value=value)
            set_cell_style(cell, bold=(rank == 1), fill=green_fill)

    ws.freeze_panes = "A2"
    widths = [8, 8, 12, 12, 14, 14, 14, 18, 18, 18, 12, 12]
    for col_idx, width in enumerate(widths, start=1):
        ws.column_dimensions[chr(64 + col_idx)].width = width


def build_config_sheet(wb: Workbook, config: dict[str, Any], run_dir: Path) -> None:
    ws = wb.create_sheet("Config")
    header_fill = PatternFill("solid", fgColor="D9D9D9")
    for col_idx, header in enumerate(["Key", "Value"], start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        set_cell_style(cell, bold=True, fill=header_fill)

    preferred_keys = [
        "data_root",
        "fold",
        "out_dir",
        "img_size",
        "context_frames",
        "class_names",
        "ignore_outside_fov",
        "epochs",
        "batch_size",
        "num_workers",
        "pretrained_encoder",
        "lr",
        "weight_decay",
        "scheduler",
        "restart_t0",
        "restart_t_mult",
        "eta_min",
        "ce_weights",
        "dice_weights",
        "train_samples",
        "val_samples",
        "in_channels",
        "wandb_project",
        "wandb_run_name",
    ]
    row_idx = 2
    for key in preferred_keys:
        if key not in config:
            continue
        value = config.get(key)
        if isinstance(value, (list, dict)):
            value = json.dumps(value, ensure_ascii=True)
        ws.cell(row=row_idx, column=1, value=key)
        ws.cell(row=row_idx, column=2, value=str(value))
        set_cell_style(ws.cell(row=row_idx, column=1), bold=True)
        set_cell_style(ws.cell(row=row_idx, column=2), align="left")
        row_idx += 1

    visuals_dir = run_dir / "epoch_visuals"
    extra_items = {
        "best_epoch_dir": str(visuals_dir / "best_epoch"),
        "worst_epoch_dir": str(visuals_dir / "worst_epoch"),
        "summary_markdown": str(run_dir / "analysis_summary.md"),
        "summary_csv": str(run_dir / "analysis_key_epochs.csv"),
    }
    for key, value in extra_items.items():
        ws.cell(row=row_idx, column=1, value=key)
        ws.cell(row=row_idx, column=2, value=value)
        set_cell_style(ws.cell(row=row_idx, column=1), bold=True)
        set_cell_style(ws.cell(row=row_idx, column=2), align="left")
        row_idx += 1

    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 120


def build_visuals_sheet(wb: Workbook, run_dir: Path) -> None:
    ws = wb.create_sheet("VisualEpochs")
    header_fill = PatternFill("solid", fgColor="D9D9D9")
    headers = [
        "Tag",
        "Epoch",
        "Loss",
        "Sella IoU (%)",
        "Clival IoU (%)",
        "Mean IoU (%)",
        "Sella Precision (%)",
        "Clival Precision (%)",
        "Mean Precision (%)",
        "Folder",
    ]
    for col_idx, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        set_cell_style(cell, bold=True, fill=header_fill)

    row_idx = 2
    green_fill = PatternFill("solid", fgColor="C6E0B4")
    for tag in ("best_epoch", "worst_epoch"):
        summary_path = run_dir / "epoch_visuals" / tag / "summary.json"
        if not summary_path.exists():
            continue
        summary = read_json(summary_path)
        metrics = dict(summary.get("val_metrics", {}))
        values = [
            tag,
            int(summary.get("epoch", 0)),
            float(metrics.get("loss", 0.0)),
            pct(float(metrics.get("iou_sella", 0.0))),
            pct(float(metrics.get("iou_clival_recess", 0.0))),
            pct(float(metrics.get("mean_fg_iou", 0.0))),
            pct(float(metrics.get("precision_sella", 0.0))),
            pct(float(metrics.get("precision_clival_recess", 0.0))),
            pct(float(metrics.get("mean_fg_precision", 0.0))),
            str(summary_path.parent),
        ]
        for col_idx, value in enumerate(values, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            set_cell_style(cell, bold=(tag == "best_epoch"), fill=green_fill, align="left" if col_idx == 10 else "center")
        row_idx += 1

    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["B"].width = 10
    ws.column_dimensions["C"].width = 10
    ws.column_dimensions["D"].width = 14
    ws.column_dimensions["E"].width = 14
    ws.column_dimensions["F"].width = 14
    ws.column_dimensions["G"].width = 18
    ws.column_dimensions["H"].width = 18
    ws.column_dimensions["I"].width = 18
    ws.column_dimensions["J"].width = 80


def build_workbook(run_dir: Path, payload: dict[str, Any], config: dict[str, Any], xlsx_path: Path) -> None:
    wb = Workbook()
    build_summary_sheet(wb, run_name=run_dir.name, payload=payload)
    build_top5_sheet(wb, top5=payload["top5"])
    build_config_sheet(wb, config=config, run_dir=run_dir)
    build_visuals_sheet(wb, run_dir=run_dir)
    wb.save(xlsx_path)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    rows = read_epoch_rows(run_dir)
    payload = compute_report_payload(rows)
    config = read_json(run_dir / "config.json")

    for tag_dir in sorted((run_dir / "epoch_visuals").glob("*_epoch")):
        annotate_visual_folder(tag_dir)

    xlsx_path = run_dir / str(args.xlsx_name)
    build_workbook(run_dir=run_dir, payload=payload, config=config, xlsx_path=xlsx_path)
    print(f"Report written to: {xlsx_path}")


if __name__ == "__main__":
    main()
