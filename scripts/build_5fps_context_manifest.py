from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a manifest that maps each labeled frame to usable 5FPS "
            "neighboring context frames."
        )
    )
    parser.add_argument(
        "--data_root",
        type=Path,
        default=Path(r"E:\Dataset\haoming_data_sharing"),
        help="Dataset root containing labeled images, masks, and 5FPS frames.",
    )
    parser.add_argument(
        "--fps_dir_name",
        type=str,
        default="Extracted_video_frames_5FPS",
        help="Directory name under data_root containing the dense 5FPS frames.",
    )
    parser.add_argument(
        "--labeled_dir_name",
        type=str,
        default=r"images\labeled_images",
        help="Directory name under data_root containing supervised center frames.",
    )
    parser.add_argument(
        "--mask_dir_name",
        type=str,
        default="masks_sella_clival_recess",
        help="Directory name under data_root containing masks for labeled frames.",
    )
    parser.add_argument(
        "--out_prefix",
        type=Path,
        default=Path(r"E:\SPM\reports\fivefps_context_manifest"),
        help="Output path prefix without extension.",
    )
    return parser.parse_args()


def parse_case_name(name: str) -> tuple[str, int]:
    stem = Path(name).stem
    prefix, frame_idx = stem.split("_", 1)
    return prefix, int(frame_idx)


def png_names(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.glob("*.png"))


def format_name(prefix: str, frame_idx: int | None) -> str:
    if frame_idx is None:
        return ""
    return f"{prefix}_{int(frame_idx):07d}.png"


def gap(center: int, neighbor: int | None) -> int | str:
    if neighbor is None:
        return ""
    return int(neighbor - center)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def build_rows(
    labeled_names: list[str],
    mask_names: set[str],
    fps_by_prefix: dict[str, list[int]],
    fps_name_set: set[str],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    summary_counter = Counter()

    for case_name in labeled_names:
        prefix, center_frame = parse_case_name(case_name)
        sequence = fps_by_prefix.get(prefix, [])
        row: dict[str, object] = {
            "case_name": case_name,
            "prefix": prefix,
            "center_frame": center_frame,
            "center_in_5fps": case_name in fps_name_set,
            "mask_exists": case_name in mask_names,
            "sequence_length": len(sequence),
            "sequence_index_0based": "",
            "available_past_frames": "",
            "available_future_frames": "",
            "prev_1": "",
            "next_1": "",
            "prev_2": "",
            "next_2": "",
            "gap_prev_1": "",
            "gap_next_1": "",
            "gap_prev_2": "",
            "gap_next_2": "",
            "ctx3_pad_left": "",
            "ctx3_pad_right": "",
            "ctx3_pad_total": "",
            "ctx5_pad_left": "",
            "ctx5_pad_right": "",
            "ctx5_pad_total": "",
            "has_ctx3_sequence": False,
            "has_ctx5_sequence": False,
            "has_exact_pm5": False,
            "has_exact_pm10": False,
            "status": "center_missing_in_5fps",
        }

        if center_frame not in sequence:
            rows.append(row)
            summary_counter["center_missing_in_5fps"] += 1
            continue

        center_index = sequence.index(center_frame)
        available_past_frames = center_index
        available_future_frames = len(sequence) - 1 - center_index
        prev_1 = sequence[center_index - 1] if center_index - 1 >= 0 else None
        next_1 = sequence[center_index + 1] if center_index + 1 < len(sequence) else None
        prev_2 = sequence[center_index - 2] if center_index - 2 >= 0 else None
        next_2 = sequence[center_index + 2] if center_index + 2 < len(sequence) else None

        ctx3_pad_left = max(0, 1 - available_past_frames)
        ctx3_pad_right = max(0, 1 - available_future_frames)
        ctx5_pad_left = max(0, 2 - available_past_frames)
        ctx5_pad_right = max(0, 2 - available_future_frames)
        has_ctx3_sequence = ctx3_pad_left == 0 and ctx3_pad_right == 0
        has_ctx5_sequence = ctx5_pad_left == 0 and ctx5_pad_right == 0
        has_exact_pm5 = (
            format_name(prefix, center_frame - 5) in fps_name_set
            and format_name(prefix, center_frame + 5) in fps_name_set
        )
        has_exact_pm10 = (
            format_name(prefix, center_frame - 10) in fps_name_set
            and format_name(prefix, center_frame + 10) in fps_name_set
        )

        if has_ctx5_sequence:
            status = "usable_for_ctx5"
        elif has_ctx3_sequence:
            status = "usable_for_ctx3_only"
        elif next_1 is None:
            status = "sequence_tail_missing_future_context"
        elif prev_1 is None:
            status = "sequence_head_missing_past_context"
        else:
            status = "insufficient_context"

        row.update(
            {
                "sequence_index_0based": center_index,
                "available_past_frames": available_past_frames,
                "available_future_frames": available_future_frames,
                "prev_1": format_name(prefix, prev_1),
                "next_1": format_name(prefix, next_1),
                "prev_2": format_name(prefix, prev_2),
                "next_2": format_name(prefix, next_2),
                "gap_prev_1": gap(center_frame, prev_1),
                "gap_next_1": gap(center_frame, next_1),
                "gap_prev_2": gap(center_frame, prev_2),
                "gap_next_2": gap(center_frame, next_2),
                "ctx3_pad_left": ctx3_pad_left,
                "ctx3_pad_right": ctx3_pad_right,
                "ctx3_pad_total": ctx3_pad_left + ctx3_pad_right,
                "ctx5_pad_left": ctx5_pad_left,
                "ctx5_pad_right": ctx5_pad_right,
                "ctx5_pad_total": ctx5_pad_left + ctx5_pad_right,
                "has_ctx3_sequence": has_ctx3_sequence,
                "has_ctx5_sequence": has_ctx5_sequence,
                "has_exact_pm5": has_exact_pm5,
                "has_exact_pm10": has_exact_pm10,
                "status": status,
            }
        )
        rows.append(row)
        summary_counter[status] += 1

    summary = {
        "total_labeled_frames": len(labeled_names),
        "total_frames_with_masks": len(mask_names),
        "usable_for_ctx3_sequence": int(sum(bool(row["has_ctx3_sequence"]) for row in rows)),
        "usable_for_ctx5_sequence": int(sum(bool(row["has_ctx5_sequence"]) for row in rows)),
        "usable_for_exact_pm5": int(sum(bool(row["has_exact_pm5"]) for row in rows)),
        "usable_for_exact_pm10": int(sum(bool(row["has_exact_pm10"]) for row in rows)),
        "status_counts": dict(summary_counter),
    }
    return rows, summary


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    ensure_parent(path)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, summary: dict[str, object], rows: list[dict[str, object]]) -> None:
    ensure_parent(path)
    payload = {
        "summary": summary,
        "examples": {
            "ctx5_first_10": [row["case_name"] for row in rows if row["has_ctx5_sequence"]][:10],
            "ctx3_only_first_10": [
                row["case_name"]
                for row in rows
                if row["has_ctx3_sequence"] and not row["has_ctx5_sequence"]
            ][:10],
            "unusable_first_10": [row["case_name"] for row in rows if not row["has_ctx3_sequence"]][:10],
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_xlsx(path: Path, summary: dict[str, object], rows: list[dict[str, object]]) -> None:
    ensure_parent(path)
    workbook = Workbook()
    summary_sheet = workbook.active
    summary_sheet.title = "summary"
    summary_sheet.append(["metric", "value"])
    for key, value in summary.items():
        if isinstance(value, dict):
            continue
        summary_sheet.append([key, value])
    for key, value in summary.get("status_counts", {}).items():
        summary_sheet.append([f"status::{key}", value])

    if rows:
        matched_rows = [row for row in rows if bool(row["has_ctx5_sequence"])]
        padded_rows = [row for row in rows if not bool(row["has_ctx5_sequence"])]
        _write_rows_sheet(workbook, "ctx5_ready", matched_rows)
        _write_rows_sheet(workbook, "ctx5_need_padding", padded_rows)
        _write_rows_sheet(workbook, "all_frames", rows)

    workbook.save(path)


def _write_rows_sheet(workbook: Workbook, title: str, rows: list[dict[str, object]]) -> None:
    sheet = workbook.create_sheet(title)
    if not rows:
        return

    headers = list(rows[0].keys())
    sheet.append(headers)
    for row in rows:
        sheet.append([row.get(header, "") for header in headers])

    header_fill = PatternFill(fill_type="solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    green_fill = PatternFill(fill_type="solid", fgColor="E2F0D9")
    yellow_fill = PatternFill(fill_type="solid", fgColor="FFF2CC")
    red_fill = PatternFill(fill_type="solid", fgColor="FCE4D6")

    for cell in sheet[1]:
        cell.fill = header_fill
        cell.font = header_font

    status_col = headers.index("status") + 1
    ctx5_total_col = headers.index("ctx5_pad_total") + 1

    for row_idx in range(2, sheet.max_row + 1):
        status = str(sheet.cell(row=row_idx, column=status_col).value)
        pad_total = int(sheet.cell(row=row_idx, column=ctx5_total_col).value or 0)

        if pad_total == 0:
            fill = green_fill
        elif pad_total <= 2:
            fill = yellow_fill
        else:
            fill = red_fill

        for col_idx in range(1, sheet.max_column + 1):
            sheet.cell(row=row_idx, column=col_idx).fill = fill

        if status == "center_missing_in_5fps":
            for col_idx in range(1, sheet.max_column + 1):
                sheet.cell(row=row_idx, column=col_idx).fill = red_fill

    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions

    for col_idx, header in enumerate(headers, start=1):
        width = max(len(str(header)) + 2, 14)
        if header in {"case_name", "prev_1", "next_1", "prev_2", "next_2", "status"}:
            width = max(width, 28)
        sheet.column_dimensions[sheet.cell(row=1, column=col_idx).column_letter].width = width


def main() -> int:
    args = parse_args()
    data_root = args.data_root
    fps_dir = data_root / args.fps_dir_name
    labeled_dir = data_root / args.labeled_dir_name
    mask_dir = data_root / args.mask_dir_name

    fps_names = png_names(fps_dir)
    labeled_names = png_names(labeled_dir)
    mask_names = set(png_names(mask_dir))

    fps_by_prefix: dict[str, list[int]] = defaultdict(list)
    for name in fps_names:
        prefix, frame_idx = parse_case_name(name)
        fps_by_prefix[prefix].append(frame_idx)
    for prefix in fps_by_prefix:
        fps_by_prefix[prefix].sort()

    rows, summary = build_rows(
        labeled_names=labeled_names,
        mask_names=mask_names,
        fps_by_prefix=fps_by_prefix,
        fps_name_set=set(fps_names),
    )

    out_prefix = args.out_prefix
    write_csv(out_prefix.with_suffix(".csv"), rows)
    write_json(out_prefix.with_suffix(".json"), summary, rows)
    write_xlsx(out_prefix.with_suffix(".xlsx"), summary, rows)

    print(json.dumps(summary, indent=2))
    print(f"Wrote: {out_prefix.with_suffix('.csv')}")
    print(f"Wrote: {out_prefix.with_suffix('.json')}")
    print(f"Wrote: {out_prefix.with_suffix('.xlsx')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
