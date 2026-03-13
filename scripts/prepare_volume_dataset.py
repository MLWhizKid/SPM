from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.volume_io import VOLUME_EXTENSIONS, is_volume_file, volume_stem
from utils.volume_path_resolver import Layout


def _clean_item(text: str) -> str:
    value = str(text).strip().strip('"').strip("'")
    if "," in value and not any(value.lower().endswith(ext) for ext in VOLUME_EXTENSIONS):
        value = value.split(",")[0].strip()
    value = value.replace("\\", "/")
    return value.split("/")[-1]


def _read_list_file(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() == ".txt":
        items = []
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line:
                items.append(_clean_item(line))
        return items

    if path.suffix.lower() == ".csv":
        rows = []
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as file_obj:
            reader = csv.reader(file_obj)
            for row in reader:
                if row:
                    rows.append([str(cell).strip() for cell in row])
        if not rows:
            return []

        header = None
        start_idx = 0
        first = rows[0]
        first_has_filelike = any(any(str(cell).lower().endswith(ext) for ext in VOLUME_EXTENSIONS) for cell in first)
        if (not first_has_filelike) and any(re.search(r"[A-Za-z_]", cell) for cell in first):
            header = [cell.lower() for cell in first]
            start_idx = 1

        col_idx = 0
        if header is not None:
            for idx, name in enumerate(header):
                if any(key in name for key in ["image", "img", "file", "filename", "name", "path", "case"]):
                    col_idx = idx
                    break

        items = []
        for row in rows[start_idx:]:
            if len(row) <= col_idx:
                continue
            value = _clean_item(row[col_idx])
            if value and value.lower() not in {"nan", "none"}:
                items.append(value)
        return items

    if path.suffix.lower() == ".xlsx":
        try:
            from openpyxl import load_workbook
        except Exception as exc:
            raise ImportError("Reading .xlsx split files requires openpyxl. Install it with: pip install openpyxl") from exc

        workbook = load_workbook(filename=path, read_only=True, data_only=True)
        sheet = workbook[workbook.sheetnames[0]]
        rows = [[("" if cell is None else str(cell).strip()) for cell in row] for row in sheet.iter_rows(values_only=True)]
        workbook.close()
        if not rows:
            return []

        header = None
        start_idx = 0
        first = rows[0]
        first_has_filelike = any(any(str(cell).lower().endswith(ext) for ext in VOLUME_EXTENSIONS) for cell in first if cell)
        if (not first_has_filelike) and any(re.search(r"[A-Za-z_]", cell) for cell in first if cell):
            header = [cell.lower() for cell in first]
            start_idx = 1

        col_idx = 0
        if header is not None:
            for idx, name in enumerate(header):
                if any(key in name for key in ["image", "img", "file", "filename", "name", "path", "case"]):
                    col_idx = idx
                    break

        items = []
        for row in rows[start_idx:]:
            if len(row) <= col_idx:
                continue
            value = _clean_item(row[col_idx])
            if value and value.lower() not in {"nan", "none"}:
                items.append(value)
        return items

    raise ValueError(f"Unsupported split list type: {path}")


def _resolve_file(root: Path, item: str) -> Path:
    item = _clean_item(item)
    path = Path(item)
    if path.suffix:
        direct = root / path.name
        if direct.exists():
            return direct

    stem = volume_stem(path)
    for candidate in sorted(root.iterdir()):
        if is_volume_file(candidate) and volume_stem(candidate) == stem:
            return candidate
    raise FileNotFoundError(f"Cannot resolve file for '{item}' under {root}")


def _auto_pick_list(fold_dir: Path, kind: str) -> Path:
    candidates = []
    for suffix in ("*.txt", "*.csv", "*.xlsx"):
        candidates.extend(fold_dir.rglob(suffix))

    def is_kind(path: Path) -> bool:
        text = path.as_posix().lower()
        if "test" in text:
            return False
        if kind == "train":
            return ("train" in text) and ("val" not in text) and ("valid" not in text)
        return ("val" in text) or ("valid" in text)

    filtered = [path for path in candidates if is_kind(path)]
    if not filtered:
        raise FileNotFoundError(
            f"Cannot auto-detect {kind} list under {fold_dir}. "
            f"Please pass --train_list/--val_list explicitly."
        )
    return sorted(filtered, key=lambda path: (len(path.parts), path.name.lower()))[0]


def _copy_with_new_id(src: Path, dst_dir: Path, new_id: str) -> Path:
    suffix = src.name[len(volume_stem(src)) :]
    dst = dst_dir / f"{new_id}{suffix}"
    shutil.copy2(src, dst)
    return dst


def prepare(
    splits_dir: Path,
    images_dir: Path,
    labels_dir: Path,
    dst: Path,
    fold: int,
    train_list: Path | None,
    val_list: Path | None,
    layout: Layout,
    max_samples: int,
) -> None:
    fold_dir = splits_dir / f"fold{fold}"
    if not fold_dir.exists():
        raise FileNotFoundError(f"Fold dir not found: {fold_dir}")

    train_list = train_list or _auto_pick_list(fold_dir, "train")
    val_list = val_list or _auto_pick_list(fold_dir, "val")

    train_items = _read_list_file(train_list)
    val_items = _read_list_file(val_list)
    if max_samples > 0:
        train_items = train_items[:max_samples]
        val_items = val_items[:max_samples]

    out_train_images = dst / layout.train_name / layout.image_dir
    out_train_labels = dst / layout.train_name / layout.label_dir
    out_val_images = dst / layout.val_name / layout.image_dir
    out_val_labels = dst / layout.val_name / layout.label_dir
    for directory in (out_train_images, out_train_labels, out_val_images, out_val_labels):
        directory.mkdir(parents=True, exist_ok=True)

    mapping_rows = []

    def copy_split(split_name: str, items: list[str], out_images: Path, out_labels: Path) -> tuple[int, int]:
        copied = 0
        skipped = 0
        for index, item in enumerate(items, start=1):
            original_id = volume_stem(Path(_clean_item(item)))
            try:
                src_image = _resolve_file(images_dir, item)
                src_label = _resolve_file(labels_dir, original_id)
            except Exception:
                skipped += 1
                continue

            new_id = f"case{index:06d}"
            dst_image = _copy_with_new_id(src_image, out_images, new_id)
            dst_label = _copy_with_new_id(src_label, out_labels, new_id)
            copied += 1
            mapping_rows.append([new_id, split_name, str(dst_image), str(dst_label), str(src_image), str(src_label), original_id])
        return copied, skipped

    train_copied, train_skipped = copy_split("train", train_items, out_train_images, out_train_labels)
    val_copied, val_skipped = copy_split("val", val_items, out_val_images, out_val_labels)

    mapping_path = dst / "mapping.csv"
    with mapping_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.writer(file_obj)
        writer.writerow(
            ["new_id", "split", "dst_image_path", "dst_label_path", "src_image_path", "src_label_path", "original_id"]
        )
        writer.writerows(mapping_rows)

    print("=== Prepare Volume Dataset Summary ===")
    print(f"Source splits: {splits_dir}")
    print(f"Fold dir: {fold_dir}")
    print(f"Train list: {train_list}")
    print(f"Val list: {val_list}")
    print(f"Images dir: {images_dir}")
    print(f"Labels dir: {labels_dir}")
    print(f"Destination: {dst}")
    print(f"Copied train: {train_copied}, skipped train: {train_skipped}")
    print(f"Copied val: {val_copied}, skipped val: {val_skipped}")
    print(f"Mapping file: {mapping_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare a custom 3D dataset into SPGNet-style train/val layout")
    parser.add_argument("--splits_dir", type=str, required=True)
    parser.add_argument("--images_dir", type=str, required=True)
    parser.add_argument("--labels_dir", type=str, required=True)
    parser.add_argument("--dst", type=str, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--train_list", type=str, default="")
    parser.add_argument("--val_list", type=str, default="")
    parser.add_argument("--train_name", type=str, default="train")
    parser.add_argument("--val_name", type=str, default="val")
    parser.add_argument("--image_dir", type=str, default="images")
    parser.add_argument("--label_dir", type=str, default="labels")
    parser.add_argument("--max_samples", type=int, default=0)
    args = parser.parse_args()

    layout = Layout(
        train_name=args.train_name,
        val_name=args.val_name,
        image_dir=args.image_dir,
        label_dir=args.label_dir,
    )
    prepare(
        splits_dir=Path(args.splits_dir),
        images_dir=Path(args.images_dir),
        labels_dir=Path(args.labels_dir),
        dst=Path(args.dst),
        fold=int(args.fold),
        train_list=Path(args.train_list) if args.train_list else None,
        val_list=Path(args.val_list) if args.val_list else None,
        layout=layout,
        max_samples=int(args.max_samples),
    )


if __name__ == "__main__":
    main()
