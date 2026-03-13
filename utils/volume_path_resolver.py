from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Layout:
    train_name: str = "train"
    val_name: str = "val"
    image_dir: str = "images"
    label_dir: str = "labels"


@dataclass(frozen=True)
class ResolvedVolumeDirs:
    split_root: Path
    images_dir: Path
    labels_dir: Path


def _normalize_split(split: str) -> str:
    value = str(split).strip().lower()
    if value in {"train", "tr"}:
        return "train"
    if value in {"val", "valid", "validation"}:
        return "val"
    raise ValueError(f"Unsupported split '{split}', expected train or val")


def detect_root_mode(data_root: Path, layout: Layout = Layout()) -> str:
    root = Path(data_root)
    dataset_root = (root / layout.train_name).exists() and (root / layout.val_name).exists()
    split_root = (root / layout.image_dir).exists() and (root / layout.label_dir).exists()
    if dataset_root:
        return "dataset_root"
    if split_root:
        return "split_root"
    raise FileNotFoundError(
        "Cannot detect root mode. Expected either:\n"
        f"1) dataset-root with '{layout.train_name}/' and '{layout.val_name}/'\n"
        f"2) split-root with '{layout.image_dir}/' and '{layout.label_dir}/'\n"
        f"Got: {root}"
    )


def resolve_split_root(data_root: Path, split: str, layout: Layout = Layout()) -> Path:
    root = Path(data_root)
    split_norm = _normalize_split(split)
    mode = detect_root_mode(root, layout=layout)
    if mode == "dataset_root":
        split_name = layout.train_name if split_norm == "train" else layout.val_name
        split_root = root / split_name
        if not split_root.exists():
            raise FileNotFoundError(f"Missing split directory: {split_root}")
        return split_root
    return root


def resolve_dirs(split_root: Path, layout: Layout = Layout()) -> ResolvedVolumeDirs:
    root = Path(split_root)
    return ResolvedVolumeDirs(
        split_root=root,
        images_dir=root / layout.image_dir,
        labels_dir=root / layout.label_dir,
    )


def print_resolved(data_root: Path, split: str, layout: Layout = Layout()) -> str:
    split_root = resolve_split_root(data_root, split, layout=layout)
    dirs = resolve_dirs(split_root, layout=layout)
    mode = detect_root_mode(data_root, layout=layout)
    return (
        f"[VolumePathResolver] mode={mode} split={split} "
        f"split_root={dirs.split_root} images={dirs.images_dir} labels={dirs.labels_dir}"
    )
