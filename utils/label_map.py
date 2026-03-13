from __future__ import annotations

from pathlib import Path

import numpy as np

from utils.volume_io import is_volume_file, load_label_array


def parse_label_map(text: str) -> dict[int, int]:
    mapping: dict[int, int] = {}
    if not str(text).strip():
        return mapping
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid label_map item '{item}', expected src:dst")
        src_text, dst_text = item.split(":", 1)
        mapping[int(src_text.strip())] = int(dst_text.strip())
    return mapping


def collect_raw_unique(label_dir: Path, sample_n: int = 8) -> list[int]:
    label_paths = sorted(path for path in Path(label_dir).iterdir() if is_volume_file(path))
    if not label_paths:
        raise FileNotFoundError(f"No label files found under {label_dir}")

    values: set[int] = set()
    sample_count = max(1, int(sample_n))
    for path in label_paths[:sample_count]:
        label = load_label_array(path)
        uniques = np.unique(label)
        values.update(int(value) for value in uniques.tolist())
    return sorted(values)


def resolve_label_map(
    label_map_text: str,
    label_dir: Path,
    num_classes: int,
    sample_n: int = 8,
) -> tuple[dict[int, int], list[int]]:
    text = str(label_map_text).strip().lower()
    if text == "auto":
        raw_unique = collect_raw_unique(label_dir, sample_n=sample_n)
        if len(raw_unique) != int(num_classes):
            raise ValueError(
                f"Auto label_map failed: found raw labels {raw_unique} from {label_dir}, "
                f"but num_classes={num_classes}. Please pass --label_map explicitly."
            )
        return {raw: idx for idx, raw in enumerate(raw_unique)}, raw_unique

    mapping = parse_label_map(label_map_text)
    if not mapping:
        raise ValueError("label_map is empty. Use --label_map auto or pass explicit mappings like 0:0,255:1")
    raw_unique = collect_raw_unique(label_dir, sample_n=sample_n)
    return mapping, raw_unique
