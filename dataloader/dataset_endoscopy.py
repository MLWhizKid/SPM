from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from openpyxl import load_workbook
from torch.utils.data import Dataset


IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def _read_image_names_from_xlsx(path: Path) -> list[str]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    worksheet = workbook[workbook.sheetnames[0]]
    rows = list(worksheet.iter_rows(values_only=True))
    workbook.close()
    if not rows:
        return []

    header = [("" if cell is None else str(cell).strip().lower()) for cell in rows[0]]
    image_col = 1
    for idx, name in enumerate(header):
        if "image" in name:
            image_col = idx
            break

    items: list[str] = []
    for row in rows[1:]:
        if row is None or len(row) <= image_col:
            continue
        cell = row[image_col]
        if cell is None:
            continue
        value = str(cell).strip()
        if value:
            items.append(value)
    return items


def _find_split_file(data_root: Path, fold: int, split: str) -> Path:
    split_root = Path(data_root) / "data_splitting" / f"fold{int(fold)}"
    if not split_root.exists():
        raise FileNotFoundError(f"Missing split root: {split_root}")
    matches = sorted(split_root.glob(f"*_{split}_fold{int(fold)}.xlsx"))
    if not matches:
        raise FileNotFoundError(f"Could not find {split} split xlsx under {split_root}")
    return matches[0]


def _parse_case_name(name: str) -> tuple[str, int]:
    stem = Path(name).stem
    parts = stem.split("_")
    prefix = parts[0]
    frame_idx = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    return prefix, frame_idx


def _build_fov_mask(image_rgb: np.ndarray, threshold: int = 5) -> np.ndarray:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    binary = (gray > int(threshold)).astype(np.uint8)
    if binary.max() == 0:
        return np.ones_like(binary, dtype=np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary.astype(np.uint8)

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_idx = 1 + int(np.argmax(areas))
    fov = (labels == largest_idx).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    fov = cv2.morphologyEx(fov, cv2.MORPH_CLOSE, kernel)
    return fov.astype(np.uint8)


def _remap_mask(mask: np.ndarray, label_map: dict[int, int]) -> np.ndarray:
    remapped = np.zeros_like(mask, dtype=np.uint8)
    for src, dst in label_map.items():
        remapped[mask == int(src)] = int(dst)
    return remapped


def _resize_with_letterbox(
    image: np.ndarray,
    mask: np.ndarray,
    valid_mask: np.ndarray,
    out_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    out_h, out_w = int(out_size[0]), int(out_size[1])
    height, width = image.shape[:2]
    scale = min(out_w / max(width, 1), out_h / max(height, 1))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))

    image_resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    mask_resized = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    valid_resized = cv2.resize(valid_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    pad_left = (out_w - new_w) // 2
    pad_right = out_w - new_w - pad_left
    pad_top = (out_h - new_h) // 2
    pad_bottom = out_h - new_h - pad_top

    image_padded = cv2.copyMakeBorder(
        image_resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=0,
    )
    mask_padded = cv2.copyMakeBorder(
        mask_resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=0,
    )
    valid_padded = cv2.copyMakeBorder(
        valid_resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=0,
    )
    return image_padded, mask_padded, valid_padded


def _apply_photometric_jitter(image: np.ndarray, context_frames: int) -> np.ndarray:
    image = image.astype(np.float32) / 255.0
    contrast = 1.0 + random.uniform(-0.15, 0.15)
    brightness = random.uniform(-0.08, 0.08)
    saturation = 1.0 + random.uniform(-0.15, 0.15)
    image = np.clip(image * contrast + brightness, 0.0, 1.0)

    frames = []
    for frame_idx in range(context_frames):
        frame = image[:, :, frame_idx * 3 : (frame_idx + 1) * 3]
        hsv = cv2.cvtColor((frame * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0.0, 255.0)
        frame = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
        frames.append(frame)
    image = np.concatenate(frames, axis=2)

    if random.random() < 0.2:
        sigma = random.uniform(0.3, 1.2)
        blurred = []
        for frame_idx in range(context_frames):
            frame = image[:, :, frame_idx * 3 : (frame_idx + 1) * 3]
            blurred.append(cv2.GaussianBlur(frame, (0, 0), sigmaX=sigma))
        image = np.concatenate(blurred, axis=2)

    return np.clip(image, 0.0, 1.0)


def _apply_geometric_aug(
    image: np.ndarray,
    mask: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if random.random() < 0.5:
        image = np.flip(image, axis=1)
        mask = np.flip(mask, axis=1)
        valid_mask = np.flip(valid_mask, axis=1)

    angle = random.uniform(-12.0, 12.0)
    scale = random.uniform(0.95, 1.05)
    center = (image.shape[1] / 2.0, image.shape[0] / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    image = cv2.warpAffine(
        image,
        matrix,
        (image.shape[1], image.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    mask = cv2.warpAffine(
        mask,
        matrix,
        (mask.shape[1], mask.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid_mask = cv2.warpAffine(
        valid_mask,
        matrix,
        (valid_mask.shape[1], valid_mask.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return image, mask, valid_mask


class EndoscopyFoldDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        fold: int,
        split: str,
        out_size: tuple[int, int] = (384, 640),
        temporal_context: int = 1,
        context_source: str = "labeled",
        context_fps_dir_name: str = "Extracted_video_frames_5FPS",
        context_edge_mode: str = "pad",
        label_map: dict[int, int] | None = None,
        ignore_outside_fov: bool = True,
        ignore_index: int = 255,
        fov_threshold: int = 5,
        augment: bool = False,
    ):
        self.data_root = Path(data_root)
        self.fold = int(fold)
        self.split = str(split).strip().lower()
        self.out_size = (int(out_size[0]), int(out_size[1]))
        self.temporal_context = int(temporal_context)
        self.context_source = str(context_source).strip().lower()
        self.context_fps_dir_name = str(context_fps_dir_name).strip()
        self.context_edge_mode = str(context_edge_mode).strip().lower()
        self.label_map = dict(label_map or {0: 0, 120: 1, 240: 2})
        self.ignore_outside_fov = bool(ignore_outside_fov)
        self.ignore_index = int(ignore_index)
        self.fov_threshold = int(fov_threshold)
        self.augment = bool(augment)

        if self.temporal_context < 1 or self.temporal_context % 2 == 0:
            raise ValueError("temporal_context must be an odd integer >= 1")
        if self.context_source not in {"labeled", "5fps"}:
            raise ValueError("context_source must be one of: labeled, 5fps")
        if self.context_edge_mode not in {"pad", "strict"}:
            raise ValueError("context_edge_mode must be one of: pad, strict")

        self.image_root = self.data_root / "images" / "labeled_images"
        self.mask_root = self.data_root / "masks_sella_clival_recess"
        self.context_image_root = (
            self.image_root if self.context_source == "labeled" else self.data_root / self.context_fps_dir_name
        )
        self.split_file = _find_split_file(self.data_root, self.fold, self.split)
        self.samples = self._build_samples()
        self.context_map = self._build_context_map()
        self.samples = [sample for sample in self.samples if sample["case_name"] in self.context_map]
        self.num_classes = max(self.label_map.values()) + 1
        self.in_channels = 3 * self.temporal_context

    def _build_samples(self) -> list[dict]:
        image_names = _read_image_names_from_xlsx(self.split_file)
        samples = []
        for image_name in image_names:
            image_path = self.image_root / image_name
            mask_path = self.mask_root / image_name
            if not image_path.exists():
                raise FileNotFoundError(f"Missing image file: {image_path}")
            if not mask_path.exists():
                raise FileNotFoundError(f"Missing mask file: {mask_path}")
            prefix, frame_idx = _parse_case_name(image_name)
            samples.append(
                {
                    "case_name": image_name,
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "prefix": prefix,
                    "frame_idx": frame_idx,
                }
            )
        return samples

    def _build_context_map(self) -> dict[str, list[Path]]:
        if self.context_source == "5fps":
            return self._build_dense_context_map()

        return self._build_labeled_context_map()

    def _build_labeled_context_map(self) -> dict[str, list[Path]]:
        groups: dict[str, list[dict]] = defaultdict(list)
        for sample in self.samples:
            groups[sample["prefix"]].append(sample)
        for group in groups.values():
            group.sort(key=lambda item: item["frame_idx"])

        context_map: dict[str, list[Path]] = {}
        half = self.temporal_context // 2
        for group in groups.values():
            for index, sample in enumerate(group):
                ctx = []
                for offset in range(-half, half + 1):
                    ctx_index = min(max(index + offset, 0), len(group) - 1)
                    ctx.append(group[ctx_index]["image_path"])
                context_map[sample["case_name"]] = ctx
        return context_map

    def _build_dense_context_map(self) -> dict[str, list[Path]]:
        dense_groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
        for image_path in sorted(self.context_image_root.glob("*.png")):
            prefix, frame_idx = _parse_case_name(image_path.name)
            dense_groups[prefix].append((frame_idx, image_path))
        for group in dense_groups.values():
            group.sort(key=lambda item: item[0])

        dense_index_map: dict[str, dict[int, int]] = {}
        for prefix, group in dense_groups.items():
            dense_index_map[prefix] = {frame_idx: idx for idx, (frame_idx, _) in enumerate(group)}

        context_map: dict[str, list[Path]] = {}
        half = self.temporal_context // 2
        for sample in self.samples:
            prefix = sample["prefix"]
            frame_idx = sample["frame_idx"]
            if prefix not in dense_groups or frame_idx not in dense_index_map[prefix]:
                continue

            group = dense_groups[prefix]
            center_index = dense_index_map[prefix][frame_idx]
            if self.context_edge_mode == "strict":
                if center_index - half < 0 or center_index + half >= len(group):
                    continue

            ctx: list[Path] = []
            for offset in range(-half, half + 1):
                ctx_index = center_index + offset
                if self.context_edge_mode == "pad":
                    ctx_index = min(max(ctx_index, 0), len(group) - 1)
                elif ctx_index < 0 or ctx_index >= len(group):
                    ctx = []
                    break
                ctx.append(group[ctx_index][1])
            if ctx:
                context_map[sample["case_name"]] = ctx

        return context_map

    def __len__(self) -> int:
        return len(self.samples)

    def _load_context_image(self, paths: list[Path]) -> np.ndarray:
        frames = []
        for path in paths:
            image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise FileNotFoundError(f"Failed to read image: {path}")
            frames.append(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        return np.concatenate(frames, axis=2)

    def _load_center_rgb(self, path: Path) -> np.ndarray:
        image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Failed to read image: {path}")
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    def _load_mask(self, path: Path) -> np.ndarray:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Failed to read mask: {path}")
        return mask

    def _normalize_stack(self, image: np.ndarray) -> np.ndarray:
        image = image.astype(np.float32)
        if image.max() > 1.0:
            image = image / 255.0
        frames = []
        for frame_idx in range(self.temporal_context):
            frame = image[:, :, frame_idx * 3 : (frame_idx + 1) * 3]
            frame = (frame - IMAGENET_MEAN) / IMAGENET_STD
            frames.append(frame)
        image = np.concatenate(frames, axis=2)
        return image

    def estimate_class_weights(self, max_samples: int = 0) -> list[float]:
        counts = np.zeros(self.num_classes, dtype=np.float64)
        sample_limit = len(self.samples) if int(max_samples) <= 0 else min(len(self.samples), int(max_samples))
        for sample in self.samples[:sample_limit]:
            center_rgb = self._load_center_rgb(sample["image_path"])
            mask = _remap_mask(self._load_mask(sample["mask_path"]), self.label_map)
            if self.ignore_outside_fov:
                valid_mask = _build_fov_mask(center_rgb, threshold=self.fov_threshold)
                mask = mask[valid_mask > 0]
            values, nums = np.unique(mask, return_counts=True)
            for value, count in zip(values.tolist(), nums.tolist()):
                if 0 <= int(value) < self.num_classes:
                    counts[int(value)] += float(count)

        counts = np.maximum(counts, 1.0)
        freqs = counts / counts.sum()
        median_freq = np.median(freqs[freqs > 0])
        weights = median_freq / freqs
        weights = np.clip(weights, 0.1, 10.0)
        return [float(weight) for weight in weights.tolist()]

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        context_paths = self.context_map[sample["case_name"]]
        image = self._load_context_image(context_paths)
        center_rgb = self._load_center_rgb(sample["image_path"])
        mask = _remap_mask(self._load_mask(sample["mask_path"]), self.label_map)
        valid_mask = _build_fov_mask(center_rgb, threshold=self.fov_threshold)

        image, mask, valid_mask = _resize_with_letterbox(image, mask, valid_mask, self.out_size)
        if self.augment:
            image, mask, valid_mask = _apply_geometric_aug(image, mask, valid_mask)
            image = _apply_photometric_jitter(image, context_frames=self.temporal_context)
        else:
            image = image.astype(np.float32) / 255.0

        image = self._normalize_stack(image)
        mask = mask.astype(np.int64, copy=False)
        valid_mask = (valid_mask > 0).astype(np.uint8, copy=False)

        if self.ignore_outside_fov:
            mask = mask.copy()
            mask[valid_mask == 0] = self.ignore_index

        return {
            "case_name": sample["case_name"],
            "image": torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float(),
            "label": torch.from_numpy(np.ascontiguousarray(mask)).long(),
            "valid_mask": torch.from_numpy(np.ascontiguousarray(valid_mask)).bool(),
        }
