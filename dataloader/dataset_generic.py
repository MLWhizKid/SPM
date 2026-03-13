from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset

from utils.volume_io import is_volume_file, load_image_array, load_label_array, volume_stem


def _zscore_normalize(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32, copy=True)
    for channel_idx in range(image.shape[0]):
        channel = image[channel_idx]
        foreground = channel[np.abs(channel) > 1e-8]
        reference = foreground if foreground.size > 0 else channel.reshape(-1)
        mean = float(reference.mean())
        std = float(reference.std())
        if std < 1e-6:
            std = 1.0
        image[channel_idx] = (channel - mean) / std
    return image


def _random_flip(image: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    for axis in range(3):
        if random.random() > 0.5:
            image = np.flip(image, axis=axis + 1)
            label = np.flip(label, axis=axis)
    return np.ascontiguousarray(image), np.ascontiguousarray(label)


def _random_rot90(image: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = np.random.randint(0, 4)
    image_axes = random.choice([(1, 2), (1, 3), (2, 3)])
    label_axes = (image_axes[0] - 1, image_axes[1] - 1)
    image = np.rot90(image, k, axes=image_axes)
    label = np.rot90(label, k, axes=label_axes)
    return np.ascontiguousarray(image), np.ascontiguousarray(label)


def _random_rotate(image: np.ndarray, label: np.ndarray, pad_value: float) -> tuple[np.ndarray, np.ndarray]:
    angle = np.random.randint(-10, 11)
    image_axes = random.choice([(1, 2), (1, 3), (2, 3)])
    label_axes = (image_axes[0] - 1, image_axes[1] - 1)
    image = ndimage.rotate(image, angle, axes=image_axes, reshape=False, order=1, mode="constant", cval=pad_value)
    label = ndimage.rotate(label, angle, axes=label_axes, reshape=False, order=0, mode="constant", cval=0.0)
    return np.ascontiguousarray(image), np.rint(label).astype(np.int64)


def _sample_center(label: np.ndarray, output_size: tuple[int, int, int], training: bool) -> tuple[int, int, int]:
    coords = np.argwhere(label > 0)
    if coords.size == 0:
        shape = np.asarray(label.shape)
        return tuple((shape // 2).tolist())

    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    center = (mins + maxs) // 2
    if not training:
        return tuple(center.tolist())

    bbox_size = np.maximum(maxs - mins + 1, 1)
    jitter = np.maximum(bbox_size // 3, np.asarray(output_size) // 8)
    sampled = []
    for dim_idx, base in enumerate(center.tolist()):
        low = max(0, int(base - jitter[dim_idx]))
        high = min(int(label.shape[dim_idx] - 1), int(base + jitter[dim_idx]))
        sampled.append(random.randint(low, high) if low <= high else int(base))
    return tuple(sampled)


def _crop_bounds(shape: tuple[int, int, int], center: tuple[int, int, int], output_size: tuple[int, int, int]):
    starts = []
    ends = []
    pad_before = []
    pad_after = []
    for dim_size, dim_center, dim_out in zip(shape, center, output_size):
        start = int(dim_center - dim_out // 2)
        end = int(start + dim_out)
        before = max(0, -start)
        after = max(0, end - dim_size)
        start = max(0, start)
        end = min(dim_size, end)
        starts.append(start)
        ends.append(end)
        pad_before.append(before)
        pad_after.append(after)
    return starts, ends, pad_before, pad_after


def _crop_or_pad_image(
    image: np.ndarray,
    center: tuple[int, int, int],
    output_size: tuple[int, int, int],
    pad_value: float,
) -> np.ndarray:
    starts, ends, pad_before, pad_after = _crop_bounds(tuple(image.shape[1:]), center, output_size)
    cropped = image[:, starts[0]:ends[0], starts[1]:ends[1], starts[2]:ends[2]]
    pad_spec = (
        (0, 0),
        (pad_before[0], pad_after[0]),
        (pad_before[1], pad_after[1]),
        (pad_before[2], pad_after[2]),
    )
    if any(before > 0 or after > 0 for before, after in zip(pad_before, pad_after)):
        cropped = np.pad(cropped, pad_spec, mode="constant", constant_values=pad_value)
    return cropped.astype(np.float32, copy=False)


def _crop_or_pad_label(label: np.ndarray, center: tuple[int, int, int], output_size: tuple[int, int, int]) -> np.ndarray:
    starts, ends, pad_before, pad_after = _crop_bounds(tuple(label.shape), center, output_size)
    cropped = label[starts[0]:ends[0], starts[1]:ends[1], starts[2]:ends[2]]
    pad_spec = (
        (pad_before[0], pad_after[0]),
        (pad_before[1], pad_after[1]),
        (pad_before[2], pad_after[2]),
    )
    if any(before > 0 or after > 0 for before, after in zip(pad_before, pad_after)):
        cropped = np.pad(cropped, pad_spec, mode="constant", constant_values=0)
    return cropped.astype(np.int64, copy=False)


def _remap_label(label: np.ndarray, label_map: dict[int, int], sample_id: str) -> np.ndarray:
    if not label_map:
        return label.astype(np.int64, copy=False)

    label = np.rint(label).astype(np.int64, copy=False)
    uniques = np.unique(label)
    unknown = sorted(int(value) for value in uniques.tolist() if int(value) not in label_map)
    if unknown:
        raise ValueError(f"Label has unmapped values for sample {sample_id}: {unknown}, label_map={label_map}")

    remapped = np.zeros_like(label, dtype=np.int64)
    for src, dst in label_map.items():
        remapped[label == int(src)] = int(dst)
    return remapped


class GenericVolumeTransform:
    def __init__(self, output_size: tuple[int, int, int], mode: str):
        self.output_size = tuple(int(value) for value in output_size)
        self.mode = str(mode).strip().lower()

    def __call__(self, sample: dict) -> dict:
        image = _zscore_normalize(sample["image"])
        label = sample["label"].astype(np.int64, copy=False)
        center = _sample_center(label, self.output_size, training=self.mode == "train")
        pad_value = float(np.min(image))
        image = _crop_or_pad_image(image, center=center, output_size=self.output_size, pad_value=pad_value)
        label = _crop_or_pad_label(label, center=center, output_size=self.output_size)

        if self.mode == "train":
            if random.random() > 0.5:
                image, label = _random_flip(image, label)
            if random.random() > 0.5:
                image, label = _random_rot90(image, label)
            if random.random() > 0.5:
                image, label = _random_rotate(image, label, pad_value=pad_value)

        sample["image"] = torch.from_numpy(np.ascontiguousarray(image)).float()
        sample["label"] = torch.from_numpy(np.ascontiguousarray(label)).long()
        return sample


class GenericVolumeDataset(Dataset):
    def __init__(
        self,
        split_root: Path,
        images_dir: Path,
        labels_dir: Path,
        output_size: tuple[int, int, int],
        mode: str,
        label_map: dict[int, int] | None = None,
    ):
        self.split_root = Path(split_root)
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.output_size = tuple(int(value) for value in output_size)
        self.mode = str(mode).strip().lower()
        self.label_map = dict(label_map or {})
        self.transform = GenericVolumeTransform(self.output_size, mode=self.mode)
        self.samples = self._discover_pairs()
        if not self.samples:
            raise FileNotFoundError(
                f"No paired image/label samples found under images={self.images_dir} labels={self.labels_dir}"
            )

        image0, _, _ = load_image_array(self.samples[0]["image_path"])
        self.in_channels = int(image0.shape[0])

    def _discover_pairs(self) -> list[dict]:
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Missing images directory: {self.images_dir}")
        if not self.labels_dir.exists():
            raise FileNotFoundError(f"Missing labels directory: {self.labels_dir}")

        label_by_stem = {
            volume_stem(path): path
            for path in sorted(self.labels_dir.iterdir())
            if is_volume_file(path)
        }

        pairs: list[dict] = []
        missing_labels: list[str] = []
        for image_path in sorted(path for path in self.images_dir.iterdir() if is_volume_file(path)):
            stem = volume_stem(image_path)
            label_path = label_by_stem.get(stem)
            if label_path is None:
                missing_labels.append(stem)
                continue
            pairs.append(
                {
                    "id": stem,
                    "image_path": image_path,
                    "label_path": label_path,
                }
            )

        if missing_labels:
            preview = ", ".join(missing_labels[:10])
            raise FileNotFoundError(
                f"Missing label files for {len(missing_labels)} image(s) under {self.labels_dir}. "
                f"Examples: {preview}"
            )
        return pairs

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        meta = self.samples[idx]
        image, origin, spacing = load_image_array(meta["image_path"])
        label = load_label_array(meta["label_path"])
        label = _remap_label(label, self.label_map, sample_id=meta["id"])

        sample = {
            "image": image,
            "label": label,
            "case_name": meta["id"],
            "origin": origin.astype(np.float32, copy=False),
            "spacing": spacing.astype(np.float32, copy=False),
            "image_path": str(meta["image_path"]),
            "label_path": str(meta["label_path"]),
        }
        return self.transform(sample)
