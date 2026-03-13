from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk


VOLUME_EXTENSIONS = (
    ".nii.gz",
    ".nii",
    ".mha",
    ".mhd",
    ".nrrd",
    ".npy",
    ".npz",
)


def volume_stem(path: Path) -> str:
    name = path.name
    lower_name = name.lower()
    for ext in VOLUME_EXTENSIONS:
        if lower_name.endswith(ext):
            return name[: -len(ext)]
    return path.stem


def is_volume_file(path: Path) -> bool:
    if not path.is_file():
        return False
    return path.name.lower().endswith(VOLUME_EXTENSIONS)


def _choose_np_key(np_obj, candidates: tuple[str, ...]) -> str:
    keys = list(np_obj.keys())
    lowered = {key.lower(): key for key in keys}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    if len(keys) == 1:
        return keys[0]
    return sorted(keys)[0]


def _load_numpy_array(path: Path, candidates: tuple[str, ...]) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)

    np_obj = np.load(path, allow_pickle=False)
    try:
        key = _choose_np_key(np_obj, candidates)
        return np.asarray(np_obj[key])
    finally:
        np_obj.close()


def load_image_array(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lower_name = path.name.lower()
    if lower_name.endswith(".npy") or lower_name.endswith(".npz"):
        arr = _load_numpy_array(path, ("image", "img", "volume", "data")).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        elif arr.ndim != 4:
            raise ValueError(f"Expected 3D or 4D image array, got shape {arr.shape} from {path}")
        origin = np.zeros(3, dtype=np.float32)
        spacing = np.ones(3, dtype=np.float32)
        return arr.astype(np.float32), origin, spacing

    image = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(image).astype(np.float32)
    components = int(image.GetNumberOfComponentsPerPixel())
    if components > 1:
        if arr.ndim != 4:
            raise ValueError(f"Vector image should be 4D after loading, got shape {arr.shape} from {path}")
        arr = np.moveaxis(arr, -1, 0)
    elif arr.ndim == 3:
        arr = arr[None, ...]
    elif arr.ndim != 4:
        raise ValueError(f"Expected 3D or 4D image array, got shape {arr.shape} from {path}")

    origin = np.asarray(image.GetOrigin(), dtype=np.float32)
    spacing = np.asarray(image.GetSpacing(), dtype=np.float32)
    return arr.astype(np.float32), origin, spacing


def load_label_array(path: Path) -> np.ndarray:
    lower_name = path.name.lower()
    if lower_name.endswith(".npy") or lower_name.endswith(".npz"):
        arr = _load_numpy_array(path, ("label", "mask", "seg", "target", "data"))
    else:
        image = sitk.ReadImage(str(path))
        arr = sitk.GetArrayFromImage(image)

    arr = np.asarray(arr)
    if arr.ndim == 4:
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[-1] == 1:
            arr = arr[..., 0]
        else:
            raise ValueError(f"Label volume must be scalar, got shape {arr.shape} from {path}")
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D label array, got shape {arr.shape} from {path}")
    return np.rint(arr).astype(np.int64)
