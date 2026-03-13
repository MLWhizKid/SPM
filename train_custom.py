from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np

from custom_trainer import run_training
from dataloader.dataset_generic import GenericVolumeDataset
from utils.label_map import resolve_label_map
from utils.volume_path_resolver import Layout, print_resolved, resolve_dirs, resolve_split_root

if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "float"):
    np.float = float


def parse_args():
    parser = argparse.ArgumentParser(description="Train Explicit Shape Priors on a custom 3D dataset")
    parser.add_argument("--data_root", type=str, required=True, help="dataset-root or split-root")
    parser.add_argument("--out_dir", type=str, required=True, help="output directory for checkpoints and logs")
    parser.add_argument("--num_classes", type=int, required=True, help="number of semantic classes including background")
    parser.add_argument("--img_size", type=int, nargs=3, default=[64, 128, 128], metavar=("D", "H", "W"))
    parser.add_argument("--in_channels", type=int, default=0, help="set 0 to infer from the first sample")
    parser.add_argument("--network_mode", type=str, default="isotropic", choices=["isotropic", "anisotropic"])
    parser.add_argument("--vit_name", type=str, default="R50-ViT-B_16")
    parser.add_argument("--vit_patches_size", type=int, default=16)
    parser.add_argument("--n_skip", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "none"])
    parser.add_argument("--ce_lambda", type=float, default=0.5)
    parser.add_argument("--dice_lambda", type=float, default=0.5)
    parser.add_argument("--ce_weights", type=str, default="", help="comma-separated class weights, e.g. 0.2,1,2")
    parser.add_argument("--dice_include_background", type=int, default=0)
    parser.add_argument("--label_map", type=str, default="auto", help="auto or explicit mappings like 0:0,255:1")
    parser.add_argument("--label_auto_samples", type=int, default=8)
    parser.add_argument("--train_name", type=str, default="train")
    parser.add_argument("--val_name", type=str, default="val")
    parser.add_argument("--image_dir", type=str, default="images")
    parser.add_argument("--label_dir", type=str, default="labels")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--deterministic", type=int, default=1)
    parser.add_argument("--n_gpu", type=int, default=1)
    return parser.parse_args()


def parse_float_list(text: str) -> list[float]:
    values = []
    for token in str(text).split(","):
        token = token.strip()
        if token:
            values.append(float(token))
    return values


def _validate_patch_divisibility(img_size: tuple[int, int, int], network_mode: str, vit_patches_size: int) -> None:
    if network_mode == "anisotropic":
        divisors = (4, vit_patches_size, vit_patches_size)
    else:
        divisors = (vit_patches_size, vit_patches_size, vit_patches_size)
    for axis_size, divisor in zip(img_size, divisors):
        if axis_size % divisor != 0:
            raise ValueError(
                f"img_size={img_size} is incompatible with network_mode={network_mode}. "
                f"Expected divisibility by {divisors}."
            )


def build_model(args, in_channels: int):
    img_size = tuple(int(value) for value in args.img_size)
    _validate_patch_divisibility(img_size, args.network_mode, int(args.vit_patches_size))
    model_in_channels = 3 if int(in_channels) == 1 else int(in_channels)

    if args.network_mode == "anisotropic":
        from networks.ACDC.unet import CONFIGS as CONFIGS_VIT_SEG
        from networks.ACDC.unet import network as network_cls
    else:
        from networks.BraTS.unet import CONFIGS as CONFIGS_VIT_SEG
        from networks.BraTS.unet import network as network_cls

    config_vit = copy.deepcopy(CONFIGS_VIT_SEG[args.vit_name])
    config_vit.n_classes = int(args.num_classes)
    config_vit.n_skip = int(args.n_skip)
    config_vit.batch_size = int(args.batch_size)

    if args.vit_name.find("R50") != -1:
        config_vit.patches.grid = (
            int(img_size[0] / args.vit_patches_size),
            int(img_size[1] / args.vit_patches_size),
            int(img_size[2] / args.vit_patches_size),
        )

    if args.network_mode == "anisotropic":
        config_vit.n_patches = int(img_size[0] / 4) * int(img_size[1] / args.vit_patches_size) * int(
            img_size[2] / args.vit_patches_size
        )
        config_vit.h = int(img_size[0] / 4)
        config_vit.w = int(img_size[1] / args.vit_patches_size)
        config_vit.l = int(img_size[2] / args.vit_patches_size)
    else:
        config_vit.n_patches = int(img_size[0] / args.vit_patches_size) * int(
            img_size[1] / args.vit_patches_size
        ) * int(img_size[2] / args.vit_patches_size)
        config_vit.h = int(img_size[0] / args.vit_patches_size)
        config_vit.w = int(img_size[1] / args.vit_patches_size)
        config_vit.l = int(img_size[2] / args.vit_patches_size)

    return network_cls(in_channel=model_in_channels, out_channel=int(args.num_classes), training=True, config=config_vit)


def main():
    args = parse_args()
    args.ce_weights = parse_float_list(args.ce_weights)

    layout = Layout(
        train_name=args.train_name,
        val_name=args.val_name,
        image_dir=args.image_dir,
        label_dir=args.label_dir,
    )
    data_root = Path(args.data_root)
    train_root = resolve_split_root(data_root, "train", layout=layout)
    val_root = resolve_split_root(data_root, "val", layout=layout)
    train_dirs = resolve_dirs(train_root, layout=layout)
    val_dirs = resolve_dirs(val_root, layout=layout)

    print(print_resolved(data_root, "train", layout=layout))
    print(print_resolved(data_root, "val", layout=layout))

    label_map, raw_unique = resolve_label_map(
        args.label_map,
        train_dirs.labels_dir,
        num_classes=int(args.num_classes),
        sample_n=int(args.label_auto_samples),
    )
    print(f"label_map raw_unique={raw_unique} mapping={label_map}")

    train_set = GenericVolumeDataset(
        split_root=train_root,
        images_dir=train_dirs.images_dir,
        labels_dir=train_dirs.labels_dir,
        output_size=tuple(int(value) for value in args.img_size),
        mode="train",
        label_map=label_map,
    )
    val_set = GenericVolumeDataset(
        split_root=val_root,
        images_dir=val_dirs.images_dir,
        labels_dir=val_dirs.labels_dir,
        output_size=tuple(int(value) for value in args.img_size),
        mode="val",
        label_map=label_map,
    )

    if int(args.in_channels) <= 0:
        args.in_channels = int(train_set.in_channels)
    model = build_model(args, in_channels=int(args.in_channels))

    run_training(
        args=args,
        model=model,
        train_set=train_set,
        val_set=val_set,
        out_dir=Path(args.out_dir),
        label_map=label_map,
        raw_unique=raw_unique,
    )


if __name__ == "__main__":
    main()
