from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataloader.dataset_endoscopy import IMAGENET_MEAN, IMAGENET_STD, EndoscopyFoldDataset
from networks.Endoscopy2D.spm2d_resnet import EndoscopySPMNet
from utils.endoscopy_metrics import (
    BoundaryLoss,
    MaskedDiceLoss,
    get_metric_suffix,
    prior_diversity_loss,
    summarize_segmentation_stats,
    update_confusion_stats,
)

try:
    import wandb
except Exception as exc:  # pragma: no cover - optional dependency
    wandb = None
    WANDB_IMPORT_ERROR = exc
else:
    WANDB_IMPORT_ERROR = None


def parse_args():
    parser = argparse.ArgumentParser(description="Train 2D Explicit Shape Priors on endoscopy data")
    parser.add_argument(
        "--data_root",
        type=str,
        default=r"E:\Dataset\haoming_data_sharing",
        help="root containing images/, masks_sella_clival_recess/ and data_splitting/",
    )
    parser.add_argument("--fold", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--out_dir", type=str, default="./runs/endoscopy_fold1")
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="path to a checkpoint (typically last_model.pth) to continue training from",
    )
    parser.add_argument("--img_size", type=int, nargs=2, default=[384, 640], metavar=("H", "W"))
    parser.add_argument("--context_frames", type=int, default=3, help="odd number of neighboring RGB frames to stack")
    parser.add_argument(
        "--context_source",
        type=str,
        default="labeled",
        choices=["labeled", "5fps"],
        help="where to source neighboring context frames from",
    )
    parser.add_argument(
        "--context_fps_dir_name",
        type=str,
        default="Extracted_video_frames_5FPS",
        help="dense frame directory under data_root used when context_source=5fps",
    )
    parser.add_argument(
        "--context_edge_mode",
        type=str,
        default="pad",
        choices=["pad", "strict"],
        help="how to handle sequence boundaries when context_source=5fps",
    )
    parser.add_argument("--num_classes", type=int, default=3)
    parser.add_argument("--label_map", type=str, default="0:0,120:1,240:2")
    parser.add_argument("--class_names", type=str, default="background,sella,clival_recess")
    parser.add_argument("--ignore_outside_fov", type=int, default=1)
    parser.add_argument("--fov_threshold", type=int, default=5)
    parser.add_argument("--pretrained_encoder", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "warm_restarts", "none"])
    parser.add_argument("--restart_t0", type=int, default=50)
    parser.add_argument("--restart_t_mult", type=int, default=1)
    parser.add_argument("--eta_min", type=float, default=5e-6)
    parser.add_argument("--ce_lambda", type=float, default=1.0)
    parser.add_argument("--dice_lambda", type=float, default=1.0)
    parser.add_argument("--bdl_lambda", type=float, default=0.0)
    parser.add_argument("--bdl_theta0", type=int, default=3)
    parser.add_argument("--bdl_theta", type=int, default=5)
    parser.add_argument("--prior_diversity_lambda", type=float, default=1e-3)
    parser.add_argument("--ce_weights", type=str, default="")
    parser.add_argument("--auto_ce_weights", type=int, default=1)
    parser.add_argument("--dice_weights", type=str, default="")
    parser.add_argument("--auto_dice_weights", type=int, default=1)
    parser.add_argument("--ignore_index", type=int, default=255)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--deterministic", type=int, default=1)
    parser.add_argument("--n_gpu", type=int, default=1)
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_val_batches", type=int, default=0)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--hidden_size", type=int, default=1024)
    parser.add_argument("--use_wandb", type=int, default=0)
    parser.add_argument("--wandb_project", type=str, default="SPM")
    parser.add_argument("--wandb_entity", type=str, default="")
    parser.add_argument("--wandb_run_name", type=str, default="")
    parser.add_argument("--wandb_tags", type=str, default="endoscopy,2d,spm")
    parser.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline", "disabled"])
    parser.add_argument("--wandb_log_images", type=int, default=1)
    parser.add_argument("--wandb_image_interval", type=int, default=5)
    parser.add_argument("--wandb_num_images", type=int, default=4)
    parser.add_argument("--progress_bar", type=int, default=1)
    parser.add_argument("--save_epoch_visuals", type=int, default=1)
    parser.add_argument("--local_num_images", type=int, default=4)
    return parser.parse_args()


def parse_label_map(text: str) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        src_text, dst_text = item.split(":", 1)
        mapping[int(src_text.strip())] = int(dst_text.strip())
    return mapping


def parse_float_list(text: str) -> list[float]:
    values = []
    for token in str(text).split(","):
        token = token.strip()
        if token:
            values.append(float(token))
    return values


def parse_str_list(text: str) -> list[str]:
    values = []
    for token in str(text).split(","):
        token = token.strip()
        if token:
            values.append(token)
    return values


def normalize_class_names(class_names: list[str], num_classes: int) -> list[str]:
    names = list(class_names)
    if not names:
        names = ["background"] + [f"class_{idx}" for idx in range(1, int(num_classes))]
    while len(names) < int(num_classes):
        names.append(f"class_{len(names)}")
    return names[: int(num_classes)]


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = bool(deterministic)
    cudnn.benchmark = not bool(deterministic)


def get_current_git_branch() -> str:
    try:
        result = subprocess.run(
            ["git", "branch", "--show-current"],
            check=True,
            capture_output=True,
            text=True,
        )
        branch = str(result.stdout).strip()
        return branch or "unknown"
    except Exception:
        return "unknown"


def build_logger(out_dir: Path) -> logging.Logger:
    logger = logging.getLogger("train_endoscopy_2d")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")

    file_handler = logging.FileHandler(out_dir / "train.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def build_best_trackers(tracked_best_metrics: list[str], primary_metric: str) -> dict[str, dict[str, Any]]:
    best_trackers: dict[str, dict[str, Any]] = {}
    for metric_key in tracked_best_metrics:
        sanitized = sanitize_metric_key(metric_key)
        suffix = "epoch" if metric_key == primary_metric else f"{sanitized}_epoch"
        checkpoint_name = "best_model.pth" if metric_key == primary_metric else f"best_model_{sanitized}.pth"
        best_trackers[metric_key] = {
            "score": -1.0,
            "epoch": 0,
            "metrics": {},
            "visuals": [],
            "checkpoint_name": checkpoint_name,
            "visual_tag": f"best_{suffix}",
            "summary_prefix": f"best_{sanitized}",
        }
    return best_trackers


def serialize_best_trackers(best_trackers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    serialized: dict[str, dict[str, Any]] = {}
    for metric_key, tracker in best_trackers.items():
        serialized[metric_key] = {
            "score": float(tracker["score"]),
            "epoch": int(tracker["epoch"]),
            "metrics": {key: float(value) for key, value in dict(tracker["metrics"]).items()},
            "checkpoint_name": str(tracker["checkpoint_name"]),
            "visual_tag": str(tracker["visual_tag"]),
            "summary_prefix": str(tracker["summary_prefix"]),
        }
    return serialized


def restore_trackers_from_summary(
    summary_path: Path,
    best_trackers: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], float, int, dict[str, float], list[dict[str, Any]]]:
    worst_score = float("inf")
    worst_epoch = 0
    worst_metrics: dict[str, float] = {}
    history: list[dict[str, Any]] = []
    if not summary_path.exists():
        return best_trackers, worst_score, worst_epoch, worst_metrics, history

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    history = list(summary.get("history", []))
    for metric_key, tracker in best_trackers.items():
        sanitized = sanitize_metric_key(metric_key)
        summary_prefix = str(tracker["summary_prefix"])
        tracker["score"] = float(summary.get(summary_prefix, -1.0))
        tracker["epoch"] = int(summary.get(f"{summary_prefix}_epoch", 0))
        tracker_metrics = {}
        for key, value in summary.items():
            if key in {summary_prefix, f"{summary_prefix}_epoch"}:
                continue
            prefix = f"{summary_prefix}_"
            if not str(key).startswith(prefix):
                continue
            metric_name = str(key)[len(prefix) :]
            if metric_name == "epoch":
                continue
            if isinstance(value, (int, float)):
                tracker_metrics[metric_name] = float(value)
        tracker["metrics"] = tracker_metrics
        tracker["visuals"] = []
        tracker["checkpoint_name"] = "best_model.pth" if metric_key == "mean_fg_iou" else f"best_model_{sanitized}.pth"
        suffix = "epoch" if metric_key == "mean_fg_iou" else f"{sanitized}_epoch"
        tracker["visual_tag"] = f"best_{suffix}"
        tracker["summary_prefix"] = summary_prefix

    worst_score = float(summary.get("worst_mean_fg_iou", float("inf")))
    worst_epoch = int(summary.get("worst_epoch", 0))
    for key, value in summary.items():
        if key in {"worst_epoch", "worst_mean_fg_iou"}:
            continue
        if not str(key).startswith("worst_"):
            continue
        metric_name = str(key)[len("worst_") :]
        if isinstance(value, (int, float)):
            worst_metrics[metric_name] = float(value)
    return best_trackers, worst_score, worst_epoch, worst_metrics, history


def restore_trackers_from_checkpoint(
    saved_trackers: dict[str, Any],
    best_trackers: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    for metric_key, tracker in best_trackers.items():
        loaded = dict(saved_trackers.get(metric_key, {}))
        if not loaded:
            continue
        tracker["score"] = float(loaded.get("score", tracker["score"]))
        tracker["epoch"] = int(loaded.get("epoch", tracker["epoch"]))
        tracker["metrics"] = {
            key: float(value) for key, value in dict(loaded.get("metrics", {})).items() if isinstance(value, (int, float))
        }
        tracker["visuals"] = []
    return best_trackers


def get_shape_prior_tensor(model: nn.Module) -> torch.Tensor:
    if isinstance(model, nn.DataParallel):
        return model.module.get_shape_prior()
    return model.get_shape_prior()


def denormalize_center_frame(image_tensor: torch.Tensor, context_frames: int) -> np.ndarray:
    center_idx = int(context_frames) // 2
    start = center_idx * 3
    stop = start + 3
    image = image_tensor[start:stop].detach().cpu().numpy().transpose(1, 2, 0)
    image = image * IMAGENET_STD.reshape(1, 1, 3) + IMAGENET_MEAN.reshape(1, 1, 3)
    image = np.clip(image, 0.0, 1.0)
    return (image * 255.0).round().astype(np.uint8)


def build_mask_class_labels(class_names: list[str], ignore_index: int) -> dict[int, str]:
    labels = {idx: name for idx, name in enumerate(class_names)}
    labels[int(ignore_index)] = "ignore"
    return labels


def should_collect_wandb_visuals(args: argparse.Namespace, epoch: int) -> bool:
    if not bool(args.use_wandb) or not bool(args.wandb_log_images):
        return False
    interval = max(int(args.wandb_image_interval), 1)
    return epoch == 1 or epoch % interval == 0 or epoch == int(args.epochs)


def get_class_colors(num_classes: int) -> dict[int, tuple[int, int, int]]:
    palette = [
        (0, 0, 0),
        (80, 220, 120),
        (255, 180, 60),
        (90, 180, 255),
        (220, 80, 180),
        (255, 90, 90),
    ]
    return {idx: palette[idx % len(palette)] for idx in range(int(num_classes))}


def make_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    valid_mask: np.ndarray,
    class_colors: dict[int, tuple[int, int, int]],
    alpha: float = 0.45,
) -> np.ndarray:
    overlay = image.copy()
    valid_mask = valid_mask.astype(bool)
    for cls_idx, color in class_colors.items():
        if cls_idx == 0:
            continue
        region = (mask == int(cls_idx)) & valid_mask
        if not np.any(region):
            continue
        color_arr = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
        overlay_region = overlay[region].astype(np.float32)
        overlay[region] = np.clip((1.0 - alpha) * overlay_region + alpha * color_arr, 0, 255).astype(np.uint8)
    overlay[~valid_mask] = (20, 20, 20)
    return overlay


def add_title(image: np.ndarray, title: str) -> np.ndarray:
    canvas = np.full((image.shape[0] + 40, image.shape[1], 3), 18, dtype=np.uint8)
    canvas[40:] = image
    cv2.putText(
        canvas,
        title,
        (12, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    return canvas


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


def build_epoch_metric_lines(tag: str, epoch: int, epoch_metrics: dict[str, float]) -> list[str]:
    metrics = {str(key): float(value) for key, value in epoch_metrics.items()}
    title = (
        f"{str(tag).replace('_', ' ')} | epoch {int(epoch)} | "
        f"val loss {metrics.get('loss', 0.0):.4f} | "
        f"mean IoU {metrics.get('mean_fg_iou', 0.0) * 100.0:.2f} | "
        f"mean precision {metrics.get('mean_fg_precision', 0.0) * 100.0:.2f}"
    )
    iou_line = (
        f"IoU: sella {metrics.get('iou_sella', 0.0) * 100.0:.2f} | "
        f"clival recess {metrics.get('iou_clival_recess', 0.0) * 100.0:.2f}"
    )
    precision_line = (
        f"Precision: sella {metrics.get('precision_sella', 0.0) * 100.0:.2f} | "
        f"clival recess {metrics.get('precision_clival_recess', 0.0) * 100.0:.2f}"
    )
    return [title, iou_line, precision_line]


def make_visual_panel(
    sample: dict[str, Any],
    context_frames: int,
    class_names: list[str],
    ignore_index: int,
    class_colors: dict[int, tuple[int, int, int]],
    metric_lines: list[str] | None = None,
) -> np.ndarray:
    image = denormalize_center_frame(sample["image"], context_frames=context_frames)
    valid_mask = sample["valid_mask"].detach().cpu().numpy().astype(bool)
    target = sample["label"].detach().cpu().numpy().astype(np.int32, copy=True)
    pred = sample["pred"].detach().cpu().numpy().astype(np.int32, copy=True)
    target[target == int(ignore_index)] = 0
    pred[pred == int(ignore_index)] = 0

    gt_overlay = make_overlay(image, target, valid_mask, class_colors=class_colors)
    pred_overlay = make_overlay(image, pred, valid_mask, class_colors=class_colors)
    diff = np.zeros_like(image)
    match = (target == pred) & valid_mask & (target > 0)
    missed = (target > 0) & (pred == 0) & valid_mask
    extra = (pred > 0) & (target == 0) & valid_mask
    mismatch = (pred != target) & (pred > 0) & (target > 0) & valid_mask
    diff[match] = (80, 220, 120)
    diff[missed] = (255, 90, 90)
    diff[extra] = (90, 180, 255)
    diff[mismatch] = (255, 200, 80)
    diff = np.clip(0.55 * image.astype(np.float32) + 0.65 * diff.astype(np.float32), 0, 255).astype(np.uint8)
    diff[~valid_mask] = (20, 20, 20)

    raw = add_title(image, f"{sample['case_name']} | image")
    gt = add_title(gt_overlay, "ground truth")
    pred_img = add_title(pred_overlay, "prediction")
    diff_img = add_title(diff, "difference")
    panel = np.concatenate([raw, gt, pred_img, diff_img], axis=1)

    legend = np.full((52, panel.shape[1], 3), 12, dtype=np.uint8)
    x = 12
    for cls_idx in range(1, len(class_names)):
        color = class_colors.get(cls_idx, (255, 255, 255))
        cv2.rectangle(legend, (x, 14), (x + 24, 38), color, thickness=-1)
        cv2.putText(
            legend,
            f"{cls_idx}:{class_names[cls_idx]}",
            (x + 34, 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        x += 180
    cv2.putText(
        legend,
        "diff: green=match red=miss blue=extra yellow=class-conflict",
        (x, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return add_multiline_banner(np.concatenate([legend, panel], axis=0), metric_lines or [])


def save_epoch_visuals(
    out_dir: Path,
    tag: str,
    epoch: int,
    epoch_metrics: dict[str, float],
    visuals: list[dict[str, Any]],
    context_frames: int,
    class_names: list[str],
    ignore_index: int,
    class_colors: dict[int, tuple[int, int, int]],
) -> None:
    target_dir = out_dir / "epoch_visuals" / tag
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "tag": tag,
        "epoch": int(epoch),
        "val_metrics": {key: float(value) for key, value in epoch_metrics.items()},
        "num_images": int(len(visuals)),
    }
    (target_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    metric_lines = build_epoch_metric_lines(tag=tag, epoch=epoch, epoch_metrics=epoch_metrics)

    for sample in visuals:
        panel = make_visual_panel(
            sample=sample,
            context_frames=context_frames,
            class_names=class_names,
            ignore_index=ignore_index,
            class_colors=class_colors,
            metric_lines=metric_lines,
        )
        filename = f"{Path(str(sample['case_name'])).stem}.png"
        cv2.imwrite(str(target_dir / filename), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))


def make_wandb_images(
    visuals: list[dict[str, Any]],
    context_frames: int,
    class_labels: dict[int, str],
    ignore_index: int,
) -> list[Any]:
    if wandb is None:
        return []

    items = []
    for sample in visuals:
        image = denormalize_center_frame(sample["image"], context_frames=context_frames)
        valid_mask = sample["valid_mask"].detach().cpu().numpy().astype(bool)
        target = sample["label"].detach().cpu().numpy().astype(np.int32, copy=True)
        pred = sample["pred"].detach().cpu().numpy().astype(np.int32, copy=True)
        target[~valid_mask] = int(ignore_index)
        pred[~valid_mask] = int(ignore_index)
        items.append(
            wandb.Image(
                image,
                caption=str(sample["case_name"]),
                masks={
                    "ground_truth": {"mask_data": target, "class_labels": class_labels},
                    "prediction": {"mask_data": pred, "class_labels": class_labels},
                },
            )
        )
    return items


def flatten_metrics(prefix: str, stats: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}/{key}": float(value) for key, value in stats.items()}


def sanitize_metric_key(metric_key: str) -> str:
    return str(metric_key).strip().replace("/", "_")


def write_epoch_metrics_csv(out_dir: Path, history: list[dict[str, Any]]) -> None:
    rows = []
    fieldnames: list[str] = []
    for record in history:
        row: dict[str, Any] = {"epoch": int(record["epoch"]), "lr": float(record["lr"])}
        for split in ("train", "val"):
            for key, value in record.get(split, {}).items():
                row[f"{split}_{key}"] = float(value)
        rows.append(row)
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with (out_dir / "epoch_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_run_summary_csv(out_dir: Path, summary: dict[str, Any]) -> None:
    row = {}
    for key, value in summary.items():
        if isinstance(value, (int, float, str)):
            row[key] = value
    with (out_dir / "run_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def format_seconds(seconds: float) -> str:
    seconds = max(int(round(float(seconds))), 0)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def get_epoch_total_steps(loader: DataLoader, max_batches: int) -> int:
    total = len(loader)
    if int(max_batches) > 0:
        total = min(total, int(max_batches))
    return max(int(total), 1)


def init_wandb_run(
    args: argparse.Namespace,
    out_dir: Path,
    config_dump: dict[str, Any],
    class_names: list[str],
    branch_name: str,
) -> Any | None:
    if not bool(args.use_wandb) or str(args.wandb_mode).strip().lower() == "disabled":
        return None
    if wandb is None:
        raise ImportError("wandb is required when --use_wandb 1") from WANDB_IMPORT_ERROR

    run_name = str(args.wandb_run_name).strip() or f"endo2d_fold{int(args.fold)}_ctx{int(args.context_frames)}"
    tags = parse_str_list(args.wandb_tags)
    run = wandb.init(
        project=str(args.wandb_project).strip() or "SPM",
        entity=str(args.wandb_entity).strip() or None,
        name=run_name,
        dir=str(out_dir),
        mode=str(args.wandb_mode).strip().lower(),
        config=config_dump,
        tags=tags,
    )
    run.config.update({"class_names": class_names, "branch": branch_name}, allow_val_change=True)
    return run


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    ce_loss: nn.Module,
    dice_loss: nn.Module,
    bdl_loss: nn.Module,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
    ce_lambda: float,
    dice_lambda: float,
    bdl_lambda: float,
    prior_diversity_lambda: float,
    max_batches: int,
    collect_visuals: int = 0,
    epoch: int = 1,
    epochs: int = 1,
    phase: str = "train",
    show_progress: bool = True,
    class_names: list[str] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    is_train = optimizer is not None
    model.train(is_train)
    losses = {
        "loss": 0.0,
        "loss_ce": 0.0,
        "loss_dice": 0.0,
        "loss_bdl": 0.0,
        "loss_prior": 0.0,
    }
    true_positive = torch.zeros(int(num_classes), dtype=torch.float64)
    false_positive = torch.zeros(int(num_classes), dtype=torch.float64)
    false_negative = torch.zeros(int(num_classes), dtype=torch.float64)
    steps = 0
    visuals: list[dict[str, Any]] = []
    total_steps = get_epoch_total_steps(loader, max_batches)
    progress_bar = tqdm(
        loader,
        total=total_steps,
        desc=f"Epoch {int(epoch)}/{int(epochs)} [{phase}]",
        dynamic_ncols=True,
        leave=False,
        disable=not bool(show_progress),
    )

    for step, batch in enumerate(progress_bar):
        if step >= total_steps:
            break

        images = batch["image"].to(device=device, dtype=torch.float32, non_blocking=True)
        labels = batch["label"].to(device=device, dtype=torch.long, non_blocking=True)
        valid_masks = batch["valid_mask"]

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss_ce = ce_loss(logits, labels)
            loss_dice = dice_loss(logits, labels)
            if float(bdl_lambda) > 0.0:
                loss_bdl = bdl_lambda * bdl_loss(logits, labels)
            else:
                loss_bdl = logits.new_tensor(0.0)
            loss_prior = prior_diversity_lambda * prior_diversity_loss(get_shape_prior_tensor(model))
            loss = ce_lambda * loss_ce + dice_lambda * loss_dice + loss_bdl + loss_prior
            if is_train:
                loss.backward()
                optimizer.step()

        losses["loss"] += float(loss.item())
        losses["loss_ce"] += float(loss_ce.item())
        losses["loss_dice"] += float(loss_dice.item())
        losses["loss_bdl"] += float(loss_bdl.item())
        losses["loss_prior"] += float(loss_prior.item())
        update_confusion_stats(
            true_positive=true_positive,
            false_positive=false_positive,
            false_negative=false_negative,
            logits=logits.detach(),
            target=labels.detach(),
            num_classes=num_classes,
            ignore_index=ignore_index,
        )
        if not is_train and int(collect_visuals) > 0 and len(visuals) < int(collect_visuals):
            preds = torch.argmax(logits.detach(), dim=1).cpu()
            images_cpu = images.detach().cpu()
            labels_cpu = labels.detach().cpu()
            valid_masks_cpu = valid_masks.detach().cpu()
            remaining = int(collect_visuals) - len(visuals)
            limit = min(int(images_cpu.size(0)), remaining)
            for idx in range(limit):
                visuals.append(
                    {
                        "case_name": batch["case_name"][idx],
                        "image": images_cpu[idx],
                        "label": labels_cpu[idx],
                        "pred": preds[idx],
                        "valid_mask": valid_masks_cpu[idx],
                    }
                )
        steps += 1
        running = summarize_segmentation_stats(
            true_positive=true_positive,
            false_positive=false_positive,
            false_negative=false_negative,
            num_classes=num_classes,
            class_names=class_names,
        )
        progress_bar.set_postfix(
            loss=f"{losses['loss'] / steps:.4f}",
            miou=f"{running['mean_fg_iou']:.4f}",
            refresh=False,
        )

    progress_bar.close()
    steps = max(steps, 1)
    for key in losses:
        losses[key] /= steps
    losses.update(
        summarize_segmentation_stats(
            true_positive=true_positive,
            false_positive=false_positive,
            false_negative=false_negative,
            num_classes=num_classes,
            class_names=class_names,
        )
    )
    return losses, visuals


def main():
    args = parse_args()
    args.label_map = parse_label_map(args.label_map)
    manual_ce_weights = parse_float_list(args.ce_weights)
    manual_dice_weights = parse_float_list(args.dice_weights)
    args.class_names = normalize_class_names(parse_str_list(args.class_names), int(args.num_classes))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = build_logger(out_dir)
    branch_name = get_current_git_branch()

    seed_everything(int(args.seed), bool(args.deterministic))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = EndoscopyFoldDataset(
        data_root=args.data_root,
        fold=int(args.fold),
        split="train",
        out_size=tuple(int(v) for v in args.img_size),
        temporal_context=int(args.context_frames),
        context_source=args.context_source,
        context_fps_dir_name=args.context_fps_dir_name,
        context_edge_mode=args.context_edge_mode,
        label_map=args.label_map,
        ignore_outside_fov=bool(args.ignore_outside_fov),
        ignore_index=int(args.ignore_index),
        fov_threshold=int(args.fov_threshold),
        augment=True,
    )
    val_set = EndoscopyFoldDataset(
        data_root=args.data_root,
        fold=int(args.fold),
        split="val",
        out_size=tuple(int(v) for v in args.img_size),
        temporal_context=int(args.context_frames),
        context_source=args.context_source,
        context_fps_dir_name=args.context_fps_dir_name,
        context_edge_mode=args.context_edge_mode,
        label_map=args.label_map,
        ignore_outside_fov=bool(args.ignore_outside_fov),
        ignore_index=int(args.ignore_index),
        fov_threshold=int(args.fov_threshold),
        augment=False,
    )

    class_weights = None
    if manual_ce_weights:
        class_weights = manual_ce_weights
    elif bool(args.auto_ce_weights):
        class_weights = train_set.estimate_class_weights()

    dice_weights = None
    if manual_dice_weights:
        dice_weights = manual_dice_weights
    elif bool(args.auto_dice_weights):
        if class_weights:
            dice_weights = list(class_weights)
        else:
            dice_weights = train_set.estimate_class_weights()

    model = EndoscopySPMNet(
        in_channels=train_set.in_channels,
        num_classes=int(args.num_classes),
        image_size=tuple(int(v) for v in args.img_size),
        pretrained_encoder=bool(args.pretrained_encoder),
        num_heads=int(args.num_heads),
        hidden_size=int(args.hidden_size),
    ).to(device)

    if int(args.n_gpu) > 1 and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    train_loader = DataLoader(
        train_set,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
    )

    weight_tensor = None
    if class_weights:
        if len(class_weights) != int(args.num_classes):
            raise ValueError(
                f"Expected {args.num_classes} CE weights, got {len(class_weights)}: {class_weights}"
            )
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

    dice_weight_tensor = None
    if dice_weights:
        if len(dice_weights) != int(args.num_classes):
            raise ValueError(
                f"Expected {args.num_classes} Dice weights, got {len(dice_weights)}: {dice_weights}"
            )
        dice_weight_tensor = torch.tensor(dice_weights, dtype=torch.float32, device=device)

    ce_loss = nn.CrossEntropyLoss(weight=weight_tensor, ignore_index=int(args.ignore_index))
    dice_loss = MaskedDiceLoss(
        num_classes=int(args.num_classes),
        ignore_index=int(args.ignore_index),
        include_background=False,
        class_weights=dice_weight_tensor,
    )
    bdl_weight_tensor = dice_weight_tensor if dice_weight_tensor is not None else weight_tensor
    bdl_loss = BoundaryLoss(
        num_classes=int(args.num_classes),
        ignore_index=int(args.ignore_index),
        include_background=False,
        theta0=int(args.bdl_theta0),
        theta=int(args.bdl_theta),
        class_weights=bdl_weight_tensor,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scheduler = None
    scheduler_name = str(args.scheduler).strip().lower()
    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(args.epochs), 1))
    elif scheduler_name == "warm_restarts":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=max(int(args.restart_t0), 1),
            T_mult=max(int(args.restart_t_mult), 1),
            eta_min=float(args.eta_min),
        )

    config_dump = {
        key: value
        for key, value in vars(args).items()
        if isinstance(value, (str, int, float, bool, list, dict))
    }
    config_dump["computed_ce_weights"] = class_weights
    config_dump["computed_dice_weights"] = dice_weights
    config_dump["train_samples"] = len(train_set)
    config_dump["val_samples"] = len(val_set)
    config_dump["in_channels"] = train_set.in_channels
    (out_dir / "config.json").write_text(json.dumps(config_dump, indent=2), encoding="utf-8")

    wandb_run = init_wandb_run(
        args=args,
        out_dir=out_dir,
        config_dump=config_dump,
        class_names=args.class_names,
        branch_name=branch_name,
    )
    mask_class_labels = build_mask_class_labels(args.class_names, ignore_index=int(args.ignore_index))
    fg_suffixes = [get_metric_suffix(idx, class_names=args.class_names) for idx in range(1, int(args.num_classes))]

    logger.info(f"Branch: {branch_name}")
    logger.info(f"Device: {device}")
    logger.info(f"Train samples: {len(train_set)} | Val samples: {len(val_set)}")
    logger.info(
        "Input: img_size=%s context_frames=%d in_channels=%d context_source=%s edge_mode=%s ignore_outside_fov=%d",
        tuple(int(v) for v in args.img_size),
        int(args.context_frames),
        int(train_set.in_channels),
        str(args.context_source),
        str(args.context_edge_mode),
        int(args.ignore_outside_fov),
    )
    logger.info(f"Label map: {args.label_map}")
    logger.info(f"Classes: {args.class_names}")
    logger.info(f"CE weights: {class_weights}")
    logger.info(f"Dice weights: {dice_weights}")
    logger.info(
        "BDL: lambda=%.4f theta0=%d theta=%d",
        float(args.bdl_lambda),
        int(args.bdl_theta0),
        int(args.bdl_theta),
    )
    logger.info(
        "W&B: use_wandb=%d project=%s mode=%s run_name=%s",
        int(args.use_wandb),
        args.wandb_project,
        args.wandb_mode,
        str(args.wandb_run_name).strip() or f"endo2d_fold{int(args.fold)}_ctx{int(args.context_frames)}",
    )

    primary_metric = "mean_fg_iou"
    aux_best_metrics = []
    if len(fg_suffixes) > 0:
        aux_best_metrics.append(f"iou_{fg_suffixes[0]}")
    if len(fg_suffixes) > 1:
        aux_best_metrics.append(f"iou_{fg_suffixes[1]}")
    tracked_best_metrics = [primary_metric, *aux_best_metrics]
    best_trackers = build_best_trackers(tracked_best_metrics=tracked_best_metrics, primary_metric=primary_metric)
    worst_score = float("inf")
    worst_epoch = 0
    worst_metrics: dict[str, float] = {}
    worst_visuals: list[dict[str, Any]] = []
    history = []
    training_start_time = time.perf_counter()
    class_colors = get_class_colors(int(args.num_classes))
    start_epoch = 1
    resume_path = Path(str(args.resume)).expanduser() if str(args.resume).strip() else None

    if resume_path is not None:
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint and checkpoint["optimizer"] is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
        loaded_epoch = int(checkpoint.get("epoch", 0))
        start_epoch = loaded_epoch + 1

        if scheduler is not None:
            scheduler_state = checkpoint.get("scheduler")
            if scheduler_state is not None:
                scheduler.load_state_dict(scheduler_state)
            elif loaded_epoch > 0:
                scheduler.step(loaded_epoch)

        if "best_trackers" in checkpoint:
            best_trackers = restore_trackers_from_checkpoint(
                saved_trackers=dict(checkpoint.get("best_trackers", {})),
                best_trackers=best_trackers,
            )
            loaded_worst = dict(checkpoint.get("worst_tracker", {}))
            if loaded_worst:
                worst_score = float(loaded_worst.get("score", worst_score))
                worst_epoch = int(loaded_worst.get("epoch", worst_epoch))
                worst_metrics = {
                    key: float(value)
                    for key, value in dict(loaded_worst.get("metrics", {})).items()
                    if isinstance(value, (int, float))
                }
            history = list(checkpoint.get("history", []))
        else:
            best_trackers, worst_score, worst_epoch, worst_metrics, history = restore_trackers_from_summary(
                summary_path=resume_path.parent / "history.json",
                best_trackers=best_trackers,
            )

        if start_epoch > int(args.epochs):
            raise ValueError(
                f"Resume checkpoint is already at epoch {loaded_epoch}, which is >= requested epochs {int(args.epochs)}."
            )
        logger.info("Resume: loaded %s (epoch %d -> start at %d)", str(resume_path), loaded_epoch, start_epoch)

    try:
        for epoch in range(start_epoch, int(args.epochs) + 1):
            epoch_start_time = time.perf_counter()
            train_stats, _ = run_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                ce_loss=ce_loss,
                dice_loss=dice_loss,
                bdl_loss=bdl_loss,
                device=device,
                num_classes=int(args.num_classes),
                ignore_index=int(args.ignore_index),
                ce_lambda=float(args.ce_lambda),
                dice_lambda=float(args.dice_lambda),
                bdl_lambda=float(args.bdl_lambda),
                prior_diversity_lambda=float(args.prior_diversity_lambda),
                max_batches=int(args.max_train_batches),
                collect_visuals=0,
                epoch=epoch,
                epochs=int(args.epochs),
                phase="train",
                show_progress=bool(args.progress_bar),
                class_names=args.class_names,
            )
            collect_visuals = 0
            if bool(args.save_epoch_visuals):
                collect_visuals = max(collect_visuals, int(args.local_num_images))
            if should_collect_wandb_visuals(args, epoch):
                collect_visuals = max(collect_visuals, int(args.wandb_num_images))
            val_stats, val_visuals = run_epoch(
                model=model,
                loader=val_loader,
                optimizer=None,
                ce_loss=ce_loss,
                dice_loss=dice_loss,
                bdl_loss=bdl_loss,
                device=device,
                num_classes=int(args.num_classes),
                ignore_index=int(args.ignore_index),
                ce_lambda=float(args.ce_lambda),
                dice_lambda=float(args.dice_lambda),
                bdl_lambda=float(args.bdl_lambda),
                prior_diversity_lambda=float(args.prior_diversity_lambda),
                max_batches=int(args.max_val_batches),
                collect_visuals=collect_visuals,
                epoch=epoch,
                epochs=int(args.epochs),
                phase="val",
                show_progress=bool(args.progress_bar),
                class_names=args.class_names,
            )

            if scheduler is not None:
                scheduler.step()

            lr_value = float(optimizer.param_groups[0]["lr"])
            epoch_seconds = time.perf_counter() - epoch_start_time
            elapsed_total = time.perf_counter() - training_start_time
            avg_epoch_seconds = elapsed_total / max(epoch, 1)
            remaining_epochs = max(int(args.epochs) - epoch, 0)
            eta_seconds = avg_epoch_seconds * remaining_epochs
            train_iou_values = [train_stats.get(f"iou_{suffix}", 0.0) for suffix in fg_suffixes]
            val_iou_values = [val_stats.get(f"iou_{suffix}", 0.0) for suffix in fg_suffixes]
            val_precision_values = [val_stats.get(f"precision_{suffix}", 0.0) for suffix in fg_suffixes]
            logger.info(
                "epoch %d/%d lr=%.6f train_loss=%.4f train_miou=%.4f val_loss=%.4f "
                "val_%s_iou=%.4f val_%s_iou=%.4f val_miou=%.4f "
                "val_%s_precision=%.4f val_%s_precision=%.4f val_mprecision=%.4f "
                "epoch_time=%s eta=%s",
                epoch,
                int(args.epochs),
                lr_value,
                train_stats["loss"],
                train_stats["mean_fg_iou"],
                val_stats["loss"],
                fg_suffixes[0],
                val_iou_values[0] if len(val_iou_values) > 0 else 0.0,
                fg_suffixes[1],
                val_iou_values[1] if len(val_iou_values) > 1 else 0.0,
                val_stats["mean_fg_iou"],
                fg_suffixes[0],
                val_precision_values[0] if len(val_precision_values) > 0 else 0.0,
                fg_suffixes[1],
                val_precision_values[1] if len(val_precision_values) > 1 else 0.0,
                val_stats["mean_fg_precision"],
                format_seconds(epoch_seconds),
                format_seconds(eta_seconds),
            )

            record = {
                "epoch": epoch,
                "lr": lr_value,
                "train": train_stats,
                "val": val_stats,
            }
            history.append(record)

            model_state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
            updated_best_metrics = []
            for metric_key, tracker in best_trackers.items():
                current_score = float(val_stats.get(metric_key, 0.0))
                is_best_for_metric = current_score > float(tracker["score"])
                if not is_best_for_metric:
                    continue
                tracker["score"] = current_score
                tracker["epoch"] = epoch
                tracker["metrics"] = {key: float(value) for key, value in val_stats.items()}
                tracker["visuals"] = list(val_visuals)
                updated_best_metrics.append(metric_key)
                if bool(args.save_epoch_visuals) and tracker["visuals"]:
                    save_epoch_visuals(
                        out_dir=out_dir,
                        tag=str(tracker["visual_tag"]),
                        epoch=int(tracker["epoch"]),
                        epoch_metrics=tracker["metrics"],
                        visuals=tracker["visuals"],
                        context_frames=int(args.context_frames),
                        class_names=args.class_names,
                        ignore_index=int(args.ignore_index),
                        class_colors=class_colors,
                    )

            is_worst = float(val_stats["mean_fg_iou"]) < worst_score
            if is_worst:
                worst_score = float(val_stats["mean_fg_iou"])
                worst_epoch = epoch
                worst_metrics = {key: float(value) for key, value in val_stats.items()}
                worst_visuals = list(val_visuals)
                if bool(args.save_epoch_visuals) and worst_visuals:
                    save_epoch_visuals(
                        out_dir=out_dir,
                        tag="worst_epoch",
                        epoch=worst_epoch,
                        epoch_metrics=worst_metrics,
                        visuals=worst_visuals,
                        context_frames=int(args.context_frames),
                        class_names=args.class_names,
                        ignore_index=int(args.ignore_index),
                        class_colors=class_colors,
                    )

            payload = {
                "epoch": epoch,
                "model": model_state,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "args": config_dump,
                "val_mean_fg_iou": float(val_stats["mean_fg_iou"]),
                **{f"val_{metric_key}": float(val_stats.get(metric_key, 0.0)) for metric_key in tracked_best_metrics},
                "best_trackers": serialize_best_trackers(best_trackers),
                "worst_tracker": {
                    "score": float(worst_score),
                    "epoch": int(worst_epoch),
                    "metrics": {key: float(value) for key, value in worst_metrics.items()},
                },
                "history": history,
            }
            torch.save(payload, out_dir / "last_model.pth")
            for metric_key in updated_best_metrics:
                tracker = best_trackers[metric_key]
                torch.save(payload, out_dir / str(tracker["checkpoint_name"]))
            if is_worst:
                torch.save(payload, out_dir / "worst_model.pth")

            if wandb_run is not None:
                primary_best = best_trackers[primary_metric]
                log_payload = {
                    "epoch": epoch,
                    "lr": lr_value,
                    "best/epoch": int(primary_best["epoch"]),
                    "best/val_mean_fg_iou": float(primary_best["score"]),
                }
                for metric_key, tracker in best_trackers.items():
                    sanitized = sanitize_metric_key(metric_key)
                    log_payload[f"best/{sanitized}_epoch"] = int(tracker["epoch"])
                    log_payload[f"best/{sanitized}"] = float(tracker["score"])
                log_payload.update(flatten_metrics("train", train_stats))
                log_payload.update(flatten_metrics("val", val_stats))
                if val_visuals:
                    log_payload["val/examples"] = make_wandb_images(
                        visuals=val_visuals,
                        context_frames=int(args.context_frames),
                        class_labels=mask_class_labels,
                        ignore_index=int(args.ignore_index),
                    )
                wandb_run.log(log_payload, step=epoch)
                wandb_run.summary["best_epoch"] = int(primary_best["epoch"])
                wandb_run.summary["best_val_mean_fg_iou"] = float(primary_best["score"])
                for metric_key, tracker in best_trackers.items():
                    sanitized = sanitize_metric_key(metric_key)
                    wandb_run.summary[f"best_{sanitized}_epoch"] = int(tracker["epoch"])
                    wandb_run.summary[f"best_{sanitized}"] = float(tracker["score"])
                    for key, value in dict(tracker["metrics"]).items():
                        wandb_run.summary[f"best_{sanitized}_val_{key}"] = float(value)

        primary_best = best_trackers[primary_metric]
        best_epoch = int(primary_best["epoch"])
        best_score = float(primary_best["score"])
        best_metrics = {key: float(value) for key, value in dict(primary_best["metrics"]).items()}
        summary = {
            "best_epoch": best_epoch,
            "best_mean_fg_iou": best_score,
            "worst_epoch": worst_epoch,
            "worst_mean_fg_iou": worst_score,
            **{f"best_{key}": value for key, value in best_metrics.items()},
            **{f"worst_{key}": value for key, value in worst_metrics.items()},
        }
        for metric_key, tracker in best_trackers.items():
            sanitized = sanitize_metric_key(metric_key)
            summary[f"best_{sanitized}_epoch"] = int(tracker["epoch"])
            summary[f"best_{sanitized}"] = float(tracker["score"])
            for key, value in dict(tracker["metrics"]).items():
                summary[f"best_{sanitized}_{key}"] = float(value)
        summary["history"] = history
        (out_dir / "history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        write_epoch_metrics_csv(out_dir=out_dir, history=history)
        write_run_summary_csv(out_dir=out_dir, summary=summary)
        logger.info("Best val mean_fg_iou=%.4f at epoch %d", best_score, best_epoch)
        for metric_key in aux_best_metrics:
            tracker = best_trackers[metric_key]
            logger.info("Best %s=%.4f at epoch %d", metric_key, float(tracker["score"]), int(tracker["epoch"]))
        logger.info("Worst val mean_fg_iou=%.4f at epoch %d", worst_score, worst_epoch)
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
