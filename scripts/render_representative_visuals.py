from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataloader.dataset_endoscopy import EndoscopyFoldDataset
from networks.Endoscopy2D.spm2d_resnet import EndoscopySPMNet
from train_endoscopy_2d import get_class_colors, make_visual_panel
from utils.endoscopy_metrics import (
    MaskedDiceLoss,
    get_metric_suffix,
    prior_diversity_loss,
    summarize_segmentation_stats,
    summarize_single_sample_stats,
    update_confusion_stats,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render representative best/worst validation visuals for one checkpoint")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, default="")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--mode", type=str, choices=["best", "worst"], required=True)
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=0)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_float_list(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, list):
        return [float(item) for item in value]
    items = []
    for token in str(value).split(","):
        token = token.strip()
        if token:
            items.append(float(token))
    return items


def normalize_class_names(value: Any, num_classes: int) -> list[str]:
    if isinstance(value, list):
        names = [str(item).strip() for item in value if str(item).strip()]
    else:
        names = [token.strip() for token in str(value).split(",") if token.strip()]
    if not names:
        names = ["background"] + [f"class_{idx}" for idx in range(1, int(num_classes))]
    while len(names) < int(num_classes):
        names.append(f"class_{len(names)}")
    return names[: int(num_classes)]


def build_dataset(config: dict[str, Any]) -> EndoscopyFoldDataset:
    return EndoscopyFoldDataset(
        data_root=config["data_root"],
        fold=int(config["fold"]),
        split="val",
        out_size=tuple(int(v) for v in config["img_size"]),
        temporal_context=int(config["context_frames"]),
        label_map={int(k): int(v) for k, v in dict(config["label_map"]).items()},
        ignore_outside_fov=bool(int(config.get("ignore_outside_fov", 1))),
        ignore_index=int(config.get("ignore_index", 255)),
        fov_threshold=int(config.get("fov_threshold", 5)),
        augment=False,
    )


def build_model(config: dict[str, Any], dataset: EndoscopyFoldDataset, device: torch.device) -> nn.Module:
    model = EndoscopySPMNet(
        in_channels=dataset.in_channels,
        num_classes=int(config["num_classes"]),
        image_size=tuple(int(v) for v in config["img_size"]),
        pretrained_encoder=bool(int(config.get("pretrained_encoder", 0))),
        num_heads=int(config.get("num_heads", 4)),
        hidden_size=int(config.get("hidden_size", 1024)),
    ).to(device)
    return model


def build_losses(config: dict[str, Any], device: torch.device) -> tuple[nn.Module, nn.Module]:
    num_classes = int(config["num_classes"])
    ignore_index = int(config.get("ignore_index", 255))
    ce_weights = parse_float_list(config.get("computed_ce_weights") or config.get("ce_weights"))
    dice_weights = parse_float_list(config.get("computed_dice_weights") or config.get("dice_weights"))

    ce_tensor = None
    if ce_weights:
        ce_tensor = torch.tensor(ce_weights, dtype=torch.float32, device=device)
    dice_tensor = None
    if dice_weights:
        dice_tensor = torch.tensor(dice_weights, dtype=torch.float32, device=device)

    ce_loss = nn.CrossEntropyLoss(weight=ce_tensor, ignore_index=ignore_index)
    dice_loss = MaskedDiceLoss(
        num_classes=num_classes,
        ignore_index=ignore_index,
        include_background=False,
        class_weights=dice_tensor,
    )
    return ce_loss, dice_loss


def load_checkpoint(model: nn.Module, checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location=device)
    state_dict = payload.get("model", payload)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return payload


def compute_epoch_and_sample_stats(
    model: nn.Module,
    dataset: EndoscopyFoldDataset,
    batch_size: int,
    ce_loss: nn.Module,
    dice_loss: nn.Module,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    loader = DataLoader(
        dataset,
        batch_size=max(int(batch_size), 1),
        shuffle=False,
        num_workers=int(config.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )

    num_classes = int(config["num_classes"])
    ignore_index = int(config.get("ignore_index", 255))
    ce_lambda = float(config.get("ce_lambda", 1.0))
    dice_lambda = float(config.get("dice_lambda", 1.0))
    prior_lambda = float(config.get("prior_diversity_lambda", 1e-3))
    class_names = normalize_class_names(config.get("class_names", ""), num_classes)

    losses = {"loss": 0.0, "loss_ce": 0.0, "loss_dice": 0.0, "loss_prior": 0.0}
    true_positive = torch.zeros(num_classes, dtype=torch.float64)
    false_positive = torch.zeros(num_classes, dtype=torch.float64)
    false_negative = torch.zeros(num_classes, dtype=torch.float64)
    sample_rows: list[dict[str, Any]] = []
    steps = 0
    sample_offset = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device=device, dtype=torch.float32, non_blocking=True)
            labels = batch["label"].to(device=device, dtype=torch.long, non_blocking=True)
            logits = model(images)

            loss_ce = ce_loss(logits, labels)
            loss_dice = dice_loss(logits, labels)
            shape_prior = model.get_shape_prior() if not isinstance(model, nn.DataParallel) else model.module.get_shape_prior()
            loss_prior = prior_lambda * prior_diversity_loss(shape_prior)
            loss = ce_lambda * loss_ce + dice_lambda * loss_dice + loss_prior

            losses["loss"] += float(loss.item())
            losses["loss_ce"] += float(loss_ce.item())
            losses["loss_dice"] += float(loss_dice.item())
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

            preds = torch.argmax(logits, dim=1).cpu()
            labels_cpu = labels.detach().cpu()
            for idx in range(int(preds.size(0))):
                sample_metrics = summarize_single_sample_stats(
                    pred=preds[idx],
                    target=labels_cpu[idx],
                    num_classes=num_classes,
                    ignore_index=ignore_index,
                    class_names=class_names,
                )
                row = {
                    "dataset_index": int(sample_offset + idx),
                    "case_name": batch["case_name"][idx],
                    **{key: float(value) for key, value in sample_metrics.items()},
                }
                sample_rows.append(row)

            sample_offset += int(preds.size(0))
            steps += 1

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
    return losses, sample_rows


def build_selectors(mode: str, top_k: int) -> list[tuple[str, str, bool]]:
    top_k = max(int(top_k), 1)
    if str(mode).strip().lower() == "best":
        selectors = [
            ("best_mean_fg_iou", "mean_fg_iou", True),
            ("best_iou_sella", "iou_sella", True),
            ("best_iou_clival_recess", "iou_clival_recess", True),
            ("best_balanced_iou", "min_two_iou", True),
        ]
    else:
        selectors = [
            ("worst_mean_fg_iou", "mean_fg_iou", False),
            ("worst_iou_sella", "iou_sella", False),
            ("worst_iou_clival_recess", "iou_clival_recess", False),
            ("worst_balanced_iou", "min_two_iou", False),
        ]
    return selectors[:top_k]


def choose_representatives(sample_rows: list[dict[str, Any]], selectors: list[tuple[str, str, bool]]) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    used_indices: set[int] = set()
    for selection_name, metric_key, descending in selectors:
        ranked = sorted(
            sample_rows,
            key=lambda row: (float(row.get(metric_key, 0.0)), float(row.get("mean_fg_iou", 0.0))),
            reverse=bool(descending),
        )
        candidate = None
        for row in ranked:
            if int(row["dataset_index"]) not in used_indices:
                candidate = row
                break
        if candidate is None and ranked:
            candidate = ranked[0]
        if candidate is None:
            continue
        chosen.append(
            {
                "selection_name": selection_name,
                "selection_metric": metric_key,
                **candidate,
            }
        )
        used_indices.add(int(candidate["dataset_index"]))
    return chosen


def build_visual_metric_lines(
    tag: str,
    epoch: int,
    epoch_metrics: dict[str, float],
    selection: dict[str, Any],
) -> list[str]:
    line1 = (
        f"{tag} | epoch {int(epoch)} | epoch mean IoU {float(epoch_metrics.get('mean_fg_iou', 0.0)) * 100.0:.2f} | "
        f"epoch mean precision {float(epoch_metrics.get('mean_fg_precision', 0.0)) * 100.0:.2f}"
    )
    line2 = (
        f"selector: {str(selection['selection_name']).replace('_', ' ')} | "
        f"case: {selection['case_name']} | sample mean IoU {float(selection.get('mean_fg_iou', 0.0)) * 100.0:.2f}"
    )
    line3 = (
        f"sample IoU: sella {float(selection.get('iou_sella', 0.0)) * 100.0:.2f} | "
        f"clival recess {float(selection.get('iou_clival_recess', 0.0)) * 100.0:.2f}"
    )
    line4 = (
        f"sample Precision: sella {float(selection.get('precision_sella', 0.0)) * 100.0:.2f} | "
        f"clival recess {float(selection.get('precision_clival_recess', 0.0)) * 100.0:.2f} | "
        f"mean {float(selection.get('mean_fg_precision', 0.0)) * 100.0:.2f}"
    )
    return [line1, line2, line3, line4]


def render_sample_visual(
    model: nn.Module,
    dataset: EndoscopyFoldDataset,
    selection: dict[str, Any],
    tag: str,
    epoch: int,
    epoch_metrics: dict[str, float],
    class_names: list[str],
    ignore_index: int,
    class_colors: dict[int, tuple[int, int, int]],
    device: torch.device,
    target_dir: Path,
) -> None:
    sample = dataset[int(selection["dataset_index"])]
    image_batch = sample["image"].unsqueeze(0).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        pred = torch.argmax(model(image_batch), dim=1)[0].detach().cpu()

    panel = make_visual_panel(
        sample={
            "case_name": sample["case_name"],
            "image": sample["image"],
            "label": sample["label"],
            "pred": pred,
            "valid_mask": sample["valid_mask"],
        },
        context_frames=int(dataset.temporal_context),
        class_names=class_names,
        ignore_index=ignore_index,
        class_colors=class_colors,
        metric_lines=build_visual_metric_lines(tag=tag, epoch=epoch, epoch_metrics=epoch_metrics, selection=selection),
    )
    filename = f"{selection['selection_name']}__{Path(str(sample['case_name'])).stem}.png"
    cv2.imwrite(str(target_dir / filename), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))


def save_representatives(
    run_dir: Path,
    tag: str,
    mode: str,
    checkpoint_path: Path,
    payload: dict[str, Any],
    epoch_metrics: dict[str, float],
    representatives: list[dict[str, Any]],
    dataset: EndoscopyFoldDataset,
    model: nn.Module,
    class_names: list[str],
    ignore_index: int,
    class_colors: dict[int, tuple[int, int, int]],
    device: torch.device,
) -> None:
    parent = run_dir / "epoch_visuals"
    parent.mkdir(parents=True, exist_ok=True)
    target_dir = parent / tag
    backup_dir = parent / f"{tag}_previous_random_samples"
    if target_dir.exists():
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        shutil.move(str(target_dir), str(backup_dir))
    target_dir.mkdir(parents=True, exist_ok=True)

    for selection in representatives:
        render_sample_visual(
            model=model,
            dataset=dataset,
            selection=selection,
            tag=tag,
            epoch=int(payload.get("epoch", 0)),
            epoch_metrics=epoch_metrics,
            class_names=class_names,
            ignore_index=ignore_index,
            class_colors=class_colors,
            device=device,
            target_dir=target_dir,
        )

    summary = {
        "tag": tag,
        "mode": mode,
        "epoch": int(payload.get("epoch", 0)),
        "checkpoint_path": str(checkpoint_path),
        "val_metrics": {key: float(value) for key, value in epoch_metrics.items()},
        "representatives": [
            {
                key: (float(value) if isinstance(value, (int, float)) else value)
                for key, value in selection.items()
            }
            for selection in representatives
        ],
        "num_images": len(representatives),
    }
    (target_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    config = load_json(run_dir / "config.json")
    checkpoint_path = Path(args.checkpoint_path).resolve() if str(args.checkpoint_path).strip() else (
        run_dir / ("best_model.pth" if str(args.mode).strip().lower() == "best" else "worst_model.pth")
    )
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    tag = str(args.tag).strip() or ("best_epoch" if str(args.mode).strip().lower() == "best" else "worst_epoch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_dataset(config)
    class_names = normalize_class_names(config.get("class_names", ""), int(config["num_classes"]))
    ignore_index = int(config.get("ignore_index", 255))
    class_colors = get_class_colors(int(config["num_classes"]))
    model = build_model(config=config, dataset=dataset, device=device)
    payload = load_checkpoint(model=model, checkpoint_path=checkpoint_path, device=device)
    ce_loss, dice_loss = build_losses(config=config, device=device)
    batch_size = int(args.batch_size) if int(args.batch_size) > 0 else max(1, min(int(config.get("batch_size", 2)), 4))
    epoch_metrics, sample_rows = compute_epoch_and_sample_stats(
        model=model,
        dataset=dataset,
        batch_size=batch_size,
        ce_loss=ce_loss,
        dice_loss=dice_loss,
        config=config,
        device=device,
    )
    representatives = choose_representatives(
        sample_rows=sample_rows,
        selectors=build_selectors(mode=args.mode, top_k=int(args.top_k)),
    )
    save_representatives(
        run_dir=run_dir,
        tag=tag,
        mode=args.mode,
        checkpoint_path=checkpoint_path,
        payload=payload,
        epoch_metrics=epoch_metrics,
        representatives=representatives,
        dataset=dataset,
        model=model,
        class_names=class_names,
        ignore_index=ignore_index,
        class_colors=class_colors,
        device=device,
    )
    print(f"Representative visuals written to: {run_dir / 'epoch_visuals' / tag}")


if __name__ == "__main__":
    main()
