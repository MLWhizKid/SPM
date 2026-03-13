from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class DiceLoss(nn.Module):
    def __init__(self, num_classes: int, include_background: bool = False, smooth: float = 1e-5):
        super().__init__()
        self.num_classes = int(num_classes)
        self.include_background = bool(include_background)
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        target_one_hot = F.one_hot(target.long(), num_classes=self.num_classes).permute(0, 4, 1, 2, 3).float()
        if not self.include_background:
            probs = probs[:, 1:]
            target_one_hot = target_one_hot[:, 1:]

        dims = (0, 2, 3, 4)
        intersection = torch.sum(probs * target_one_hot, dims)
        denominator = torch.sum(probs + target_one_hot, dims)
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice.mean()


def compute_mean_foreground_dice(
    logits: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    include_background: bool = False,
    smooth: float = 1e-5,
) -> float:
    pred = torch.argmax(logits, dim=1)
    pred_one_hot = F.one_hot(pred.long(), num_classes=num_classes).permute(0, 4, 1, 2, 3).float()
    target_one_hot = F.one_hot(target.long(), num_classes=num_classes).permute(0, 4, 1, 2, 3).float()
    if not include_background:
        pred_one_hot = pred_one_hot[:, 1:]
        target_one_hot = target_one_hot[:, 1:]

    dims = (0, 2, 3, 4)
    intersection = torch.sum(pred_one_hot * target_one_hot, dims)
    denominator = torch.sum(pred_one_hot + target_one_hot, dims)
    dice = (2.0 * intersection + smooth) / (denominator + smooth)
    return float(dice.mean().item())


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = bool(deterministic)
    cudnn.benchmark = not bool(deterministic)


def _setup_logging(out_dir: Path) -> logging.Logger:
    logger = logging.getLogger("custom_train")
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


def _epoch_pass(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    ce_loss: nn.Module,
    dice_loss: nn.Module,
    device: torch.device,
    num_classes: int,
    ce_lambda: float,
    dice_lambda: float,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    stats = {
        "loss": 0.0,
        "loss_ce": 0.0,
        "loss_dice": 0.0,
        "mean_dice": 0.0,
    }

    for batch in loader:
        images = batch["image"].to(device=device, dtype=torch.float32, non_blocking=True)
        labels = batch["label"].to(device=device, dtype=torch.long, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss_ce = ce_loss(logits, labels)
            loss_dice = dice_loss(logits, labels)
            loss = ce_lambda * loss_ce + dice_lambda * loss_dice
            if is_train:
                loss.backward()
                optimizer.step()

        stats["loss"] += float(loss.item())
        stats["loss_ce"] += float(loss_ce.item())
        stats["loss_dice"] += float(loss_dice.item())
        stats["mean_dice"] += compute_mean_foreground_dice(
            logits=logits.detach(),
            target=labels,
            num_classes=num_classes,
            include_background=False,
        )

    num_batches = max(1, len(loader))
    for key in stats:
        stats[key] /= num_batches
    return stats


def run_training(
    args,
    model: nn.Module,
    train_set,
    val_set,
    out_dir: Path,
    label_map: dict[int, int],
    raw_unique: list[int],
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = _setup_logging(out_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(seed=int(args.seed), deterministic=bool(args.deterministic))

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

    model = model.to(device)
    if int(args.n_gpu) > 1 and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    class_weights = None
    if getattr(args, "ce_weights", None):
        class_weights = torch.tensor(args.ce_weights, dtype=torch.float32, device=device)
    ce_loss = nn.CrossEntropyLoss(weight=class_weights)
    dice_loss = DiceLoss(
        num_classes=int(args.num_classes),
        include_background=bool(args.dice_include_background),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    scheduler = None
    if str(args.scheduler).strip().lower() == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(args.epochs)))

    config_dump = {
        key: value
        for key, value in vars(args).items()
        if isinstance(value, (str, int, float, bool, list))
    }
    config_dump["label_map"] = {str(key): int(value) for key, value in label_map.items()}
    config_dump["raw_unique"] = raw_unique
    config_dump["train_samples"] = len(train_set)
    config_dump["val_samples"] = len(val_set)
    (out_dir / "config.json").write_text(json.dumps(config_dump, indent=2), encoding="utf-8")

    logger.info(f"Device: {device}")
    logger.info(f"Train samples: {len(train_set)} | Val samples: {len(val_set)}")
    logger.info(f"In channels: {train_set.in_channels} | Num classes: {args.num_classes}")
    logger.info(f"Label map: raw_unique={raw_unique} -> mapping={label_map}")

    history: list[dict[str, float | int]] = []
    best_dice = -1.0
    best_epoch = 0

    for epoch in range(1, int(args.epochs) + 1):
        train_stats = _epoch_pass(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            ce_loss=ce_loss,
            dice_loss=dice_loss,
            device=device,
            num_classes=int(args.num_classes),
            ce_lambda=float(args.ce_lambda),
            dice_lambda=float(args.dice_lambda),
        )
        val_stats = _epoch_pass(
            model=model,
            loader=val_loader,
            optimizer=None,
            ce_loss=ce_loss,
            dice_loss=dice_loss,
            device=device,
            num_classes=int(args.num_classes),
            ce_lambda=float(args.ce_lambda),
            dice_lambda=float(args.dice_lambda),
        )

        if scheduler is not None:
            scheduler.step()

        lr_value = float(optimizer.param_groups[0]["lr"])
        record = {
            "epoch": epoch,
            "lr": lr_value,
            "train_loss": train_stats["loss"],
            "train_dice": train_stats["mean_dice"],
            "val_loss": val_stats["loss"],
            "val_dice": val_stats["mean_dice"],
        }
        history.append(record)
        logger.info(
            "epoch %d/%d lr=%.6f train_loss=%.4f train_dice=%.4f val_loss=%.4f val_dice=%.4f",
            epoch,
            int(args.epochs),
            lr_value,
            train_stats["loss"],
            train_stats["mean_dice"],
            val_stats["loss"],
            val_stats["mean_dice"],
        )

        state_dict = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
        last_payload = {
            "epoch": epoch,
            "model": state_dict,
            "optimizer": optimizer.state_dict(),
            "best_dice": best_dice,
            "args": config_dump,
        }
        torch.save(last_payload, out_dir / "last_model.pth")

        if val_stats["mean_dice"] > best_dice:
            best_dice = float(val_stats["mean_dice"])
            best_epoch = epoch
            best_payload = dict(last_payload)
            best_payload["best_dice"] = best_dice
            torch.save(best_payload, out_dir / "best_model.pth")

    history_payload = {
        "best_dice": best_dice,
        "best_epoch": best_epoch,
        "history": history,
    }
    (out_dir / "history.json").write_text(json.dumps(history_payload, indent=2), encoding="utf-8")
    logger.info("Best val dice: %.4f at epoch %d", best_dice, best_epoch)
