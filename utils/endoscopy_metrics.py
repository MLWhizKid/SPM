from __future__ import annotations

import re

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedDiceLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        include_background: bool = False,
        smooth: float = 1e-5,
        class_weights: torch.Tensor | None = None,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.include_background = bool(include_background)
        self.smooth = float(smooth)
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float().clone())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        valid = target != self.ignore_index
        safe_target = target.clone()
        safe_target[~valid] = 0
        target_one_hot = F.one_hot(safe_target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        valid = valid.unsqueeze(1).float()

        probs = probs * valid
        target_one_hot = target_one_hot * valid
        if not self.include_background:
            probs = probs[:, 1:]
            target_one_hot = target_one_hot[:, 1:]

        dims = (0, 2, 3)
        intersection = torch.sum(probs * target_one_hot, dims)
        denominator = torch.sum(probs + target_one_hot, dims)
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        if self.class_weights is not None:
            weights = self.class_weights
            if not self.include_background:
                weights = weights[1:]
            weights = weights.to(device=dice.device, dtype=dice.dtype)
            weights = weights / weights.sum().clamp_min(1e-8)
            return 1.0 - torch.sum(dice * weights)
        return 1.0 - dice.mean()


class BoundaryLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        include_background: bool = False,
        theta0: int = 3,
        theta: int = 5,
        smooth: float = 1e-6,
        class_weights: torch.Tensor | None = None,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.include_background = bool(include_background)
        self.theta0 = int(theta0)
        self.theta = int(theta)
        self.smooth = float(smooth)
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float().clone())
        else:
            self.class_weights = None

    def _boundary_map(self, tensor: torch.Tensor, kernel_size: int) -> torch.Tensor:
        pad = max(int(kernel_size) // 2, 0)
        inv = 1.0 - tensor
        boundary = F.max_pool2d(inv, kernel_size=int(kernel_size), stride=1, padding=pad) - inv
        return boundary.clamp_min(0.0)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        valid = (target != self.ignore_index).unsqueeze(1).float()
        safe_target = target.clone()
        safe_target[target == self.ignore_index] = 0
        target_one_hot = F.one_hot(safe_target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        probs = probs * valid
        target_one_hot = target_one_hot * valid
        if not self.include_background:
            probs = probs[:, 1:]
            target_one_hot = target_one_hot[:, 1:]

        pred_boundary = self._boundary_map(probs, kernel_size=self.theta0)
        target_boundary = self._boundary_map(target_one_hot, kernel_size=self.theta0)

        pred_boundary_ext = F.max_pool2d(
            pred_boundary,
            kernel_size=int(self.theta),
            stride=1,
            padding=max(int(self.theta) // 2, 0),
        )
        target_boundary_ext = F.max_pool2d(
            target_boundary,
            kernel_size=int(self.theta),
            stride=1,
            padding=max(int(self.theta) // 2, 0),
        )

        dims = (0, 2, 3)
        precision = (pred_boundary * target_boundary_ext).sum(dims) / pred_boundary.sum(dims).clamp_min(self.smooth)
        recall = (pred_boundary_ext * target_boundary).sum(dims) / target_boundary.sum(dims).clamp_min(self.smooth)
        bf1 = (2.0 * precision * recall + self.smooth) / (precision + recall + self.smooth)

        if self.class_weights is not None:
            weights = self.class_weights
            if not self.include_background:
                weights = weights[1:]
            weights = weights.to(device=bf1.device, dtype=bf1.dtype)
            weights = weights / weights.sum().clamp_min(1e-8)
            return 1.0 - torch.sum(bf1 * weights)
        return 1.0 - bf1.mean()


def sanitize_metric_suffix(name: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower())
    name = name.strip("_")
    return name or "class"


def get_metric_suffix(class_idx: int, class_names: list[str] | None = None) -> str:
    if class_names is not None and 0 <= int(class_idx) < len(class_names):
        return sanitize_metric_suffix(class_names[int(class_idx)])
    return str(int(class_idx))


def update_confusion_stats(
    true_positive: torch.Tensor,
    false_positive: torch.Tensor,
    false_negative: torch.Tensor,
    logits: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int,
) -> None:
    pred = torch.argmax(logits, dim=1)
    valid = target != int(ignore_index)
    pred = pred[valid]
    target = target[valid]

    for cls in range(1, int(num_classes)):
        pred_cls = pred == cls
        target_cls = target == cls
        true_positive[cls] += float((pred_cls & target_cls).sum().item())
        false_positive[cls] += float((pred_cls & ~target_cls).sum().item())
        false_negative[cls] += float((~pred_cls & target_cls).sum().item())


def summarize_segmentation_stats(
    true_positive: torch.Tensor,
    false_positive: torch.Tensor,
    false_negative: torch.Tensor,
    num_classes: int,
    class_names: list[str] | None = None,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    fg_ious = []
    fg_precisions = []

    for cls in range(1, int(num_classes)):
        suffix = get_metric_suffix(cls, class_names=class_names)
        tp = float(true_positive[cls].item())
        fp = float(false_positive[cls].item())
        fn = float(false_negative[cls].item())

        iou_den = tp + fp + fn
        precision_den = tp + fp
        iou = tp / iou_den if iou_den > 0 else 0.0
        precision = tp / precision_den if precision_den > 0 else 0.0

        metrics[f"iou_{suffix}"] = float(iou)
        metrics[f"precision_{suffix}"] = float(precision)

        if iou_den > 0:
            fg_ious.append(float(iou))
        if precision_den > 0:
            fg_precisions.append(float(precision))

    metrics["mean_fg_iou"] = float(sum(fg_ious) / max(len(fg_ious), 1))
    metrics["mean_fg_precision"] = float(sum(fg_precisions) / max(len(fg_precisions), 1))
    return metrics


def summarize_single_sample_stats(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int,
    class_names: list[str] | None = None,
) -> dict[str, float]:
    if pred.ndim != 2 or target.ndim != 2:
        raise ValueError("pred and target must be 2D tensors for single-sample stats")
    pred = pred.long()
    target = target.long()
    valid = target != int(ignore_index)
    pred = pred[valid]
    target = target[valid]

    true_positive = torch.zeros(int(num_classes), dtype=torch.float64)
    false_positive = torch.zeros(int(num_classes), dtype=torch.float64)
    false_negative = torch.zeros(int(num_classes), dtype=torch.float64)

    for cls in range(1, int(num_classes)):
        pred_cls = pred == cls
        target_cls = target == cls
        true_positive[cls] = float((pred_cls & target_cls).sum().item())
        false_positive[cls] = float((pred_cls & ~target_cls).sum().item())
        false_negative[cls] = float((~pred_cls & target_cls).sum().item())

    metrics = summarize_segmentation_stats(
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        num_classes=int(num_classes),
        class_names=class_names,
    )
    if int(num_classes) > 2:
        suffixes = [get_metric_suffix(idx, class_names=class_names) for idx in range(1, int(num_classes))]
        per_class_ious = [metrics.get(f"iou_{suffix}", 0.0) for suffix in suffixes]
        if per_class_ious:
            metrics["min_two_iou"] = float(min(per_class_ious))
            metrics["max_two_iou"] = float(max(per_class_ious))
            metrics["class_gap_iou"] = float(max(per_class_ious) - min(per_class_ious))
    return metrics


def prior_diversity_loss(shape_prior: torch.Tensor) -> torch.Tensor:
    prior = shape_prior.squeeze(0)
    if prior.ndim != 2 or prior.size(0) <= 1:
        return shape_prior.new_tensor(0.0)
    prior = F.normalize(prior, dim=1, eps=1e-6)
    sim = torch.matmul(prior, prior.t())
    eye = torch.eye(sim.size(0), device=sim.device, dtype=sim.dtype)
    off_diag = sim - eye
    return (off_diag ** 2).mean()
