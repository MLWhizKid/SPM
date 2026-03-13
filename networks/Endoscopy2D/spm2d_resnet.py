from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchvision.models import ResNet34_Weights, resnet34
except Exception:  # pragma: no cover
    ResNet34_Weights = None
    from torchvision.models import resnet34


def _adapt_input_conv(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    if conv.in_channels == in_channels:
        return conv

    new_conv = nn.Conv2d(
        in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=False,
    )
    with torch.no_grad():
        if in_channels == 1:
            new_conv.weight.copy_(conv.weight.mean(dim=1, keepdim=True))
        elif in_channels > 3:
            repeat = math.ceil(in_channels / 3)
            expanded = conv.weight.repeat(1, repeat, 1, 1)[:, :in_channels]
            expanded = expanded * (3.0 / float(in_channels))
            new_conv.weight.copy_(expanded)
        else:
            new_conv.weight[:, :in_channels].copy_(conv.weight[:, :in_channels])
            if in_channels < 3:
                mean_weight = conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight[:, in_channels:].copy_(mean_weight.repeat(1, 3 - in_channels, 1, 1))
    return new_conv


@dataclass(frozen=True)
class SPM2DConfig:
    n_classes: int
    prior_h: int
    prior_w: int
    num_heads: int = 4
    hidden_size: int = 1024
    dropout_rate: float = 0.1
    attention_dropout_rate: float = 0.0

    @property
    def n_patches(self) -> int:
        return int(self.prior_h * self.prior_w)


def swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


ACT2FN = {
    "gelu": torch.nn.functional.gelu,
    "relu": torch.nn.functional.relu,
    "swish": swish,
}


class Attention(nn.Module):
    def __init__(self, config: SPM2DConfig):
        super().__init__()
        if config.n_patches % config.num_heads != 0:
            raise ValueError(
                f"n_patches={config.n_patches} must be divisible by num_heads={config.num_heads}"
            )
        self.num_attention_heads = config.num_heads
        self.attention_head_size = int(config.n_patches / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.n_patches, config.n_patches)
        self.key = nn.Linear(config.n_patches, config.n_patches)
        self.value = nn.Linear(config.n_patches, config.n_patches)
        self.out = nn.Linear(config.n_patches, config.n_patches)
        self.attn_dropout = nn.Dropout(config.attention_dropout_rate)
        self.proj_dropout = nn.Dropout(config.attention_dropout_rate)
        self.softmax = nn.Softmax(dim=-1)
        self.position_embeddings = nn.Parameter(
            torch.randn(1, self.num_attention_heads, config.n_classes, config.n_classes)
        )

    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        new_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        query_layer = self.transpose_for_scores(self.query(hidden_states))
        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores + self.position_embeddings
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        context_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*context_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)
        return attention_output


class Mlp(nn.Module):
    def __init__(self, config: SPM2DConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.n_patches, config.hidden_size)
        self.fc2 = nn.Linear(config.hidden_size, config.n_patches)
        self.act_fn = ACT2FN["gelu"]
        self.dropout = nn.Dropout(config.dropout_rate)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, config: SPM2DConfig):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.n_patches, eps=1e-6)
        self.ffn_norm = nn.LayerNorm(config.n_patches, eps=1e-6)
        self.ffn = Mlp(config)
        self.attn = Attention(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attention_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class SelfUpdateBlock2D(nn.Module):
    def __init__(self, config: SPM2DConfig, num_layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList(Block(config) for _ in range(num_layers))
        self.encoder_norm = nn.LayerNorm(config.n_patches, eps=1e-6)

    def forward(self, refined_shape_prior: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            refined_shape_prior = layer(refined_shape_prior)
        return self.encoder_norm(refined_shape_prior)


class CrossUpdateBlock2D(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.n_classes = int(n_classes)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, refined_shape_prior: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        class_feature = torch.matmul(
            feature.flatten(2),
            refined_shape_prior.flatten(2).transpose(-1, -2),
        )
        class_feature = class_feature / math.sqrt(self.n_classes)
        class_feature = self.softmax(class_feature)
        class_feature = torch.einsum("bcn,bnhw->bchw", class_feature, refined_shape_prior)
        return feature + class_feature


class Conv2dBN(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int = 0):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
        )


class Conv2dReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int = 0):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ResidualConvBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = Conv2dReLU(in_channels, out_channels, kernel_size=1, padding=0)
        self.conv2 = Conv2dReLU(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = Conv2dBN(in_channels, out_channels, kernel_size=1, padding=0)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        x = self.conv1(x)
        x = self.conv2(x)
        return self.relu(x + identity)


class SPM2D(nn.Module):
    def __init__(self, config: SPM2DConfig, in_channels: int, scale: int):
        super().__init__()
        self.scale = int(scale)
        self.prior_h = int(config.prior_h)
        self.prior_w = int(config.prior_w)
        self.sub = SelfUpdateBlock2D(config)
        self.cub = CrossUpdateBlock2D(config.n_classes)
        self.resblock1 = ResidualConvBlock2D(in_channels, in_channels)
        self.resblock2 = ResidualConvBlock2D(in_channels, in_channels)
        self.resblock3 = ResidualConvBlock2D(in_channels, config.n_classes)

    def forward(self, feature: torch.Tensor, refined_shape_prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, n_classes, _ = refined_shape_prior.size()
        refined_shape_prior = self.sub(refined_shape_prior)
        previous_class_center = refined_shape_prior
        shape_map = refined_shape_prior.view(batch_size, n_classes, self.prior_h, self.prior_w)
        if self.scale != 1:
            shape_map = F.interpolate(shape_map, scale_factor=self.scale, mode="bilinear", align_corners=False)

        feature = self.resblock1(feature)
        feature = self.resblock2(feature)
        class_feature = self.cub(shape_map, feature)

        local_prior = self.resblock3(class_feature)
        if self.scale != 1:
            local_prior = F.interpolate(
                local_prior,
                size=(self.prior_h, self.prior_w),
                mode="bilinear",
                align_corners=False,
            )
        refined_shape_prior = local_prior.flatten(2) + previous_class_center
        return class_feature, refined_shape_prior


class DecoderBlock2D(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        merged_channels = in_channels + skip_channels
        self.conv1 = Conv2dReLU(merged_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = Conv2dReLU(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip_proj = Conv2dBN(merged_channels, out_channels, kernel_size=1, padding=0)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        identity = self.skip_proj(x)
        x = self.conv1(x)
        x = self.conv2(x)
        return self.relu(x + identity)


class EndoscopySPMNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        image_size: tuple[int, int],
        pretrained_encoder: bool = False,
        num_heads: int = 4,
        hidden_size: int = 1024,
    ):
        super().__init__()
        image_h, image_w = int(image_size[0]), int(image_size[1])
        if image_h % 32 != 0 or image_w % 32 != 0:
            raise ValueError(f"image_size={image_size} must be divisible by 32 for EndoscopySPMNet")

        weights = None
        if pretrained_encoder and ResNet34_Weights is not None:
            weights = ResNet34_Weights.DEFAULT

        try:
            encoder = resnet34(weights=weights)
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"Falling back to randomly initialized resnet34 because pretrained load failed: {exc}")
            encoder = resnet34(weights=None)

        encoder.conv1 = _adapt_input_conv(encoder.conv1, in_channels)
        self.conv1 = encoder.conv1
        self.bn1 = encoder.bn1
        self.relu = encoder.relu
        self.maxpool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4

        prior_h = image_h // 32
        prior_w = image_w // 32
        spm_config = SPM2DConfig(
            n_classes=int(num_classes),
            prior_h=prior_h,
            prior_w=prior_w,
            num_heads=int(num_heads),
            hidden_size=int(hidden_size),
        )

        self.spm1 = SPM2D(spm_config, in_channels=256, scale=2)
        self.spm2 = SPM2D(spm_config, in_channels=128, scale=4)
        self.spm3 = SPM2D(spm_config, in_channels=64, scale=8)
        self.learnable_shape_prior = nn.Parameter(torch.randn(1, int(num_classes), spm_config.n_patches))

        self.decoder1 = DecoderBlock2D(in_channels=512, skip_channels=256, out_channels=256)
        self.decoder2 = DecoderBlock2D(in_channels=256, skip_channels=128, out_channels=128)
        self.decoder3 = DecoderBlock2D(in_channels=128, skip_channels=64, out_channels=64)
        self.decoder4 = DecoderBlock2D(in_channels=64, skip_channels=64, out_channels=64)
        self.segmentation_head = nn.Sequential(
            Conv2dReLU(64, 64, kernel_size=3, padding=1),
            nn.Conv2d(64, int(num_classes), kernel_size=1),
        )

    def get_shape_prior(self) -> torch.Tensor:
        return self.learnable_shape_prior

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        stem = self.relu(self.bn1(self.conv1(x)))   # 1/2
        x = self.maxpool(stem)                      # 1/4
        e1 = self.layer1(x)                         # 1/4
        e2 = self.layer2(e1)                        # 1/8
        e3 = self.layer3(e2)                        # 1/16
        bottleneck = self.layer4(e3)                # 1/32

        refined_shape_prior = self.learnable_shape_prior.repeat(batch_size, 1, 1)
        class_feature1, refined_shape_prior = self.spm1(e3, refined_shape_prior)
        x = self.decoder1(bottleneck, class_feature1)

        class_feature2, refined_shape_prior = self.spm2(e2, refined_shape_prior)
        x = self.decoder2(x, class_feature2)

        class_feature3, refined_shape_prior = self.spm3(e1, refined_shape_prior)
        x = self.decoder3(x, class_feature3)

        x = self.decoder4(x, stem)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.segmentation_head(x)
