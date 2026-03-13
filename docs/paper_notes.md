# Learning with Explicit Shape Priors for Medical Image Segmentation

## 1. 这篇论文到底在做什么

这篇论文的核心不是做一个新的 loss，也不是做 atlas 配准，而是在 UNet 的 skip feature 上额外挂一组可学习的显式 shape priors。

作者认为现有 UNet 类方法有两个短板：

1. CNN 感受野有限，不容易建模器官/病灶的长程空间依赖。
2. 最终分割太依赖 segmentation head 里每类一个 prototype，表达能力不够，难以覆盖复杂形状变化。

所以他们提出了 `SPM (Shape Prior Module)`，把 `N` 个可学习 shape prior 通道当成额外的显式先验，并在编码器的多尺度 skip connection 上反复更新这些先验。

## 2. SPM 的两部分

### SUB: Self-Update Block

- 输入是原始 shape prior `So`
- 在 shape prior 的 `N` 个类别通道之间做 self-attention
- 作用是建模 inter-class relation 和 global context
- 输出是更粗粒度、偏全局的 `SG (global shape prior)`

### CUB: Cross-Update Block

- 输入是 skip feature `Fo` 和 `SG`
- 先把 `SG` 上采样到和 `Fo` 同尺度
- 再做 cross-attention，把 shape prior 注入到 feature
- 同时通过卷积从增强后的 feature 里提炼局部先验 `SL`
- 最终得到增强后的 feature `Fe` 和更新后的 shape prior `Se = SG + SL`

一句话概括：`SUB` 负责全局，`CUB` 负责局部和 feature 注入。

## 3. 论文里的 shape prior 不是 landmark

这点和你之前的 `SPGNet` 很不一样。

- `SPGNet` 主要是 landmark / contour 驱动
- 这篇 `Explicit-Shape-Priors` 用的是网络内部可学习的 `N x spatial_tokens` prior
- 它不是预先存好的点集，而是和网络一起训练出来的 attention-like shape representation

所以迁移到自定义数据集时，我们可以复用 `SPGNet` 的数据组织方式，但不能把 landmark 流程原样搬过来。

## 4. 代码里怎么对应论文

- `networks/*/unet.py`
  - 定义整体骨架，包含三层 `SPM`
  - `learnable_shape_prior = nn.Parameter(...)` 就是论文里的可学习显式先验

- `networks/*/SPM.py`
  - `self_update_block` 对应论文的 `SUB`
  - `cross_update_block` 对应论文的 `CUB`

- `BraTS_train.py / ACDC_train.py / VerSe_train.py`
  - 原作者给三种公开数据集分别写死了数据入口和 patch 配置

## 5. 这次迁移做了什么

为了按你之前 `SPGNet` 的迁移方式接自己的数据集，这个仓库额外补了：

1. `scripts/prepare_volume_dataset.py`
   - 把原始图像/标签按 split list 复制成 `train/val + images/labels` 的统一结构

2. `utils/volume_path_resolver.py`
   - 支持类似 `SPGNet` 的 dataset-root / split-root 解析

3. `dataloader/dataset_generic.py`
   - 直接读取自定义 3D 体数据
   - 支持 `.nii.gz/.nii/.mha/.mhd/.nrrd/.npy/.npz`

4. `train_custom.py`
   - 用原论文的 SPM 网络训练你的自定义数据集
   - `isotropic` 模式走 BraTS/VerSe 风格网络
   - `anisotropic` 模式走 ACDC 风格网络，适合厚层 z 轴

## 6. 使用时怎么选模式

- 数据 z 轴和 xy 分辨率接近，或者 patch 近似立方体：用 `--network_mode isotropic`
- 数据是厚层 MRI/CT，z 轴明显更稀：用 `--network_mode anisotropic`

## 7. 当前还需要你确认的唯一关键信息

你的数据集具体属于哪一种：

- 单通道还是多通道
- 标签原始值是不是连续的 `0..K-1`
- z 轴是否明显各向异性

这三点会决定 `--in_channels`、`--label_map` 和 `--network_mode` 的最终取值。
