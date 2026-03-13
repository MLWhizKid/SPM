# SPM

This repository starts from the official implementation of [Learning with Explicit Shape Priors for Medical Image Segmentation](https://arxiv.org/abs/2303.17967) and now contains two adaptation paths:

- the original 3D medical-volume code path
- a new 2D endoscopy path tailored to `E:\Dataset\haoming_data_sharing`

## Why 2D For This Dataset

Your current endoscopy dataset is not a true 3D volume dataset.

- images are `RGB` endoscopy frames
- masks are `2D` PNG labels
- there is no anatomical voxel depth axis like BraTS / ACDC / VerSe
- the data is video-like, not volumetric

So a direct 3D port would spend model capacity on a fake depth dimension.

For this dataset, a better medical fit is:

1. keep the paper's explicit shape-prior idea
2. move the network backbone to 2D
3. use the fact that the data comes from videos by stacking neighboring labeled frames as temporal context
4. ignore the non-anatomical black region outside the endoscope field of view during loss computation

## Paper Idea Preserved In 2D

The core paper idea is still kept:

- `SUB (Self-Update Block)` models class-wise global shape-prior relations
- `CUB (Cross-Update Block)` injects refined priors back into skip features and adds local structural detail

What changed is the backbone:

- `3D Conv / 3D upsample / 3D feature map` -> `2D Conv / 2D upsample / 2D feature map`

The new 2D model is in:

- `networks/Endoscopy2D/spm2d_resnet.py`

## New Endoscopy 2D Pipeline

### Directly uses your current dataset layout

It reads:

- `images/labeled_images/*.png`
- `masks_sella_clival_recess/*.png`
- `data_splitting/fold{1..5}/*.xlsx`

So you do not need to manually reorganize the current `haoming_data_sharing` folder before training.

### Medically motivated changes

- `2D RGB encoder`
  - better aligned with endoscopy image formation

- `temporal context stacking`
  - default uses previous/current/next labeled frame from the same video prefix
  - this gives extra continuity without pretending the data is a 3D volume

- `field-of-view masking`
  - pixels outside the endoscope view are ignored in the loss
  - this prevents the black border from dominating the background class

- `label remap`
  - default remaps `0,120,240 -> 0,1,2`

- `shape-prior diversity regularization`
  - helps avoid different prior channels collapsing into the same activation region

## Train The 2D Endoscopy Model

Example:

```bash
python train_endoscopy_2d.py ^
  --data_root E:\Dataset\haoming_data_sharing ^
  --fold 1 ^
  --out_dir .\runs\endoscopy_fold1 ^
  --img_size 384 640 ^
  --context_frames 3 ^
  --label_map 0:0,120:1,240:2 ^
  --ignore_outside_fov 1 ^
  --epochs 60 ^
  --batch_size 4
```

With Weights & Biases logging:

```bash
python train_endoscopy_2d.py ^
  --data_root E:\Dataset\haoming_data_sharing ^
  --fold 1 ^
  --out_dir .\runs\endoscopy_fold1_ctx3 ^
  --img_size 384 640 ^
  --context_frames 3 ^
  --epochs 60 ^
  --batch_size 4 ^
  --use_wandb 1 ^
  --wandb_project SPM ^
  --wandb_run_name fold1_ctx3
```

Useful options:

- `--context_frames 3`
  - recommended for this dataset
  - stacks neighboring RGB frames, so input channels become `9`

- `--ignore_outside_fov 1`
  - recommended
  - ignores the black circular border region during training loss

- `--auto_ce_weights 1`
  - enabled by default
  - estimates class weights from the train split

- `--max_train_batches 1 --max_val_batches 1`
  - useful for smoke tests

- `--use_wandb 1 --wandb_project SPM`
  - uploads scalar metrics to your W&B project
  - also logs a few validation overlays so you can inspect anatomy shape quality

- `--wandb_image_interval 5 --wandb_num_images 4`
  - logs validation examples every 5 epochs by default
  - useful for checking whether Dice improvements match visually plausible masks

## Smoke Test

Fast validation that the pipeline starts correctly:

```bash
python train_endoscopy_2d.py ^
  --data_root E:\Dataset\haoming_data_sharing ^
  --fold 1 ^
  --out_dir .\_tmp\endo_smoke ^
  --img_size 192 320 ^
  --batch_size 1 ^
  --num_workers 0 ^
  --epochs 1 ^
  --max_train_batches 1 ^
  --max_val_batches 1 ^
  --use_wandb 1 ^
  --wandb_project SPM ^
  --wandb_mode offline
```

## 3D Path Still Kept

The earlier 3D custom path is still present for true volumetric datasets:

- `train_custom.py`
- `scripts/prepare_volume_dataset.py`

That path is for actual 3D medical data, not for the current endoscopy PNG dataset.

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

Main packages:

- `torch`
- `torchvision`
- `numpy`
- `scipy`
- `opencv-python`
- `openpyxl`
- `SimpleITK`
- `ml-collections`
- `wandb`

## Notes

The current working branch for the 2D adaptation is:

- `codex/2d-spm-endoscopy`

## Citation

If you use the original paper's method, please cite:

```bibtex
@article{you2024learning,
  title={Learning with Explicit Shape Priors for Medical Image Segmentation},
  author={You, Xin and He, Junjun and Yang, Jie and Gu, Yun},
  journal={IEEE Transactions on Medical Imaging},
  year={2024}
}
```
