# Endoscopy Dataset Migration Report

## 1. Task Background

The original `Explicit-Shape-Priors` repository is designed for **3D medical image segmentation**. Its official experiments target datasets such as `ACDC`, `BraTS`, and `VerSe`, all of which are volumetric datasets with true spatial depth.

Our dataset is fundamentally different:

- Data type: `2D endoscopy frames`
- Input modality: `RGB images`
- Resolution: original images are `1280 x 720`
- Labels: mask pixel values are `0 / 120 / 240`
- Final classes:
  - `0 -> background`
  - `120 -> sella`
  - `240 -> clival_recess`
- Split format: predefined `5-fold` Excel files

Because this dataset is not a volumetric dataset, directly using the original `3D` pipeline would be methodologically inappropriate. The neighboring endoscopy frames are not anatomical slices; they are temporal observations under changing pose, lighting, blood, reflection, and occlusion. Therefore, the repository was migrated from a **3D volumetric SPM framework** into a **2D endoscopy segmentation framework that preserves the explicit shape prior idea**.

## 2. Why The Original 3D Version Was Not Directly Suitable

The original paper benefits from genuine 3D continuity:

- adjacent voxels have stable anatomical meaning,
- the third dimension corresponds to true spatial depth,
- shape priors are learned over volumetric structures.

Our endoscopy dataset does **not** satisfy these assumptions:

- each sample is a planar camera frame rather than a volume,
- neighboring frames represent time and viewpoint, not anatomy depth,
- treating time as a fake z-axis would mix camera motion with structure shape.

For that reason, the migration strategy was:

1. keep the **explicit shape prior** design idea from the paper,
2. replace the **3D backbone and 3D operators** with a **2D network**,
3. use **neighboring frames as temporal context**, not as pseudo-volume slices.

## 3. Core Migration Strategy

### 3.1 Data Pipeline Migration

The new data loader was implemented in [dataset_endoscopy.py](/E:/SPM/dataloader/dataset_endoscopy.py).

Key adaptations:

- Added a dedicated dataset class: [EndoscopyFoldDataset](/E:/SPM/dataloader/dataset_endoscopy.py#L208)
- Directly reads the predefined fold split files instead of generating custom split text files
- Converts label values `0/120/240` into contiguous class ids
- Supports RGB input
- Supports context-frame stacking for temporal guidance
- Supports ignoring the circular field-of-view exterior

Important details:

- Label remapping is handled in [_remap_mask](/E:/SPM/dataloader/dataset_endoscopy.py#L82)
- Default label map is defined in [dataset_endoscopy.py](/E:/SPM/dataloader/dataset_endoscopy.py#L227)
- Field-of-view masking is controlled by [dataset_endoscopy.py](/E:/SPM/dataloader/dataset_endoscopy.py#L228) and used in [dataset_endoscopy.py](/E:/SPM/dataloader/dataset_endoscopy.py#L360)
- Sample loading happens in [dataset_endoscopy.py](/E:/SPM/dataloader/dataset_endoscopy.py#L341)

### 3.2 Temporal Context Instead of 3D Volume

The original 3D model uses volumetric patches. Here, we replaced that idea with **multi-frame temporal context**:

- `context_frames = 3`
- input for one prediction is:
  - previous frame RGB
  - current frame RGB
  - next frame RGB
- therefore input channels become `9`
- the network still predicts only the **center frame mask**

This design preserves useful temporal continuity while avoiding the incorrect assumption that neighboring frames are true 3D slices.

### 3.3 2D SPM Network Design

The 2D network implementation is in [spm2d_resnet.py](/E:/SPM/networks/Endoscopy2D/spm2d_resnet.py).

Main changes:

- Replaced the 3D architecture with a 2D backbone
- Preserved the **explicit shape prior** mechanism
- Preserved the shape-prior update / context interaction logic in a 2D form

Important code components:

- Main network: [EndoscopySPMNet](/E:/SPM/networks/Endoscopy2D/spm2d_resnet.py#L269)
- Learnable shape prior parameter: [spm2d_resnet.py](/E:/SPM/networks/Endoscopy2D/spm2d_resnet.py#L317)
- Exposed prior getter: [spm2d_resnet.py](/E:/SPM/networks/Endoscopy2D/spm2d_resnet.py#L328)
- Prior injection and refinement in the forward path: [spm2d_resnet.py](/E:/SPM/networks/Endoscopy2D/spm2d_resnet.py#L331)

The 2D SPM structure keeps the spirit of the original paper:

- `SUB` refines class-wise shape priors globally
- `CUB` injects shape prior back into image features
- multiple decoder stages receive shape-guided refinement

This means the migration is **not** a plain 2D UNet replacement. It is a **2D adaptation of the explicit shape prior framework**.

## 4. Training Pipeline Changes

The full 2D training entry is [train_endoscopy_2d.py](/E:/SPM/train_endoscopy_2d.py).

Key changes introduced:

### 4.1 New Argument Interface

The parser in [train_endoscopy_2d.py](/E:/SPM/train_endoscopy_2d.py#L40) supports:

- custom dataset root
- fold selection
- image size
- context frame count
- class names and label map
- pretrained encoder switch
- manual or automatic CE/Dice weights
- cosine warm restart scheduler
- W&B logging
- progress bar
- local visualization saving

### 4.2 Metric Redesign

For this task, the main reported metric was switched from Dice to **IoU and Precision**, because the target structures are small and class-wise overlap behavior is easier to interpret with IoU.

Metric code is in [endoscopy_metrics.py](/E:/SPM/utils/endoscopy_metrics.py):

- Dice loss: [MaskedDiceLoss](/E:/SPM/utils/endoscopy_metrics.py#L10)
- confusion accumulation: [update_confusion_stats](/E:/SPM/utils/endoscopy_metrics.py#L69)
- IoU / Precision summarization: [summarize_segmentation_stats](/E:/SPM/utils/endoscopy_metrics.py#L91)
- shape prior regularization: [prior_diversity_loss](/E:/SPM/utils/endoscopy_metrics.py#L126)

The training loop in [run_epoch](/E:/SPM/train_endoscopy_2d.py#L490) now logs:

- `val_iou_sella`
- `val_iou_clival_recess`
- `val_mean_fg_iou`
- `val_precision_sella`
- `val_precision_clival_recess`
- `val_mean_fg_precision`

Model selection is based on **best validation mean foreground IoU**.

### 4.3 W&B + Local Visualization

The training script also supports:

- W&B logging
- per-epoch progress bars
- best / worst epoch visualization snapshots
- local CSV metric export

Visualization-saving logic is in [save_epoch_visuals](/E:/SPM/train_endoscopy_2d.py#L346).

New visualization improvements:

- the best and worst visualizations now include
  - epoch number
  - validation loss
  - mean IoU
  - mean precision
  - `sella` IoU / Precision
  - `clival_recess` IoU / Precision

Banner rendering is handled by:

- [add_multiline_banner](/E:/SPM/train_endoscopy_2d.py#L238)
- [build_epoch_metric_lines](/E:/SPM/train_endoscopy_2d.py#L263)

## 5. Reporting and Excel Export

To support reporting, a dedicated export script was added:

- [export_endoscopy_run_report.py](/E:/SPM/scripts/export_endoscopy_run_report.py)

This script:

- reads the run csv history
- extracts key checkpoints
- annotates best / worst visualizations with numeric metrics
- generates an Excel report

Important functions:

- key checkpoint extraction: [compute_report_payload](/E:/SPM/scripts/export_endoscopy_run_report.py#L55)
- best/worst image annotation: [annotate_visual_folder](/E:/SPM/scripts/export_endoscopy_run_report.py#L164)
- summary Excel sheet creation: [build_summary_sheet](/E:/SPM/scripts/export_endoscopy_run_report.py#L204)
- export entry point: [main](/E:/SPM/scripts/export_endoscopy_run_report.py#L493)

Generated report files for the current run:

- Excel summary: [analysis_report.xlsx](/E:/SPM/runs/endoscopy_fold1_manual_576x1024/analysis_report.xlsx)
- Markdown analysis: [analysis_summary.md](/E:/SPM/runs/endoscopy_fold1_manual_576x1024/analysis_summary.md)
- CSV key epochs: [analysis_key_epochs.csv](/E:/SPM/runs/endoscopy_fold1_manual_576x1024/analysis_key_epochs.csv)

## 6. Parameter Choice For The Current Best Run

The current analyzed run used:

- `img_size = [576, 1024]`
- `context_frames = 3`
- `num_classes = 3`
- `optimizer = AdamW`
- `lr = 5e-4`
- `weight_decay = 1e-5`
- `scheduler = CosineAnnealingWarmRestarts(T_0=50, eta_min=5e-6)`
- `batch_size = 2`
- `num_workers = 2`
- `pretrained_encoder = 1`
- `ce_weights = [0.2, 1.0, 1.6]`
- `dice_weights = [0.3, 1.0, 1.3]`

These settings were chosen for the following reasons:

### 6.1 Image Size

`576 x 1024` preserves the original `16:9` aspect ratio of the endoscopy images better than smaller settings such as `384 x 640`.

Expected effect:

- better boundary detail,
- better preservation of small structures,
- more stable shape reasoning for `clival_recess`.

### 6.2 Context Frames

`3` frames provide a reasonable temporal cue without making the input too large.

Expected effect:

- helps stabilize ambiguous structures across adjacent frames,
- useful under reflection / blood / local texture ambiguity.

### 6.3 Learning Rate and Scheduler

The learning rate and weight decay were intentionally aligned with the official `ACDC` training style:

- `lr = 5e-4`
- `weight_decay = 1e-5`
- warm restarts

This was chosen to remain closer to the original repository’s optimization strategy while adapting the architecture to 2D data.

### 6.4 Manual Class Weights

Manual weights were used because this task shows class imbalance and class difficulty mismatch:

- `background` is easy and dominant,
- `sella` is easier than `clival_recess`,
- `clival_recess` is the harder, weaker class.

The chosen weights place more emphasis on the smaller and harder foreground classes without becoming too extreme.

## 7. Result Analysis

Current main run:

- Run directory: [endoscopy_fold1_manual_576x1024](/E:/SPM/runs/endoscopy_fold1_manual_576x1024)

Best overall checkpoint:

- `epoch 60`
- `val_mean_fg_iou = 0.5790`
- `val_iou_sella = 0.6359`
- `val_iou_clival_recess = 0.5221`
- `val_mean_fg_precision = 0.7538`

Important observations:

### 7.1 The Run Is More Stable Than The Earlier Low-Resolution Baseline

This run does not show the earlier pattern where validation quickly peaks and then collapses badly. Validation remains competitive over a long part of training, which indicates that:

- higher resolution is helpful,
- the manual weighting is reasonable,
- the optimization is more stable.

### 7.2 `clival_recess` Is Still The Main Bottleneck

Even in the best checkpoint:

- `sella IoU = 0.6359`
- `clival_recess IoU = 0.5221`

This means the model still segments `sella` more reliably than `clival_recess`.

Interpretation:

- `clival_recess` likely has higher appearance variability,
- it may be smaller or less consistently visible,
- it is more sensitive to viewpoint and low-contrast boundaries.

### 7.3 Warm Restart Was Useful

The best checkpoint before restart was weaker than the best checkpoint after restart.

That suggests the restart helped the model escape a suboptimal region, especially for the weaker class.

### 7.4 Best Single-Class Checkpoint Is Not The Best Overall Checkpoint

For example:

- best `sella` checkpoint is not the best balanced checkpoint,
- best `precision` checkpoint is not the best `IoU` checkpoint.

This is important for reporting: the chosen checkpoint should match the actual research objective.

If both structures matter, the best overall checkpoint should be preferred over the best single-class checkpoint.

## 8. What Figures Should Be Used In The Presentation

For a strong presentation, I recommend the following figures:

### Figure A. Method Adaptation Diagram

Show:

- original repo is `3D medical volume segmentation`
- our dataset is `2D endoscopy video-frame segmentation`
- therefore we migrated:
  - `3D conv / 3D volume pipeline -> 2D network`
  - `3D depth prior -> 2D explicit shape prior`
  - `3D neighboring slices -> temporal context frames`

Purpose:

- justifies why the repository had to be changed
- shows that the migration is principled rather than ad hoc

### Figure B. Dataset Example

Show one example frame and one label mask:

- raw RGB endoscopy frame
- corresponding mask
- label meaning:
  - `background`
  - `sella`
  - `clival_recess`

Purpose:

- introduces the segmentation target clearly

### Figure C. Network Overview

Show a simplified pipeline:

- `prev frame + center frame + next frame`
- `9-channel input`
- `2D backbone`
- `shape prior module`
- `two target region outputs`

Purpose:

- highlights the key technical contribution of the migration

### Figure D. Training Curve

Use W&B screenshots or exported curves showing:

- `val_mean_fg_iou`
- `val_iou_sella`
- `val_iou_clival_recess`

Purpose:

- shows optimization behavior
- shows that `clival_recess` is the harder class

### Figure E. Best vs Worst Visualization

Use the annotated image panels from:

- [best_epoch](/E:/SPM/runs/endoscopy_fold1_manual_576x1024/epoch_visuals/best_epoch)
- [worst_epoch](/E:/SPM/runs/endoscopy_fold1_manual_576x1024/epoch_visuals/worst_epoch)

Purpose:

- links visual quality with numerical quality
- makes the improvement concrete for the audience

### Figure F. Result Table

Use the Excel report table from:

- [analysis_report.xlsx](/E:/SPM/runs/endoscopy_fold1_manual_576x1024/analysis_report.xlsx)

Recommended rows:

- Best overall mean IoU
- Best sella IoU
- Best clival recess IoU
- Highest mean precision
- Best pre-restart
- Best post-restart

Purpose:

- clearly shows trade-offs between different checkpoints

## 9. Suggested Presentation Narrative

A simple reporting flow can be:

1. The original repository is for 3D medical volumes, but our data are 2D endoscopy frames.
2. Therefore, we retained the explicit shape prior idea and redesigned the system into a 2D temporal-context segmentation framework.
3. We built a new endoscopy dataset loader, 2D SPM model, IoU-oriented evaluation pipeline, W&B logging, and reporting tools.
4. The current best run reaches:
   - `sella IoU = 63.59%`
   - `clival recess IoU = 52.21%`
   - `mean IoU = 57.90%`
5. The model performs better on `sella` than on `clival_recess`, so the next optimization target should be the weaker class.

## 10. Main Takeaway

The most important conclusion is:

This work is not simply “running the original code on a new dataset.” It is a **methodologically grounded migration** from a 3D explicit-shape-prior framework to a 2D endoscopy segmentation framework, while preserving the central idea of shape-guided segmentation.

That is the strongest way to explain the contribution in a report or meeting.
