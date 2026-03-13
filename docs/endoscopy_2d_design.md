# 2D Endoscopy Adaptation Notes

## Why not 3D

The current dataset is frame-based endoscopy data:

- 635 RGB PNG frames
- 635 paired PNG masks
- 5-fold split spreadsheets
- no true volumetric depth axis

That means a direct 3D medical-volume network would impose the wrong inductive bias.

## Design choices

### 1. 2D SPM backbone

Keep the explicit shape-prior idea from the paper but move every spatial operation from 3D to 2D.

### 2. Temporal context instead of fake depth

Because the dataset comes from videos, neighboring frames contain useful continuity.
So the model can use `prev / current / next` frame stacks while still predicting the center frame mask.

### 3. Ignore outside-FOV pixels

Black border pixels are not anatomy.
If they are treated as ordinary background, they dominate the loss and weaken foreground learning.
So the dataset pipeline estimates an endoscope field-of-view mask and sets outside pixels to `ignore_index`.

### 4. Preserve aspect ratio

The original images are `1280 x 720`.
A square resize would distort anatomy.
The 2D pipeline uses letterbox resize so the `16:9` geometry is better preserved.

### 5. Shape-prior diversity

The original paper discusses repetitive activation between prior channels.
For a low-class-count endoscopy task, this risk is even more important.
So the 2D training loop includes a light prior-diversity regularizer.
