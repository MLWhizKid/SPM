# Fold1 BDL Resume Summary

Branch: `codex/bdl-tuning`

Experiment:
- `5FPS + 3-frame + pad`
- `CE weights = [0.15, 1.3, 1.0]`
- `Dice weights = [0.2, 1.4, 1.0]`
- `BDL lambda = 0.05`
- `img_size = 576 x 1024`
- `scheduler = warm_restarts`
- initial run: `60` epochs
- resumed run: `60 -> 100` epochs

Key results from the resumed run:
- Best overall `mean_fg_iou = 0.6208368721` at `epoch 27`
- Best `iou_sella = 0.7084531498` at `epoch 65`
- Best `iou_clival_recess = 0.5355029331` at `epoch 27`
- Worst `mean_fg_iou = 0.4308418607` at `epoch 3`

Takeaway:
- Extending training from `60` to `100` epochs did **not** improve the best overall `mean_fg_iou`.
- The resumed stage produced a very small gain for `sella` only.
- For this setup, the most useful checkpoint for overall performance remains the earlier checkpoint around `epoch 27`.
