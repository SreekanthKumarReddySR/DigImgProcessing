# DEA-Net Inspired Image Dehazing Project

This project is a practical, lightweight implementation inspired by the paper:

- Zixuan Chen, Zewei He, and Zhe-Ming Lu, "DEA-Net: Single Image Dehazing Based on Detail-Enhanced Convolution and Content-Guided Attention", IEEE Transactions on Image Processing, 2024.
- Paper: https://ieeexplore.ieee.org/document/10411857
- Official code: https://github.com/cecret3350/DEA-Net

The original paper uses a stronger full model for SOTA results. This repository uses a smaller `DEANetLite` so it can train on your `outdoor/` dataset in about an hour on a modest GPU, or in a short prototype run on CPU.

## Project Architecture

```text
Input hazy image
    |
    v
Stem 3x3 Conv
    |
    v
Encoder Stage 1
    - 2 x DEABlock
    - Detail-Enhanced Convolution (DEConv)
    - Content-Guided Attention (CGA)
    |
    v
Downsample
    |
    v
Encoder Stage 2
    - 2 x DEABlock
    |
    v
Downsample
    |
    v
Bottleneck
    - 4 x DEABlock
    |
    v
Upsample + Skip Fusion
    |
    v
Decoder Stage 2
    - 2 x DEABlock
    |
    v
Upsample + Skip Fusion
    |
    v
Decoder Stage 1
    - 2 x DEABlock
    |
    v
3x3 Output Conv
    |
    v
Residual Add with input
    |
    v
Dehazed image
```

## Paper Ideas Used Here

1. `DEConv`
The model combines a normal convolution with central-difference, angular-difference, horizontal-difference, and vertical-difference branches to strengthen texture and edge recovery.

2. `CGA`
The model uses spatial attention, channel attention, and pixel attention to highlight haze-heavy and detail-important regions.

3. `Residual learning`
The network predicts a restoration residual and adds it back to the hazy input.

## Folder Structure

```text
Dip-project/
|-- outdoor/
|   |-- clear/
|   `-- hazy/
|-- dea_dehaze/
|   |-- __init__.py
|   |-- data.py
|   |-- model.py
|   `-- utils.py
|-- train.py
|-- predict.py
|-- requirements.txt
`-- README.md
```

## How Training Resume Works

During training, the script always writes:

- `runs/.../checkpoints/latest.pt`
- `runs/.../checkpoints/best.pt`
- `runs/.../checkpoints/epoch_XXX.pt`
- `runs/.../checkpoints/interrupt.pt` when you stop the run safely
- `runs/.../metrics.csv`
- `runs/.../train_state.json`
- `runs/.../samples/epoch_XXX/`

If you stop training, the already-saved checkpoint is reused.

Resume:

```powershell
python train.py --data_root outdoor --output_dir runs/dea_outdoor_quick --resume
```

## How Prediction Resume Works

Prediction saves each output image immediately.

If prediction stops midway, rerun with `--skip_existing` and it will continue from the unfinished files only:

```powershell
python predict.py --input_dir outdoor/hazy --output_dir runs/dea_outdoor_quick/predictions --skip_existing
```

## Install

```powershell
pip install -r requirements.txt
```

## Recommended Fast Training Run

This is a good first run if you want something practical in about an hour:

```powershell
python train.py `
  --data_root outdoor `
  --output_dir runs/dea_outdoor_quick `
  --epochs 20 `
  --batch_size 4 `
  --image_size 256 `
  --base_channels 24 `
  --save_every_steps 100 `
  --resume
```

If your machine is slower, try:

```powershell
python train.py `
  --data_root outdoor `
  --output_dir runs/dea_outdoor_quick `
  --epochs 12 `
  --batch_size 2 `
  --image_size 192 `
  --base_channels 16 `
  --save_every_steps 50 `
  --resume
```

If you want a quick smoke test:

```powershell
python train.py `
  --data_root outdoor `
  --output_dir runs/dea_smoke `
  --epochs 2 `
  --batch_size 2 `
  --image_size 128 `
  --base_channels 16 `
  --max_train_pairs 64 `
  --max_val_pairs 16
```

## Run Prediction

Use the best checkpoint automatically:

```powershell
python predict.py `
  --experiment_dir runs/dea_outdoor_quick `
  --input_dir outdoor/hazy `
  --output_dir runs/dea_outdoor_quick/predictions `
  --skip_existing
```

Or choose a checkpoint directly:

```powershell
python predict.py `
  --checkpoint runs/dea_outdoor_quick/checkpoints/latest.pt `
  --input_path outdoor/hazy/0001_0.8_0.2.jpg `
  --output_dir runs/dea_outdoor_quick/single_prediction
```

## What To Use After You Stop Training

1. Use `best.pt` if it exists.
2. If `best.pt` does not exist yet, use `latest.pt`.
3. If the stop happened during a batch, use `interrupt.pt` or `latest.pt`.

Example:

```powershell
python predict.py `
  --checkpoint runs/dea_outdoor_quick/checkpoints/latest.pt `
  --input_dir outdoor/hazy `
  --output_dir runs/dea_outdoor_quick/predictions `
  --skip_existing
```
