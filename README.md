# DI-TM: Detection-Informed Tone Mapping

PyTorch implementation of the tone mapping network proposed in:

> **High-Dynamic-Range Tone Mapping in Intelligent Automotive Systems**  
> Ivana Shopovska, Ana Stojkovic, Jan Aelterman, David Van Hamme, Wilfried Philips  
> *Sensors 2023, 23, 5767* — [https://doi.org/10.3390/s23125767](https://doi.org/10.3390/s23125767)

This implementation is developed as part of the **H3DR project** at [METU OGAM](https://ogam.metu.edu.tr), with the goal of integrating a differentiable tone mapping operator into a joint HDR perception pipeline for autonomous vehicles.

---

## Overview

DI-TM is a lightweight CNN that maps 16-bit HDR images to 8-bit SDR images, optimized for object detection performance rather than purely perceptual quality. It uses:

- A **global branch** that summarizes the full image into a 64-dimensional illumination context vector
- A **local branch** that preserves full-resolution detail
- A **fusion branch** that combines both into the tone-mapped output
- A combined **L1 + cosine similarity loss** (λ=5)
- **Detection-informed training**: crops are centered at ground-truth bounding box locations during training, focusing reconstruction quality on object regions

**Total parameters: 438,531**

> Note: The paper states 340,227 parameters, which does not correspond to any consistent reading of the architecture described in the text or Figure 1. The 438,531 count matches Figure 1 exactly (6 strided convolutions + 1 final 4×4 convolution in the global branch).

---

## Repository Structure

```
ditm/
├── configs/
│   └── default.yaml          # all hyperparameters and data paths
├── data/
│   └── dataset.py            # HDRLDRDataset, load_hdr, load_ldr
├── models/
│   ├── network.py            # DITM architecture
│   └── losses.py             # L1 + cosine similarity loss
├── augmentation/
│   └── augment.py            # dark enhancement, noise, contrast, color temperature
├── utils/
│   ├── metrics.py            # PSNR, SSIM
│   └── visualization.py      # save tone-mapped and comparison images
├── train.py
├── test.py
├── inference.py
└── requirements.txt
```

---

## Installation

```bash
conda create -n ditm python=3.9 -y
conda activate ditm
pip install -r requirements.txt
```

---

## Data Preparation

The implementation expects matched HDR/LDR image pairs. HDR images should be **16-bit PNG** files; LDR ground truth should be **8-bit PNG** files. Filenames must match exactly between the HDR and LDR directories (same stem).

Organize your data as:

```
data/
├── train/
│   ├── hdr/    # 16-bit PNG HDR images
│   └── ldr/    # 8-bit PNG LDR ground truth
├── val/
│   ├── hdr/
│   └── ldr/
└── test/
    ├── hdr/
    └── ldr/
```

**Important for linear HDR inputs (e.g. Cityscapes 16-bit):** `load_hdr` in `dataset.py` applies log normalization after scaling to [0,1]:

```python
img = img.astype(np.float32) / 65535.0
img = np.log1p(img) / np.log1p(1.0)
```

This is necessary because raw linear 16-bit data has extreme dynamic range that would otherwise cause most pixels to appear near-black to the network.

**Optional — object-centered crop sampling:** If you have bounding box annotations, provide them as a plain-text file with one box per line:

```
image_name.png x1 y1 x2 y2
```

Set `train_ann_file` in `configs/default.yaml` to use object-centered crops during training, as described in the paper.

---

## Training

Edit `configs/default.yaml` to set your data paths, then:

```bash
python train.py --config configs/default.yaml
```

To resume from a checkpoint:

```bash
python train.py --config configs/default.yaml --resume checkpoints/epoch_100.pth
```

Training logs PSNR and SSIM on the validation set every 50 epochs. The best checkpoint is saved to `checkpoints/best.pth`. Periodic checkpoints are saved every 100 epochs.

**Key hyperparameters (from the paper):**
- Optimizer: Adam, lr=1e-3 → 1e-4 at epoch 3000
- Batch size: 4 → 8 at epoch 1000 → 16 at epoch 2000
- Total epochs: 3500
- Loss: L1 + 5 × cosine similarity

For long runs, use tmux:

```bash
tmux new -s ditm_train
python train.py --config configs/default.yaml
```

---

## Evaluation

```bash
python test.py \
  --config configs/default.yaml \
  --checkpoint checkpoints/best.pth \
  --hdr_dir data/test/hdr \
  --ldr_dir data/test/ldr \
  --output_dir outputs/test
```

`--ldr_dir` is optional. If provided, PSNR and SSIM are computed against the ground truth. Tone-mapped outputs and side-by-side comparison images are saved to `--output_dir`.

---

## Single-Image Inference

```bash
python inference.py \
  --checkpoint checkpoints/best.pth \
  --input path/to/image.png \
  --output path/to/output.png
```

Inference runs at full image resolution via `forward_full()`, which passes the full-resolution image through the local branch and a 256×256 resized version through the global branch.

---

## Augmentation

Four augmentation strategies from the paper are implemented in `augmentation/augment.py`:

| Strategy | Applied to | Description |
|---|---|---|
| Dark image enhancement | LDR target | Exposure boost for nighttime images (eq. 3) |
| Noise augmentation | HDR input | Signal-dependent Poisson noise approximation |
| Contrast augmentation | HDR input | Randomly selects gamma / sigmoid / shadow suppression |
| Color temperature shift | HDR input | Tanner Helland's algorithm, 2000K–10000K |

All augmentations can be individually disabled in `configs/default.yaml`.

---

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{shopovska2023hdr,
  title={High-Dynamic-Range Tone Mapping in Intelligent Automotive Systems},
  author={Shopovska, Ivana and Stojkovic, Ana and Aelterman, Jan and Van Hamme, David and Philips, Wilfried},
  journal={Sensors},
  volume={23},
  number={12},
  pages={5767},
  year={2023},
  publisher={MDPI},
  doi={10.3390/s23125767}
}
```
