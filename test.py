"""
Evaluation script for DI-TM.

Usage:
    python test.py --config configs/default.yaml \\
                   --checkpoint checkpoints/best.pth \\
                   --hdr_dir data/test/hdr \\
                   --ldr_dir data/test/ldr \\
                   --output_dir outputs/test
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

from data.dataset import load_hdr, load_ldr
from models.network import DITM
from train import load_config
from utils.metrics import compute_metrics
from utils.visualization import save_comparison, save_tone_mapped


def run_test(cfg, checkpoint: str, hdr_dir: str, ldr_dir: str, output_dir: str):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = DITM().to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    print(f"[Loaded] {checkpoint}")

    os.makedirs(output_dir, exist_ok=True)

    hdr_files = sorted(f for f in os.listdir(hdr_dir) if f.lower().endswith('.png'))
    has_gt = ldr_dir and os.path.isdir(ldr_dir)

    psnr_list, ssim_list = [], []

    with torch.no_grad():
        for fname in hdr_files:
            hdr_path = os.path.join(hdr_dir, fname)
            hdr = load_hdr(hdr_path)           # float32 [H, W, 3]

            # Tensor [1, 3, H, W]
            hdr_t = torch.from_numpy(hdr.transpose(2, 0, 1)).float().unsqueeze(0).to(device)

            pred_t = model.forward_full(hdr_t)  # [1, 3, H, W]
            pred = pred_t.squeeze(0).cpu().numpy().transpose(1, 2, 0)  # [H, W, 3]

            pred_u8 = (pred * 255).clip(0, 255).astype(np.uint8)

            if cfg.test.get('save_images', True):
                stem = os.path.splitext(fname)[0]
                out_path = os.path.join(output_dir, f"{stem}_pred.png")

                if has_gt:
                    ldr_path = os.path.join(ldr_dir, fname)
                    if os.path.exists(ldr_path):
                        gt = load_ldr(ldr_path)
                        save_comparison(hdr, pred, gt,
                                        os.path.join(output_dir, f"{stem}_compare.png"))
                        gt_u8 = (gt * 255).clip(0, 255).astype(np.uint8)
                        m = compute_metrics(pred_u8, gt_u8)
                        psnr_list.append(m['psnr'])
                        ssim_list.append(m['ssim'])
                        print(f"  {fname}  PSNR={m['psnr']:.2f}  SSIM={m['ssim']:.4f}")

                save_tone_mapped(pred, out_path)

    if psnr_list:
        print(f"\n[Mean] PSNR={np.mean(psnr_list):.2f}  SSIM={np.mean(ssim_list):.4f}")
    else:
        print("\n[Done] No GT provided — skipped metrics.")


def main():
    parser = argparse.ArgumentParser(description="Test DI-TM")
    parser.add_argument('--config',      default='configs/default.yaml')
    parser.add_argument('--checkpoint',  default=None)
    parser.add_argument('--hdr_dir',     default=None)
    parser.add_argument('--ldr_dir',     default=None, help='Optional GT LDR dir')
    parser.add_argument('--output_dir',  default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)

    checkpoint  = args.checkpoint  or cfg.test.get('checkpoint',  'checkpoints/best.pth')
    hdr_dir     = args.hdr_dir     or cfg.test.get('hdr_dir',     'data/test/hdr')
    ldr_dir     = args.ldr_dir     or cfg.test.get('ldr_dir',     None)
    output_dir  = args.output_dir  or cfg.test.get('output_dir',  'outputs/test')

    run_test(cfg, checkpoint, hdr_dir, ldr_dir, output_dir)


if __name__ == '__main__':
    main()
