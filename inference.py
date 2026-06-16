"""
Single-image inference script for DI-TM.

Usage:
    python inference.py --checkpoint checkpoints/best.pth \\
                        --input image.png \\
                        --output output.png
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))

from data.dataset import load_hdr
from models.network import DITM
from utils.visualization import save_tone_mapped


def infer(checkpoint: str, input_path: str, output_path: str):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = DITM().to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    print(f"[Loaded] {checkpoint}")

    hdr = load_hdr(input_path)   # float32 [H, W, 3]
    hdr_t = torch.from_numpy(hdr.transpose(2, 0, 1)).float().unsqueeze(0).to(device)

    with torch.no_grad():
        pred_t = model.forward_full(hdr_t)   # [1, 3, H, W]

    pred = pred_t.squeeze(0).cpu().numpy().transpose(1, 2, 0)  # [H, W, 3]

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    save_tone_mapped(pred, output_path)
    print(f"[Saved] {output_path}")


def main():
    parser = argparse.ArgumentParser(description="DI-TM single-image inference")
    parser.add_argument('--checkpoint', required=True, help='Path to model checkpoint')
    parser.add_argument('--input',      required=True, help='Input 16-bit HDR PNG')
    parser.add_argument('--output',     required=True, help='Output 8-bit LDR PNG')
    args = parser.parse_args()

    infer(args.checkpoint, args.input, args.output)


if __name__ == '__main__':
    main()
