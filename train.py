"""
Training script for DI-TM (Shopovska et al., Sensors 2023).

Usage:
    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml --resume checkpoints/epoch_100.pth
"""

import argparse
import os
import sys

import torch
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

# Allow running from the ditm/ directory or project root
sys.path.insert(0, os.path.dirname(__file__))

from augmentation.augment import HDRAugmentor
from data.dataset import HDRLDRDataset
from models.losses import DITMLoss
from models.network import DITM
from utils.metrics import compute_metrics


class DotDict(dict):
    """Nested dict that supports dot-access."""
    def __getattr__(self, key):
        try:
            val = self[key]
        except KeyError:
            raise AttributeError(f"'DotDict' has no attribute '{key}'")
        if isinstance(val, dict):
            return DotDict(val)
        return val

    def __setattr__(self, key, value):
        self[key] = value


def load_config(path: str) -> DotDict:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return DotDict(raw)


def build_dataset(cfg, split: str, augmentor=None):
    if split == 'train':
        hdr_dir  = cfg.data['train_hdr_dir']
        ldr_dir  = cfg.data['train_ldr_dir']
        ann_file = cfg.data.get('train_ann_file', None)
    else:
        hdr_dir  = cfg.data['val_hdr_dir']
        ldr_dir  = cfg.data['val_ldr_dir']
        ann_file = cfg.data.get('val_ann_file', None)

    return HDRLDRDataset(
        hdr_dir=hdr_dir,
        ldr_dir=ldr_dir,
        ann_file=ann_file,
        augmentor=augmentor,
        crop_size=cfg.arch['local_crop_size'],
        global_size=cfg.arch['global_input_size'],
        is_train=(split == 'train'),
    )


def adjust_lr(optimizer, epoch, cfg):
    if epoch == cfg.train['lr_decay_epoch']:
        for g in optimizer.param_groups:
            g['lr'] = cfg.train['lr_final']
        print(f"[LR] Reduced to {cfg.train['lr_final']}")


def batch_size_for_epoch(epoch, base_bs):
    """Gradual batch-size schedule from the paper."""
    if epoch >= 2000:
        return 16
    if epoch >= 1000:
        return 8
    return base_bs


def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def validate(model, loader, device):
    model.eval()
    psnr_sum = ssim_sum = n = 0
    with torch.no_grad():
        for hdr_global, hdr_crop, ldr_crop in loader:
            hdr_global = hdr_global.to(device)
            hdr_crop   = hdr_crop.to(device)
            pred = model(hdr_global, hdr_crop)

            pred_np = (pred.cpu().numpy().transpose(0, 2, 3, 1) * 255).clip(0, 255).astype('uint8')
            tgt_np  = (ldr_crop.numpy().transpose(0, 2, 3, 1) * 255).clip(0, 255).astype('uint8')

            for p, t in zip(pred_np, tgt_np):
                m = compute_metrics(p, t)
                psnr_sum += m['psnr']
                ssim_sum += m['ssim']
                n += 1
    model.train()
    return psnr_sum / max(n, 1), ssim_sum / max(n, 1)


def train(cfg, resume: str = None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Device] {device}")

    # Augmentor (training only)
    augmentor = None
    if cfg.augmentation.get('enabled', True):
        augmentor = HDRAugmentor(cfg.augmentation)

    train_ds = build_dataset(cfg, 'train', augmentor=augmentor)
    val_ds   = build_dataset(cfg, 'val',   augmentor=None)

    base_bs = cfg.train['batch_size']
    train_loader = DataLoader(
        train_ds, batch_size=base_bs, shuffle=True,
        num_workers=cfg.train['num_workers'], pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=base_bs, shuffle=False,
        num_workers=cfg.train['num_workers'], pin_memory=True,
    )

    model = DITM().to(device)
    criterion = DITMLoss(lambda_cs=cfg.loss['lambda_cs'])
    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg.train['lr_initial'],
        betas=(cfg.train['adam_beta1'], cfg.train['adam_beta2']),
    )

    start_epoch = 0
    best_psnr = 0.0

    if resume:
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        best_psnr   = ckpt.get('best_psnr', 0.0)
        print(f"[Resume] Epoch {start_epoch}, best PSNR {best_psnr:.2f}")

    log_interval  = cfg.train['log_interval']
    val_interval  = cfg.train['val_interval']
    save_interval = cfg.train['save_interval']
    save_dir      = cfg.train['save_dir']

    model.train()
    for epoch in range(start_epoch, cfg.train['epochs']):
        adjust_lr(optimizer, epoch, cfg)

        # Batch-size scheduling – rebuild loader when bs changes
        new_bs = batch_size_for_epoch(epoch, base_bs)
        if new_bs != train_loader.batch_size:
            train_loader = DataLoader(
                train_ds, batch_size=new_bs, shuffle=True,
                num_workers=cfg.train['num_workers'], pin_memory=True, drop_last=True,
            )
            print(f"[BatchSize] Epoch {epoch}: batch_size → {new_bs}")

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)
        for batch_idx, (hdr_global, hdr_crop, ldr_crop) in enumerate(pbar):
            hdr_global = hdr_global.to(device)
            hdr_crop   = hdr_crop.to(device)
            ldr_crop   = ldr_crop.to(device)

            pred = model(hdr_global, hdr_crop)
            loss, l1, lcs = criterion(pred, ldr_crop)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if batch_idx % log_interval == 0:
                pbar.set_postfix(loss=f"{loss.item():.4f}",
                                 l1=f"{l1:.4f}", lcs=f"{lcs:.4f}")

        # Validation
        if (epoch + 1) % val_interval == 0:
            psnr, ssim = validate(model, val_loader, device)
            print(f"[Val] Epoch {epoch+1:4d}  PSNR={psnr:.2f}  SSIM={ssim:.4f}")
            if psnr > best_psnr:
                best_psnr = psnr
                save_checkpoint(
                    {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                     'epoch': epoch, 'best_psnr': best_psnr},
                    os.path.join(save_dir, 'best.pth'),
                )
                print(f"  → New best PSNR {best_psnr:.2f}, checkpoint saved.")

        # Periodic checkpoint
        if (epoch + 1) % save_interval == 0:
            save_checkpoint(
                {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'epoch': epoch, 'best_psnr': best_psnr},
                os.path.join(save_dir, f'epoch_{epoch+1}.pth'),
            )

    print("Training complete.")


def main():
    parser = argparse.ArgumentParser(description="Train DI-TM")
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--resume', default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg, resume=args.resume)


if __name__ == '__main__':
    main()
