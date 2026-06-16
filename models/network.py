import torch
import torch.nn as nn
import torch.nn.functional as F


class DITM(nn.Module):
    """
    Detection-Informed Tone Mapping network (Shopovska et al., Sensors 2023).

    Global branch: 256x256 full image → 64-dim context vector
    Local branch:  128x128 crop       → 128-channel feature map
    Fusion branch: concatenation      → 3-channel LDR output in [0,1]
    """

    def __init__(self):
        super().__init__()

        # Global branch – Figure 1: 6× strided 3×3 convs then one 4×4 conv → 1×1×64
        # 256 →s2→ 128 →s2→ 64 →s2→ 32 →s2→ 16 →s2→ 8 →s2→ 4 →4×4→ 1
        self.global_branch = nn.Sequential(
            nn.Conv2d(3,  64, kernel_size=3, stride=2, padding=1),  # 256→128
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 128→64
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 64→32
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 32→16
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 16→8
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 8→4
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=0),  # 4→1
            nn.ReLU(inplace=True),
        )

        # Local branch – preserves spatial resolution
        self.local_branch = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )

        # Fusion branch – 128 (local) + 64 (global) → 3
        self.fusion_branch = nn.Sequential(
            nn.Conv2d(192, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid(),
        )

        n_params = sum(p.numel() for p in self.parameters())
        print(f"[DITM] Trainable parameters: {n_params:,}")

    def forward(self, hdr_full, hdr_crop):
        """
        hdr_full : [B, 3, 256, 256]  – resized full image for global branch
        hdr_crop : [B, 3, 128, 128]  – object-centred or random crop
        Returns  : [B, 3, 128, 128]  in [0, 1]
        """
        global_feat = self.global_branch(hdr_full)          # [B, 64, 1, 1]
        local_feat = self.local_branch(hdr_crop)             # [B, 128, 128, 128]

        B, _, H, W = local_feat.shape
        global_feat = global_feat.view(B, 64, 1, 1).expand(B, 64, H, W)

        fused = torch.cat([local_feat, global_feat], dim=1)  # [B, 192, 128, 128]
        return self.fusion_branch(fused)                      # [B, 3, 128, 128]

    def forward_full(self, hdr_img):
        """
        Full-image inference (no crop).  The local branch is fully convolutional,
        so it can process any spatial resolution.

        hdr_img : [B, 3, H, W]  – normalized HDR image at any resolution
        Returns : [B, 3, H, W]  in [0, 1]
        """
        B, _, H, W = hdr_img.shape

        # Global branch always sees 256×256
        hdr_global = F.interpolate(hdr_img, size=(256, 256),
                                   mode='bilinear', align_corners=False)
        global_feat = self.global_branch(hdr_global)          # [B, 64, 1, 1]

        # Local branch on full resolution
        local_feat = self.local_branch(hdr_img)               # [B, 128, H, W]

        global_feat = global_feat.view(B, 64, 1, 1).expand(B, 64, H, W)

        fused = torch.cat([local_feat, global_feat], dim=1)   # [B, 192, H, W]
        return self.fusion_branch(fused)                       # [B, 3, H, W]
