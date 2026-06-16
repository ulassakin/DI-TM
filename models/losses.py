import torch
import torch.nn.functional as F


class DITMLoss(torch.nn.Module):
    """
    Combined L1 + cosine-similarity loss (Shopovska et al., eq. 1).

    L(Z, Y) = L1(Z, Y) + lambda_cs * L_CS(Z, Y)

    L_CS(Z, Y) = 1 - (1/N) * sum_i( dot(Z_i, Y_i) / (|Z_i|·|Y_i| + eps) )
    """

    def __init__(self, lambda_cs: float = 5.0, eps: float = 1e-8):
        super().__init__()
        self.lambda_cs = lambda_cs
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        """
        pred, target : [B, 3, H, W] in [0, 1]
        Returns      : (total_loss, l1_value, lcs_value)
        """
        B = pred.shape[0]

        l1 = F.l1_loss(pred, target)

        pred_flat = pred.view(B, 3, -1).permute(0, 2, 1)    # [B, N, 3]
        tgt_flat  = target.view(B, 3, -1).permute(0, 2, 1)  # [B, N, 3]
        cs = F.cosine_similarity(pred_flat, tgt_flat, dim=2, eps=self.eps)  # [B, N]
        l_cs = 1.0 - cs.mean()

        total = l1 + self.lambda_cs * l_cs
        return total, l1.item(), l_cs.item()
