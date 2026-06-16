import warnings

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    """pred, gt: uint8 [H, W, 3] in [0, 255]."""
    return peak_signal_noise_ratio(gt, pred, data_range=255)


def compute_ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    """pred, gt: uint8 [H, W, 3] in [0, 255]."""
    try:
        # scikit-image >= 0.19
        return structural_similarity(gt, pred, channel_axis=-1, data_range=255)
    except TypeError:
        # older API
        return structural_similarity(gt, pred, multichannel=True, data_range=255)


def compute_tmqi(pred: np.ndarray, hdr_ref: np.ndarray = None) -> float:
    """
    Tone-Mapping Quality Index (Yeganeh & Wang, 2012).

    A full implementation requires the original HDR source for structural
    fidelity comparison.  Install pyfvvdp or a reference TMQI script for
    accurate results.  This stub returns NaN and logs a warning.
    """
    warnings.warn(
        "TMQI is not fully implemented.  Provide a reference TMQI script or "
        "install pyfvvdp for accurate results.  Returning NaN.",
        UserWarning,
        stacklevel=2,
    )
    return float("nan")


def compute_metrics(pred_ldr: np.ndarray, gt_ldr: np.ndarray) -> dict:
    """
    pred_ldr, gt_ldr : uint8 [H, W, 3] in [0, 255]
    Returns           : dict with keys 'psnr', 'ssim'
    """
    psnr = compute_psnr(pred_ldr, gt_ldr)
    ssim = compute_ssim(pred_ldr, gt_ldr)
    return {"psnr": psnr, "ssim": ssim}
