import numpy as np
import cv2


def _to_uint8(img: np.ndarray) -> np.ndarray:
    """Convert float32 [0,1] or uint8 array to uint8 [0,255]."""
    if img.dtype != np.uint8:
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return img


def save_comparison(hdr_img: np.ndarray, pred_ldr: np.ndarray,
                    gt_ldr: np.ndarray, save_path: str):
    """
    Save side-by-side comparison: HDR (linearly scaled) | Predicted LDR | GT LDR.

    All inputs: float32 [H, W, 3] in [0, 1] (RGB).
    """
    hdr_vis  = _to_uint8(hdr_img)
    pred_vis = _to_uint8(pred_ldr)
    gt_vis   = _to_uint8(gt_ldr)

    def _resize(img, h, w):
        if img.shape[0] != h or img.shape[1] != w:
            img = cv2.resize(img, (w, h))
        return img

    hdr_vis  = _resize(hdr_vis,  pred_vis.shape[0], pred_vis.shape[1])
    gt_vis   = _resize(gt_vis,   pred_vis.shape[0], pred_vis.shape[1])

    # Concatenate horizontally (convert RGB→BGR for OpenCV saving)
    row = np.concatenate([
        cv2.cvtColor(hdr_vis,  cv2.COLOR_RGB2BGR),
        cv2.cvtColor(pred_vis, cv2.COLOR_RGB2BGR),
        cv2.cvtColor(gt_vis,   cv2.COLOR_RGB2BGR),
    ], axis=1)

    cv2.imwrite(save_path, row)


def save_tone_mapped(pred_ldr: np.ndarray, save_path: str):
    """
    Save predicted LDR image.

    pred_ldr : float32 [H, W, 3] in [0, 1] (RGB) or uint8 [H, W, 3].
    """
    img = _to_uint8(pred_ldr)
    cv2.imwrite(save_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
