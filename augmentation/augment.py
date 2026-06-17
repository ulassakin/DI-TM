import math
import numpy as np


def kelvin_to_rgb(K: float):
    """
    Tanner Helland's algorithm for converting a colour temperature in Kelvin
    to approximate RGB multipliers, each in [0, 1].
    """
    K = max(1000.0, min(40000.0, K))
    tmp = K / 100.0

    # Red
    if tmp <= 66:
        r = 255.0
    else:
        r = 329.698727446 * ((tmp - 60) ** -0.1332047592)
        r = max(0.0, min(255.0, r))

    # Green
    if tmp <= 66:
        g = 99.4708025861 * math.log(tmp) - 161.1195681661
    else:
        g = 288.1221695283 * ((tmp - 60) ** -0.0755148492)
    g = max(0.0, min(255.0, g))

    # Blue
    if tmp >= 66:
        b = 255.0
    elif tmp <= 19:
        b = 0.0
    else:
        b = 138.5177312231 * math.log(tmp - 10) - 305.0447927307
        b = max(0.0, min(255.0, b))

    return r / 255.0, g / 255.0, b / 255.0


class HDRAugmentor:
    """
    All four augmentations described in Shopovska et al. (Sensors 2023) sec 3.3.

    All operations work on float32 numpy arrays with values in [0, 1].
    """

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, hdr_img: np.ndarray, ldr_img: np.ndarray,
                 is_nighttime: bool = False):
        """
        hdr_img  : float32 [H, W, 3] in [0, 1]
        ldr_img  : float32 [H, W, 3] in [0, 1]
        Returns  : augmented (hdr_img, ldr_img)
        """
        hdr_img = hdr_img.copy().astype(np.float32)
        ldr_img = ldr_img.copy().astype(np.float32)

        aug_cfg = self.cfg

        # Step 1 – dark image enhancement (applied to LDR ground truth)
        de_cfg = aug_cfg.get('dark_enhance', {})
        if de_cfg.get('enabled', True):
            ldr_img = self._dark_enhance(ldr_img, de_cfg)

        # Step 2 – noise augmentation (applied to HDR input)
        n_cfg = aug_cfg.get('noise', {})
        if n_cfg.get('enabled', True):
            hdr_img = self._noise(hdr_img, n_cfg)

        # Step 3 – contrast augmentation (applied to HDR input)
        c_cfg = aug_cfg.get('contrast', {})
        if c_cfg.get('enabled', True):
            hdr_img = self._contrast(hdr_img, c_cfg)

        # Step 4 – colour temperature shift (applied to HDR input)
        ct_cfg = aug_cfg.get('color_temp', {})
        if ct_cfg.get('enabled', True):
            hdr_img = self._color_temp(hdr_img, ct_cfg)

        return hdr_img, ldr_img

    # ------------------------------------------------------------------
    # Individual augmentation methods
    # ------------------------------------------------------------------

    def _dark_enhance(self, ldr_img: np.ndarray, cfg: dict) -> np.ndarray:
        threshold = cfg.get('night_threshold', 0.3)
        stop_range = cfg.get('exposure_stop_range', [0.5, 1.5])
        gamma = cfg.get('gamma', 2.2)

        if ldr_img.mean() < threshold:
            s = np.random.uniform(*stop_range)
            ldr_img = (ldr_img ** gamma * (2 ** s)) ** (1.0 / gamma)
            ldr_img = np.clip(ldr_img, 0.0, 1.0)
        return ldr_img

    def _noise(self, hdr_img: np.ndarray, cfg: dict) -> np.ndarray:
        min_frac = cfg.get('min_noise_frac', 0.002)
        max_frac = cfg.get('max_noise_frac', 0.20)

        noise_frac = np.random.uniform(min_frac, max_frac)
        # Signal-dependent Gaussian approximation of Poisson noise
        std = noise_frac * np.sqrt(hdr_img + 1e-8)
        noise = np.random.normal(0.0, std).astype(np.float32)
        return np.clip(hdr_img + noise, 0.0, 1.0)

    def _contrast(self, hdr_img: np.ndarray, cfg: dict) -> np.ndarray:
        gamma_range   = cfg.get('gamma_range',    [1.0, 3.0])
        sigmoid_range = cfg.get('sigmoid_k_range', [4.0, 12.0])
        shadow_c      = cfg.get('shadow_c',        0.004)
        shadow_t_range = cfg.get('shadow_t_range', [0.6, 0.7])

        choice = np.random.randint(0, 3)

        if choice == 0:
            # Option A – gamma expansion (easy)
            gamma_val = np.random.uniform(*gamma_range)
            lum = 0.2126*hdr_img[:,:,0] + 0.7152*hdr_img[:,:,1] + 0.0722*hdr_img[:,:,2]
            lum_mapped = lum ** gamma_val
            ratio = lum_mapped / (lum + 1e-8)
            hdr_img = hdr_img * ratio[:,:,np.newaxis]

        elif choice == 1:
            # Option B – sigmoid contrast stretching (medium)
            k = np.random.uniform(*sigmoid_range)
            hdr_img = hdr_img / (1.0 + np.exp(-k * hdr_img))
            lo, hi = hdr_img.min(), hdr_img.max()
            hdr_img = (hdr_img - lo) / (hi - lo + 1e-8)

        else:
            # Option C – selective shadow suppression (challenging)
            t = np.random.uniform(*shadow_t_range)
            S = 1.0 / (1.0 + np.exp(-20.0 * (hdr_img - t)))
            compressed = shadow_c * hdr_img
            hdr_img = (1.0 - S) * compressed + S * hdr_img

        return np.clip(hdr_img, 0.0, 1.0)

    def _color_temp(self, hdr_img: np.ndarray, cfg: dict) -> np.ndarray:
        min_k = cfg.get('min_k', 2000)
        max_k = cfg.get('max_k', 10000)

        K = np.random.uniform(min_k, max_k)
        r, g, b = kelvin_to_rgb(K)
        hdr_img = hdr_img.copy()
        hdr_img[:, :, 0] *= r
        hdr_img[:, :, 1] *= g
        hdr_img[:, :, 2] *= b
        return np.clip(hdr_img, 0.0, 1.0)
