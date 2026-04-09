"""
core/metrics.py
Evaluation metrics for tensor completion quality assessment.

Provides:
  - PSNR (Peak Signal-to-Noise Ratio)
  - RSE  (Relative Squared Error)
  - SSIM (Structural Similarity Index, per-slice average)
"""

import numpy as np


def compute_psnr(original, recovered, max_val=None):
    """
    Compute Peak Signal-to-Noise Ratio between two tensors.

    Parameters
    ----------
    original : ndarray, shape (n1, n2, n3)
        Ground-truth tensor.
    recovered : ndarray, shape (n1, n2, n3)
        Recovered / reconstructed tensor.
    max_val : float or None
        Maximum possible pixel value. If None, uses max(|original|).

    Returns
    -------
    psnr : float
        PSNR in dB. Returns 100.0 if MSE is near zero.
    """
    mse = np.mean((original - recovered) ** 2)
    if mse < 1e-15:
        return 100.0
    if max_val is None:
        max_val = np.max(np.abs(original))
    if max_val < 1e-15:
        return 0.0
    psnr = 10.0 * np.log10(max_val ** 2 / mse)
    return float(psnr)


def compute_rse(original, recovered):
    """
    Compute Relative Squared Error (Frobenius).

    Parameters
    ----------
    original : ndarray
        Ground-truth tensor.
    recovered : ndarray
        Recovered tensor.

    Returns
    -------
    rse : float
        ||original - recovered||_F / ||original||_F
    """
    norm_orig = np.linalg.norm(original.ravel())
    if norm_orig < 1e-15:
        return 0.0
    rse = np.linalg.norm((original - recovered).ravel()) / norm_orig
    return float(rse)


def compute_ssim(original, recovered):
    """
    Compute average SSIM over all frontal slices.

    Parameters
    ----------
    original : ndarray, shape (n1, n2, n3)
        Ground-truth tensor with values in [0, 1].
    recovered : ndarray, shape (n1, n2, n3)
        Recovered tensor.

    Returns
    -------
    ssim_avg : float
        Mean SSIM across all frontal slices. In range [-1, 1].
    """
    try:
        from skimage.metrics import structural_similarity as ssim_fn
    except ImportError:
        # Fallback: luminance/contrast formula
        n3 = original.shape[2]
        data_range = float(np.max(np.abs(original))) or 1.0
        C1 = (0.01 * data_range) ** 2
        C2 = (0.03 * data_range) ** 2
        vals = []
        for k in range(n3):
            x = original[:, :, k].ravel()
            y = recovered[:, :, k].ravel()
            mu_x, mu_y = x.mean(), y.mean()
            sig_x = x.var(ddof=0)
            sig_y = y.var(ddof=0)
            sig_xy = float(np.cov(x, y, ddof=0)[0, 1])
            num = (2 * mu_x * mu_y + C1) * (2 * sig_xy + C2)
            den = (mu_x ** 2 + mu_y ** 2 + C1) * (sig_x + sig_y + C2)
            vals.append(num / den if den > 0 else 1.0)
        return float(np.mean(vals))

    n3 = original.shape[2]
    ssim_values = []

    # Determine data range
    data_range = max(np.max(original) - np.min(original),
                     np.max(recovered) - np.min(recovered))
    if data_range < 1e-15:
        data_range = 1.0

    for k in range(n3):
        s = ssim_fn(original[:, :, k], recovered[:, :, k],
                    data_range=data_range)
        ssim_values.append(s)

    return float(np.mean(ssim_values))
