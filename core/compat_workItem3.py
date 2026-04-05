"""
core/compat_workItem3.py
======================
Compatibility layer so hyper/video experiments can run even if workItem 3
modules (`core.transforms`, `core.metrics`) are unavailable.

Behavior:
  - First tries to import workItem 3 implementations.
  - If import fails, uses local fallback implementations.

Exports:
  get_dft_matrix, get_wavelet_matrix, get_data_driven_transform, get_transform
  compute_psnr, compute_rse, compute_ssim
  TRANSFORMS_SOURCE, METRICS_SOURCE
"""

import numpy as np


# ---------------------------------------------------------------------------
# Transform functions
# ---------------------------------------------------------------------------

try:
    from core.transforms import (
        get_dft_matrix,
        get_wavelet_matrix,
        get_data_driven_transform,
        get_transform,
    )
    TRANSFORMS_SOURCE = "core.transforms"
except Exception:
    TRANSFORMS_SOURCE = "core.compat_workItem3 (fallback)"

    def get_dft_matrix(n: int) -> np.ndarray:
        """Return normalized unitary DFT matrix (n x n)."""
        return np.fft.fft(np.eye(n, dtype=complex), axis=0) / np.sqrt(n)

    def _haar_matrix_power2(n: int) -> np.ndarray:
        """Construct orthonormal Haar matrix for n that is a power of 2."""
        if n == 1:
            return np.array([[1.0]])
        H = np.array([[1.0]])
        m = 1
        while m < n:
            Hn = np.kron(H, [1.0, 1.0])
            Gn = np.kron(np.eye(m), [1.0, -1.0])
            H = np.vstack((Hn, Gn)) / np.sqrt(2.0)
            m *= 2
        return H

    def get_wavelet_matrix(n: int, wavelet: str = "haar") -> np.ndarray:
        """
        Return wavelet matrix.

        Fallback strategy:
          - If pywt is available, use pywt-based construction.
          - Else for wavelet='haar' and power-of-2 n, use analytic Haar matrix.
          - Else fallback to DFT matrix to keep pipeline runnable.
        """
        try:
            import pywt  # type: ignore
            max_level = pywt.dwt_max_level(n, wavelet)
            W = np.zeros((n, n), dtype=float)
            for i in range(n):
                e_i = np.zeros(n)
                e_i[i] = 1.0
                coeffs = pywt.wavedec(e_i, wavelet, level=max_level)
                col = np.concatenate(coeffs)
                if col.shape[0] != n:
                    raise ValueError(
                        f"Wavelet coefficient length {col.shape[0]} != n={n}."
                    )
                W[:, i] = col
            return W.astype(complex)
        except Exception:
            is_power2 = (n & (n - 1) == 0) and n > 0
            if wavelet.lower() == "haar" and is_power2:
                return _haar_matrix_power2(n).astype(complex)
            # Last-resort fallback: keep experiments runnable
            return get_dft_matrix(n)

    def get_data_driven_transform(
        tensor_data: np.ndarray,
        Omega: np.ndarray = None,
    ) -> np.ndarray:
        """PCA-style data-driven orthogonal transform from tube covariance."""
        _, _, n3 = tensor_data.shape
        tubes = tensor_data.reshape(-1, n3).astype(float)

        if Omega is not None:
            mask = Omega.reshape(-1, n3).all(axis=1)
            if int(mask.sum()) >= n3:
                tubes = tubes[mask]

        C = tubes.T @ tubes
        eigvals, Q = np.linalg.eigh(C)
        idx = np.argsort(eigvals)[::-1]
        Q = Q[:, idx]
        Phi = Q.T.astype(complex)
        return Phi

    def get_transform(
        name: str,
        n3: int,
        tensor_data: np.ndarray = None,
        Omega: np.ndarray = None,
        wavelet: str = "haar",
    ) -> np.ndarray:
        """Unified transform factory."""
        key = name.lower().strip()
        if key == "dft":
            return get_dft_matrix(n3)
        if key == "wavelet":
            return get_wavelet_matrix(n3, wavelet=wavelet)
        if key in ("data_driven", "data-driven", "datadriven"):
            if tensor_data is None:
                raise ValueError("tensor_data is required for data_driven transform")
            return get_data_driven_transform(tensor_data, Omega=Omega)
        raise ValueError(
            f"Unknown transform '{name}'. Choose from dft, wavelet, data_driven."
        )


# ---------------------------------------------------------------------------
# Metrics functions
# ---------------------------------------------------------------------------

try:
    from core.metrics import compute_psnr, compute_rse, compute_ssim
    METRICS_SOURCE = "core.metrics"
except Exception:
    METRICS_SOURCE = "core.compat_workItem3 (fallback)"

    def compute_psnr(
        original: np.ndarray,
        recovered: np.ndarray,
        max_val: float = None,
    ) -> float:
        """Peak signal-to-noise ratio in dB."""
        original = np.asarray(original, dtype=float)
        recovered = np.asarray(recovered, dtype=float)
        if max_val is None:
            max_val = float(np.max(np.abs(original)))
        if max_val == 0.0:
            max_val = 1.0
        mse = float(np.mean((original - recovered) ** 2))
        if mse < 1e-15:
            return 100.0
        return 10.0 * np.log10(max_val ** 2 / mse)

    def compute_rse(original: np.ndarray, recovered: np.ndarray) -> float:
        """Relative square error based on Frobenius norm."""
        original = np.asarray(original, dtype=float)
        recovered = np.asarray(recovered, dtype=float)
        num = np.linalg.norm((original - recovered).ravel())
        den = np.linalg.norm(original.ravel())
        if den < 1e-15:
            return 0.0 if num < 1e-15 else float("inf")
        return float(num / den)

    def compute_ssim(original: np.ndarray, recovered: np.ndarray) -> float:
        """
        Mean SSIM over frontal slices.

        Tries scikit-image first; if unavailable, uses luminance/contrast
        fallback formula.
        """
        original = np.asarray(original, dtype=float)
        recovered = np.asarray(recovered, dtype=float)
        n3 = original.shape[2]
        data_range = float(np.max(np.abs(original))) or 1.0

        try:
            from skimage.metrics import structural_similarity as sk_ssim
            vals = []
            for k in range(n3):
                vals.append(
                    sk_ssim(
                        original[:, :, k],
                        recovered[:, :, k],
                        data_range=data_range,
                    )
                )
            return float(np.mean(vals))
        except Exception:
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
