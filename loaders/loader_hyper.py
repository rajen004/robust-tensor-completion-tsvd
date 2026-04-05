"""
loaders/loader_hyper.py  —  workItem 1
======================================
Loader for hyperspectral image datasets (Pavia University, Indian Pines, etc.).

Expected data formats:
  - .mat files  (scipy.io.loadmat)
  - .npy files  (numpy.load)

The tensor is cropped to a requested size and normalized to [0, 1].

Usage
-----
  tensor = load_hyperspectral("data/PaviaU.mat", crop_size=(100, 100, 30))
  # tensor.shape == (100, 100, 30), dtype float64, values in [0, 1]
"""

import os
import numpy as np


def load_hyperspectral(
    path: str,
    crop_size: tuple = (100, 100, 30),
    key: str = None
) -> np.ndarray:
    """
    Load a hyperspectral image from a .mat/.npy file or from a folder.

    Parameters
    ----------
    path      : str   — path to .mat/.npy file OR folder containing such files
    crop_size : tuple — (n1, n2, n3) spatial-spatial-spectral crop dimensions
    key       : str   — variable name inside .mat file (auto-detected if None)

    Returns
    -------
    tensor : (n1, n2, n3) float64 ndarray normalized to [0, 1]

    Raises
    ------
    FileNotFoundError — if path does not exist
    ValueError        — if the data cannot be loaded or is too small to crop
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Hyperspectral path not found: {path}")

    # Allow folder input: auto-select a hyperspectral file.
    if os.path.isdir(path):
        selected = _find_hyper_file_in_dir(path)
        if selected is None:
            raise ValueError(
                f"No .mat or .npy files found in folder: {path}"
            )
        print(f"  [loader_hyper] Using file: {selected}")
        path = selected

    ext = os.path.splitext(path)[1].lower()

    if ext == '.npy':
        data = np.load(path)
    elif ext == '.mat':
        import scipy.io as sio
        mat = sio.loadmat(path)
        if key is not None:
            if key not in mat:
                raise ValueError(
                    f"Key '{key}' not found in {path}. "
                    f"Available keys: {[k for k in mat if not k.startswith('__')]}"
                )
            data = mat[key]
        else:
            # Auto-detect: pick the largest non-metadata array
            candidates = {
                k: v for k, v in mat.items()
                if not k.startswith('__') and isinstance(v, np.ndarray) and v.ndim >= 2
            }
            if not candidates:
                raise ValueError(
                    f"No suitable array found in {path}. "
                    f"Keys: {list(mat.keys())}"
                )
            key = max(candidates, key=lambda k: candidates[k].size)
            data = candidates[key]
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Use .mat or .npy")

    data = np.asarray(data, dtype=np.float64)

    # Ensure 3-D
    if data.ndim == 2:
        data = data[:, :, np.newaxis]
    if data.ndim != 3:
        raise ValueError(
            f"Expected 3-D array, got shape {data.shape} (ndim={data.ndim})"
        )

    # Crop
    n1, n2, n3 = crop_size
    if data.shape[0] < n1 or data.shape[1] < n2 or data.shape[2] < n3:
        raise ValueError(
            f"Data shape {data.shape} is too small for crop_size {crop_size}"
        )
    data = data[:n1, :n2, :n3]

    # Normalize to [0, 1]
    dmin = data.min()
    dmax = data.max()
    if dmax - dmin > 0:
        data = (data - dmin) / (dmax - dmin)
    else:
        data = np.zeros_like(data)

    return data


def generate_synthetic_hyperspectral(
    crop_size: tuple = (100, 100, 30),
    rank: int = 5,
    seed: int = 0
) -> np.ndarray:
    """
    Generate a synthetic hyperspectral-like tensor for testing when the
    real dataset is unavailable.

    Creates a low-rank tensor with smooth spatial patterns and spectral
    signatures, mimicking real hyperspectral data characteristics.

    Parameters
    ----------
    crop_size : tuple — (n1, n2, n3)
    rank      : int   — approximate rank of the tensor
    seed      : int   — random seed

    Returns
    -------
    tensor : (n1, n2, n3) float64 in [0, 1]
    """
    rng = np.random.default_rng(seed)
    n1, n2, n3 = crop_size

    T = np.zeros((n1, n2, n3))
    for r in range(rank):
        # Spatial component: smooth 2-D Gaussian
        cx, cy = rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85)
        sx, sy = rng.uniform(0.15, 0.45), rng.uniform(0.15, 0.45)
        xs = np.linspace(0, 1, n1)
        ys = np.linspace(0, 1, n2)
        Xs, Ys = np.meshgrid(ys, xs)
        spatial = np.exp(-((Xs - cx) ** 2 / (2 * sy ** 2) +
                           (Ys - cy) ** 2 / (2 * sx ** 2)))

        # Spectral signature: smooth sinusoidal
        freq = rng.uniform(0.5, 3.0)
        phase = rng.uniform(0, 2 * np.pi)
        spectral = np.sin(np.linspace(0, freq * np.pi, n3) + phase)
        spectral = (spectral - spectral.min()) / (spectral.max() - spectral.min() + 1e-8)

        strength = rng.uniform(0.3, 1.0)
        T += strength * spatial[:, :, np.newaxis] * spectral[np.newaxis, np.newaxis, :]

    # Normalize to [0, 1]
    T = T - T.min()
    T = T / (T.max() + 1e-8)
    # Add small noise
    T = np.clip(T + rng.normal(0, 0.005, T.shape), 0, 1)
    return T


def _find_hyper_file_in_dir(folder: str) -> str:
    """
    Find a hyperspectral .mat/.npy file inside a folder.

    Preference order:
      1) Filename contains common benchmark names
      2) Largest .mat/.npy file by size
    """
    candidates = []
    for root, _, files in os.walk(folder):
        for name in files:
            ext = os.path.splitext(name)[1].lower()
            if ext in ('.mat', '.npy'):
                full = os.path.join(root, name)
                candidates.append(full)

    if not candidates:
        return None

    preferred_keys = (
        'paviau',
        'pavia',
        'indian_pines',
        'indian',
        'salinas',
    )
    lower_map = {c: os.path.basename(c).lower() for c in candidates}
    for key in preferred_keys:
        matched = [c for c, b in lower_map.items() if key in b]
        if matched:
            matched.sort()
            return matched[0]

    candidates.sort(key=lambda p: os.path.getsize(p), reverse=True)
    return candidates[0]
