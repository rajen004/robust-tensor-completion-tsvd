"""
core/transforms.py
Unitary transform constructions for transformed t-SVD.

Provides three transform families:
  1. DFT (Discrete Fourier Transform)
  2. Wavelet (Haar, db2, db4, etc. via PyWavelets)
  3. Data-driven (PCA on tensor tubes)

All returned matrices are (n3, n3) complex128 and unitary: Phi^H @ Phi ≈ I.
"""

import numpy as np
import pywt


def get_dft_matrix(n):
    """
    Construct the normalized DFT matrix of size (n, n).

    Parameters
    ----------
    n : int
        Tube dimension size.

    Returns
    -------
    Phi : ndarray, shape (n, n), dtype complex128
        Unitary DFT matrix with F[j,k] = (1/sqrt(n)) * exp(-2*pi*i*j*k/n).
    """
    Phi = np.fft.fft(np.eye(n), axis=0) / np.sqrt(n)
    return Phi.astype(np.complex128)


def get_wavelet_matrix(n, wavelet='haar'):
    """
    Construct an orthogonal wavelet transform matrix of size (n, n).

    Uses PyWavelets (pywt) to build the matrix by applying the wavelet
    decomposition to each standard basis vector.

    Parameters
    ----------
    n : int
        Tube dimension size. Should be a power of 2 for clean decomposition.
    wavelet : str
        Wavelet name (e.g. 'haar', 'db2', 'db4').

    Returns
    -------
    W : ndarray, shape (n, n), dtype float64
        Orthogonal wavelet transform matrix.
    """
    if n < 2:
        return np.eye(n, dtype=np.float64)

    max_level = pywt.dwt_max_level(n, pywt.Wavelet(wavelet).dec_len)
    if max_level < 1:
        max_level = 1

    # Use 'periodization' mode to guarantee total coefficients == n
    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        e_i = np.zeros(n, dtype=np.float64)
        e_i[i] = 1.0
        coeffs = pywt.wavedec(e_i, wavelet, mode='periodization', level=max_level)
        vec = np.concatenate(coeffs)
        W[:len(vec), i] = vec[:n]

    # Ensure orthogonality via QR if pywt introduces small deviations
    Q, R = np.linalg.qr(W)
    # Fix sign ambiguity: ensure diagonal of R is positive
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1
    W = Q * signs[np.newaxis, :]

    return W


def get_data_driven_transform(tensor_data, Omega=None):
    """
    Construct a data-driven orthogonal transform via PCA on tensor tubes.

    Parameters
    ----------
    tensor_data : ndarray, shape (n1, n2, n3)
        The (possibly incomplete) tensor.
    Omega : ndarray, shape (n1, n2, n3), dtype bool, or None
        Observation mask. If given, only fully-observed tubes are used.

    Returns
    -------
    Phi : ndarray, shape (n3, n3), dtype float64
        Orthogonal transform matrix (eigenvectors as rows, sorted by
        descending eigenvalue).
    """
    n1, n2, n3 = tensor_data.shape
    tubes = tensor_data.reshape(-1, n3)  # (n1*n2, n3)

    if Omega is not None:
        mask_tubes = Omega.reshape(-1, n3)
        fully_observed = mask_tubes.all(axis=1)
        if np.sum(fully_observed) >= n3:
            tubes = tubes[fully_observed]
        # else: fall back to using all tubes (with zeros at missing entries)

    # Covariance matrix
    C = tubes.T @ tubes  # (n3, n3)

    # Eigendecompose (eigh returns ascending order)
    eigenvalues, Q = np.linalg.eigh(C)

    # Sort descending
    idx = np.argsort(eigenvalues)[::-1]
    Q = Q[:, idx]

    # Phi = eigenvectors as rows
    Phi = Q.T

    return Phi.astype(np.float64)


def get_transform(name, n3, tensor_data=None, Omega=None, wavelet='haar'):
    """
    Unified factory for obtaining a unitary transform matrix.

    Parameters
    ----------
    name : str
        One of 'dft', 'wavelet', 'data_driven'.
    n3 : int
        Tube dimension size.
    tensor_data : ndarray or None
        Required for 'data_driven'. Shape (n1, n2, n3).
    Omega : ndarray or None
        Observation mask for 'data_driven'.
    wavelet : str
        Wavelet name for 'wavelet' transform.

    Returns
    -------
    Phi : ndarray, shape (n3, n3), dtype complex128
        Unitary transform matrix.
    """
    if name == 'dft':
        return get_dft_matrix(n3)
    elif name == 'wavelet':
        W = get_wavelet_matrix(n3, wavelet=wavelet)
        return W.astype(np.complex128)
    elif name in ('data_driven', 'data-driven', 'datadriven'):
        if tensor_data is None:
            raise ValueError("tensor_data is required for data_driven transform")
        Phi = get_data_driven_transform(tensor_data, Omega)
        return Phi.astype(np.complex128)
    else:
        raise ValueError(f"Unknown transform name: '{name}'. "
                         f"Choose from 'dft', 'wavelet', 'data_driven'.")
