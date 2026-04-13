import numpy as np


# ---------------------------------------------------------------------------
# 1. apply_transform
# ---------------------------------------------------------------------------

def apply_transform(A: np.ndarray, Phi: np.ndarray) -> np.ndarray:
    """
    Apply unitary transform Φ along the tubes of a 3-way tensor.

    Parameters
    ----------
    A   : (n1, n2, n3) real or complex tensor
    Phi : (n3, n3) unitary matrix

    Returns
    -------
    A_bar : (n1, n2, n3) complex tensor  —  transformed domain
    """
    n1, n2, n3 = A.shape
    # Reshape to (n1*n2, n3), multiply each tube by Phi, reshape back
    A_flat = A.reshape(n1 * n2, n3)
    A_bar_flat = (Phi @ A_flat.T).T          # (n1*n2, n3)
    return A_bar_flat.reshape(n1, n2, n3)


# ---------------------------------------------------------------------------
# 2. inverse_transform
# ---------------------------------------------------------------------------

def inverse_transform(A_bar: np.ndarray, Phi: np.ndarray) -> np.ndarray:
    """
    Apply the inverse (conjugate-transpose) transform Φ^H along tubes.

    Roundtrip property:
      inverse_transform(apply_transform(A, Phi), Phi) ≈ A

    Parameters
    ----------
    A_bar : (n1, n2, n3) complex tensor in transformed domain
    Phi   : (n3, n3) unitary matrix

    Returns
    -------
    A : (n1, n2, n3) tensor
    """
    return apply_transform(A_bar, Phi.conj().T)


# ---------------------------------------------------------------------------
# 3. t_svd  —  Transformed tensor SVD
# ---------------------------------------------------------------------------

def t_svd(A: np.ndarray, Phi: np.ndarray):
    """
    Compute the transformed tensor SVD of A under transform Φ.

    Parameters
    ----------
    A   : (n1, n2, n3) real tensor
    Phi : (n3, n3) unitary matrix

    Returns
    -------
    U : (n1, n1, n3) tensor
    S : (n1, n2, n3) tensor (f-diagonal)
    V : (n2, n2, n3) tensor
    """
    n1, n2, n3 = A.shape
    A_bar = apply_transform(A, Phi)

    U_bar = np.zeros((n1, n1, n3), dtype=complex)
    S_bar = np.zeros((n1, n2, n3), dtype=complex)
    V_bar = np.zeros((n2, n2, n3), dtype=complex)

    for k in range(n3):
        Uk, sk, Vhk = np.linalg.svd(A_bar[:, :, k], full_matrices=True)
        U_bar[:, :, k] = Uk
        S_bar[:min(n1, n2), :min(n1, n2), k] = np.diag(sk)
        V_bar[:, :, k] = Vhk.conj().T

    U = inverse_transform(U_bar, Phi)
    S = inverse_transform(S_bar, Phi)
    V = inverse_transform(V_bar, Phi)

    return U, S, V


# ---------------------------------------------------------------------------
# 4. t_svt  —  Transformed tensor Singular Value Thresholding
# ---------------------------------------------------------------------------

def t_svt(Y: np.ndarray, tau: float, Phi: np.ndarray) -> np.ndarray:
    """
    Proximal operator of the transformed tensor nuclear norm (t-SVT).

    Solves:  min_Z  tau * ||Z||_TNN  +  0.5 * ||Z - Y||_F^2

    This is the key subroutine called every ADMM iteration.

    Parameters
    ----------
    Y   : (n1, n2, n3) real tensor
    tau : float > 0, singular value threshold
    Phi : (n3, n3) unitary matrix

    Returns
    -------
    Z : (n1, n2, n3) real tensor (thresholded)
    """
    n1, n2, n3 = Y.shape
    Y_bar = apply_transform(Y, Phi)
    Z_bar = np.zeros_like(Y_bar, dtype=complex)

    for k in range(n3):
        Uk, sk, Vhk = np.linalg.svd(Y_bar[:, :, k], full_matrices=False)
        sk_new = np.maximum(sk - tau, 0.0)
        Z_bar[:, :, k] = Uk @ np.diag(sk_new) @ Vhk

    Z = inverse_transform(Z_bar, Phi)
    return Z.real


# ---------------------------------------------------------------------------
# 5. tensor_nuclear_norm
# ---------------------------------------------------------------------------

def tensor_nuclear_norm(A: np.ndarray, Phi: np.ndarray) -> float:
    """
    Transformed tensor nuclear norm (TNN).

    TNN(A) = (1/n3) * Σ_k  Σ_j  σ_j( A_bar[:,:,k] )

    Parameters
    ----------
    A   : (n1, n2, n3) tensor
    Phi : (n3, n3) unitary matrix

    Returns
    -------
    tnn : float
    """
    n3 = A.shape[2]
    A_bar = apply_transform(A, Phi)
    tnn = 0.0
    for k in range(n3):
        s = np.linalg.svd(A_bar[:, :, k], compute_uv=False)
        tnn += s.sum()
    return float(tnn / n3)


# ---------------------------------------------------------------------------
# 6. tubal_rank
# ---------------------------------------------------------------------------

def tubal_rank(
    A: np.ndarray,
    Phi: np.ndarray,
    tol: float = 1e-10
) -> tuple:
    """
    Transformed tubal rank of A under transform Φ.

    Parameters
    ----------
    A   : (n1, n2, n3) tensor
    Phi : (n3, n3) unitary matrix
    tol : float — singular values below this are treated as zero

    Returns
    -------
    rank       : int — max of multi_rank
    multi_rank : list[int] — rank of each frontal slice in transform domain
    """
    n3 = A.shape[2]
    A_bar = apply_transform(A, Phi)
    multi_rank = []
    for k in range(n3):
        s = np.linalg.svd(A_bar[:, :, k], compute_uv=False)
        multi_rank.append(int(np.sum(s > tol)))
    return max(multi_rank), multi_rank


# ---------------------------------------------------------------------------
# 7. frobenius_norm
# ---------------------------------------------------------------------------

def frobenius_norm(A: np.ndarray) -> float:
    """Frobenius norm of tensor A."""
    return float(np.linalg.norm(A.ravel()))

