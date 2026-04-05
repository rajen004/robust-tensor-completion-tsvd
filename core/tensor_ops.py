"""
core/tensor_ops.py  —  Person 1
=================================
Core tensor algebra operations for the transformed t-SVD framework:

  apply_transform      — Φ·A along tubes
  inverse_transform    — Φ^H·A_bar along tubes
  t_svd                — transformed tensor SVD
  t_svt                — transformed tensor singular value thresholding (proximal op)
  tensor_nuclear_norm  — transformed TNN
  tubal_rank           — transformed tubal rank
  frobenius_norm       — Frobenius norm wrapper

Reference:
  Song, Ng, Zhang — "Robust tensor completion via transformed tensor
  singular value decomposition", Numer. Linear Algebra Appl., 27(3):e2299, 2020.

All transforms are (n3, n3) complex128 unitary matrices Φ such that Φ^H Φ = I.
"""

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


# ---------------------------------------------------------------------------
# Unit tests  (run: python core/tensor_ops.py)
# ---------------------------------------------------------------------------

def _run_tests():
    import sys
    sys.path.insert(0, '..')
    from core.transforms import get_dft_matrix

    passed = 0
    failed = 0

    def check(name, condition, msg=""):
        nonlocal passed, failed
        if condition:
            print(f"  PASS  {name}")
            passed += 1
        else:
            print(f"  FAIL  {name}  {msg}")
            failed += 1

    print("=" * 60)
    print("core/tensor_ops.py  —  Unit Tests")
    print("=" * 60)

    rng = np.random.default_rng(42)

    # --- apply_transform / inverse_transform roundtrip ---
    print("\n[Transform roundtrip]")
    for shape in [(8, 6, 4), (10, 10, 8), (5, 3, 16)]:
        n3 = shape[2]
        Phi = get_dft_matrix(n3)
        A = rng.standard_normal(shape)
        A_rt = inverse_transform(apply_transform(A, Phi), Phi).real
        err = np.max(np.abs(A - A_rt))
        check(f"  roundtrip shape={shape}", err < 1e-10,
              f"max_err={err:.2e}")

    # --- t_svd roundtrip ---
    print("\n[t-SVD roundtrip]")
    shape = (8, 6, 4)
    n3 = shape[2]
    Phi = get_dft_matrix(n3)
    A = rng.standard_normal(shape)
    U, S, V = t_svd(A, Phi)

    # Reconstruct: A_recon = U *_Phi S *_Phi V^T
    # In transform domain: A_bar = U_bar * S_bar * V_bar^H
    U_bar = apply_transform(U, Phi)
    S_bar = apply_transform(S, Phi)
    V_bar = apply_transform(V, Phi)
    A_bar_recon = np.zeros_like(U_bar[:, :shape[1], :])
    for k in range(n3):
        A_bar_recon[:, :, k] = U_bar[:, :, k] @ S_bar[:, :, k] @ V_bar[:, :, k].conj().T
    A_recon = inverse_transform(A_bar_recon, Phi).real
    err = np.max(np.abs(A - A_recon))
    check(f"  t_svd roundtrip (8,6,4)", err < 1e-10, f"max_err={err:.2e}")

    # --- t_svt with tau=0 ---
    print("\n[t-SVT]")
    Y = rng.standard_normal((8, 6, 4))
    Z0 = t_svt(Y, 0.0, Phi)
    err = np.max(np.abs(Y - Z0))
    check("  t_svt(Y, 0, Phi) ≈ Y", err < 1e-10, f"max_err={err:.2e}")

    # --- t_svt with huge tau ---
    Z_big = t_svt(Y, 1e10, Phi)
    check("  t_svt(Y, 1e10, Phi) ≈ 0",
          np.max(np.abs(Z_big)) < 1e-5,
          f"max_val={np.max(np.abs(Z_big)):.2e}")

    # --- t_svt reduces norm ---
    Z_mid = t_svt(Y, 1.0, Phi)
    check("  t_svt reduces Frobenius norm",
          frobenius_norm(Z_mid) <= frobenius_norm(Y) + 1e-10)

    # --- tubal_rank of known-rank tensor ---
    print("\n[Tubal rank]")
    # Build a rank-3 real tensor with exact tubal rank under DFT.
    # For a real tensor the DFT slices have conjugate symmetry:
    #   A_hat[:,:,k] = conj(A_hat[:,:,n3-k])
    # We construct in the FFT domain with this symmetry, then ifft back.
    n1, n2, n3_ = 10, 8, 4
    Phi4 = get_dft_matrix(n3_)
    rank_target = 3
    L_hat = np.zeros((n1, n2, n3_), dtype=complex)
    # Slice 0: real
    U0 = np.linalg.qr(rng.standard_normal((n1, rank_target)))[0]
    V0 = np.linalg.qr(rng.standard_normal((n2, rank_target)))[0]
    s0 = rng.uniform(1, 10, size=rank_target)
    L_hat[:, :, 0] = U0 @ np.diag(s0) @ V0.T
    # Slice n3/2 (real, since n3 is even)
    U2 = np.linalg.qr(rng.standard_normal((n1, rank_target)))[0]
    V2 = np.linalg.qr(rng.standard_normal((n2, rank_target)))[0]
    s2 = rng.uniform(1, 10, size=rank_target)
    L_hat[:, :, 2] = U2 @ np.diag(s2) @ V2.T
    # Slice 1: complex, slice 3 = conj(slice 1)
    U1r = np.linalg.qr(rng.standard_normal((n1, rank_target)))[0]
    U1i = np.linalg.qr(rng.standard_normal((n1, rank_target)))[0]
    V1r = np.linalg.qr(rng.standard_normal((n2, rank_target)))[0]
    V1i = np.linalg.qr(rng.standard_normal((n2, rank_target)))[0]
    # Use a simple rank-target construction for the complex slice
    A1 = (U1r + 1j * U1i)[:, :rank_target] @ np.diag(rng.uniform(1, 10, rank_target)) @ (V1r + 1j * V1i)[:, :rank_target].conj().T
    L_hat[:, :, 1] = A1
    L_hat[:, :, 3] = A1.conj()  # conjugate symmetry
    L = np.real(np.fft.ifft(L_hat, axis=2))
    # fft-based tubal rank: singular values of fft slices. Since DFT matrix
    # = fft/sqrt(n), ranks are the same.
    r, mr = tubal_rank(L, Phi4)
    check(f"  tubal_rank of rank-{rank_target} tensor = {r}",
          r == rank_target, f"got {r}")

    # --- TNN ---
    print("\n[Tensor nuclear norm]")
    tnn_val = tensor_nuclear_norm(Y, Phi)
    check("  TNN > 0", tnn_val > 0, f"tnn={tnn_val}")
    tnn_zero = tensor_nuclear_norm(np.zeros((4, 3, 2)), get_dft_matrix(2))
    check("  TNN(zeros) = 0", abs(tnn_zero) < 1e-15)

    # --- Frobenius norm ---
    print("\n[Frobenius norm]")
    A_ones = np.ones((2, 3, 4))
    check("  frobenius_norm(ones(2,3,4))",
          abs(frobenius_norm(A_ones) - np.sqrt(24)) < 1e-12)

    print(f"\n{'=' * 60}")
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    return failed == 0


if __name__ == "__main__":
    import sys
    ok = _run_tests()
    sys.exit(0 if ok else 1)
