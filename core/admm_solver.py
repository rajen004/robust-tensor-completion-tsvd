"""
core/admm_solver.py  —  workItem 2
==================================
ADMM-based solver for Robust Tensor Completion via Transformed t-SVD.

Implements the sGS-ADMM (symmetric Gauss-Seidel ADMM) algorithm from:

  Song, Ng, Zhang — "Robust tensor completion via transformed tensor
  singular value decomposition", Numer. Linear Algebra Appl., 27(3):e2299, 2020.

Functions:
  soft_threshold             — element-wise soft-thresholding (l1 proximal)
  sample_operator            — mask-based sampling operator
  generate_problem           — create corrupted + incomplete tensor from ground truth
  robust_tensor_completion   — sGS-ADMM main loop (the optimization engine)

Dependencies:
  core.tensor_ops  — t_svt, frobenius_norm, tensor_nuclear_norm
"""

import numpy as np
from core.tensor_ops import t_svt, frobenius_norm, tensor_nuclear_norm


# ---------------------------------------------------------------------------
# 1. soft_threshold  (proximal of l1 norm)
# ---------------------------------------------------------------------------

def soft_threshold(X: np.ndarray, tau: float) -> np.ndarray:
    """
    Element-wise soft-thresholding (shrinkage) operator.

    Proximal operator of tau * ||X||_1:
      S_tau(x) = sign(x) * max(|x| - tau, 0)

    Equivalent to MATLAB's prox_l1.m:
      x = max(0, b - lambda) + min(0, b + lambda)

    Parameters
    ----------
    X   : ndarray of any shape
    tau : float > 0, threshold level

    Returns
    -------
    ndarray, same shape as X
    """
    return np.sign(X) * np.maximum(np.abs(X) - tau, 0.0)


# ---------------------------------------------------------------------------
# 2. sample_operator
# ---------------------------------------------------------------------------

def sample_operator(X: np.ndarray, Omega: np.ndarray) -> np.ndarray:
    """
    Sampling operator P_Omega: keep entries where Omega is True, zero elsewhere.

    Parameters
    ----------
    X     : (n1, n2, n3) tensor
    Omega : (n1, n2, n3) boolean mask (True = observed)

    Returns
    -------
    (n1, n2, n3) tensor with zeros at unobserved positions
    """
    return X * Omega


# ---------------------------------------------------------------------------
# 3. generate_problem
# ---------------------------------------------------------------------------

def generate_problem(
    tensor_true: np.ndarray,
    sample_ratio: float,
    corrupt_ratio: float,
    seed: int = None
) -> tuple:
    """
    Generate a robust tensor completion problem from ground truth.

    Steps:
      a) Sample Omega: each entry observed independently with P(obs) = sample_ratio
      b) Among observed entries, corrupt a fraction = corrupt_ratio
      c) Corrupted values are uniform random in [-C, C] where C = max(|tensor_true|)
      d) S_true is nonzero only at corrupted observed positions
      e) M_observed = P_Omega(tensor_true + S_true)

    Parameters
    ----------
    tensor_true    : (n1, n2, n3) ground truth tensor
    sample_ratio   : float in (0, 1], fraction of entries to observe
    corrupt_ratio  : float in [0, 1), fraction of observed entries to corrupt
    seed           : int, random seed for reproducibility

    Returns
    -------
    M_observed : (n1, n2, n3) observed tensor (0 at unobserved positions)
    Omega      : (n1, n2, n3) boolean mask
    S_true     : (n1, n2, n3) ground truth sparse corruption
    """
    rng = np.random.default_rng(seed)
    shape = tensor_true.shape

    # (a) Random sampling mask
    Omega = rng.random(shape) < sample_ratio

    # (b) Select corrupted positions among observed entries
    C = float(np.max(np.abs(tensor_true)))
    n_obs = int(Omega.sum())
    n_corrupt = int(corrupt_ratio * n_obs)

    obs_indices = np.argwhere(Omega)
    corrupt_sel = rng.choice(len(obs_indices), n_corrupt, replace=False)
    corrupt_indices = obs_indices[corrupt_sel]

    # (c) Create sparse corruption tensor
    S_true = np.zeros(shape)
    for idx in corrupt_indices:
        S_true[tuple(idx)] = rng.uniform(-C, C)

    # (d) Build observed tensor
    M_observed = np.zeros(shape)
    M_observed[Omega] = (tensor_true + S_true)[Omega]

    return M_observed, Omega, S_true


# ---------------------------------------------------------------------------
# 4. robust_tensor_completion  (sGS-ADMM)
# ---------------------------------------------------------------------------

def robust_tensor_completion(
    M_observed: np.ndarray,
    Omega: np.ndarray,
    Phi: np.ndarray,
    lam: float = None,
    beta: float = 0.05,
    gamma: float = 1.618,
    mu_max: float = 1e6,
    max_iter: int = 500,
    tol: float = 5e-4,
    verbose: bool = False
) -> tuple:
    """
    Solve the robust tensor completion problem via sGS-ADMM.

    Model:
      min_{L, E}  ||L||_TNN,Phi  +  lam * ||E||_1
      s.t.        P_Omega(L + E) = P_Omega(M_observed)

    This implements the sGS-ADMM (symmetric Gauss-Seidel ADMM) from the
    MATLAB reference TNN.m / UTNN.m.  Variables:
      L — low-rank tensor component
      E — sparse corruption component
      Z — dual variable (Lagrange multiplier)
      M — auxiliary variable enforcing the data-fidelity constraint

    Each iteration:
      1. Mbar update: Mbar = L + E - Z/beta;  Mbar[Omega] = M_observed[Omega]
      2. L update:    L = t_svt(Mbar + Z/beta - E, 1/beta, Phi)
      3. M update:    M = L + E - Z/beta;  M[Omega] = M_observed[Omega]
      4. E update:    E = soft_threshold(M + Z/beta - L, lam/beta)
      5. Z update:    Z = Z - gamma * beta * (L + E - M)
      6. Convergence: KKT residuals after 30 iterations

    Parameters
    ----------
    M_observed : (n1, n2, n3) observed tensor (0 at unobserved positions)
    Omega      : (n1, n2, n3) boolean mask (True = observed)
    Phi        : (n3, n3) unitary transform matrix
    lam        : float, sparsity regularization weight
                 (default: 2/sqrt(max(n1,n2)*n3), matching MATLAB reference)
    beta       : float, ADMM penalty parameter (default: 0.05)
    gamma      : float, dual step size (default: 1.618, over-relaxation)
    mu_max     : float, unused (kept for API compatibility)
    max_iter   : int, maximum iterations
    tol        : float, KKT convergence tolerance
    verbose    : bool, print progress every 50 iterations

    Returns
    -------
    L    : (n1, n2, n3) recovered low-rank tensor
    E    : (n1, n2, n3) recovered sparse corruption
    info : dict with keys:
             'iterations'  — int, number of iterations run
             'converged'   — bool
             'rel_change'  — list[float], ||L_new - L_old||/||L_old|| per iter
             'objective'   — list[float], TNN(L) + lam*||E||_1 per iter
             'kkt_eta'     — list[float], max KKT residual per iter (after iter 30)
    """
    n1, n2, n3 = M_observed.shape

    if lam is None:
        lam = 2.0 / np.sqrt(max(n1, n2) * n3)

    # --- Initialization (matching MATLAB: all zeros) ---
    L = np.zeros((n1, n2, n3))
    E = np.zeros((n1, n2, n3))
    Z = np.zeros((n1, n2, n3))

    BarOmega = ~Omega                       # complement of observation mask

    rel_changes = []
    objective   = []
    kkt_etas    = []
    converged   = False

    for it in range(max_iter):
        L_prev = L.copy()

        # ---- Step 1: Mbar update ----
        # On Omega: use observed data;  off Omega: use current estimate
        Mbar = L + E - Z / beta
        Mbar[Omega] = M_observed[Omega]

        # ---- Step 2: L update (t-SVT proximal of TNN) ----
        L = t_svt(Mbar + Z / beta - E, 1.0 / beta, Phi)

        # ---- Step 3: M update ----
        M = L + E - Z / beta
        M[Omega] = M_observed[Omega]

        # ---- Step 4: E update (soft-thresholding / l1 proximal) ----
        E = soft_threshold(M + Z / beta - L, lam / beta)

        # ---- Step 5: Z (dual variable) update ----
        Z = Z - gamma * beta * (L + E - M)

        # ---- Step 6: Convergence monitoring ----
        L_norm = frobenius_norm(L_prev)
        rel = frobenius_norm(L - L_prev) / (L_norm + 1.0)
        rel_changes.append(rel)

        obj = tensor_nuclear_norm(L, Phi) + lam * float(np.sum(np.abs(E)))
        objective.append(obj)

        if verbose and (it + 1) % 50 == 0:
            print(f"      iter {it+1:4d}  rel={rel:.2e}  obj={obj:.4e}")

        # KKT convergence check (after 30 iterations, matching MATLAB)
        if it > 30:
            # KKT residual for L (proximal stationarity)
            eta_x = frobenius_norm(L - t_svt(L + Z, 1.0, Phi))
            eta_x /= (1.0 + frobenius_norm(Z) + frobenius_norm(L))

            # KKT residual for E (proximal stationarity)
            eta_e = frobenius_norm(E - soft_threshold(Z + E, lam))
            eta_e /= (1.0 + frobenius_norm(Z) + frobenius_norm(E))

            # Primal feasibility
            eta_p = frobenius_norm(L + E - M)
            eta_p /= (1.0 + frobenius_norm(L) + frobenius_norm(M)
                       + frobenius_norm(E))

            eta = max(eta_x, eta_e, eta_p)
            kkt_etas.append(eta)

            if eta <= tol:
                converged = True
                break

    return L, E, {
        'iterations': it + 1,
        'converged' : converged,
        'rel_change': rel_changes,
        'objective' : objective,
        'kkt_eta'   : kkt_etas,
    }


# ---------------------------------------------------------------------------
# Unit tests  (run:  python core/admm_solver.py)
# ---------------------------------------------------------------------------

def _run_tests():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from core.transforms import get_dft_matrix
    from core.metrics import compute_psnr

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
    print("core/admm_solver.py  —  Unit Tests")
    print("=" * 60)

    rng = np.random.default_rng(42)

    # ---- soft_threshold tests ----
    print("\n[soft_threshold]")
    check("shrink(5, 2) == 3",
          np.isclose(soft_threshold(np.array(5.0), 2.0), 3.0))
    check("shrink(1.5, 2) == 0",
          np.isclose(soft_threshold(np.array(1.5), 2.0), 0.0))
    check("shrink(-4, 2) == -2",
          np.isclose(soft_threshold(np.array(-4.0), 2.0), -2.0))
    check("shrink(0, 2) == 0",
          np.isclose(soft_threshold(np.array(0.0), 2.0), 0.0))

    # Vector test
    x = np.array([5.0, 1.5, -4.0, 0.0, -0.5])
    expected = np.array([3.0, 0.0, -2.0, 0.0, 0.0])
    check("vector soft_threshold",
          np.allclose(soft_threshold(x, 2.0), expected))

    # ---- sample_operator tests ----
    print("\n[sample_operator]")
    X = rng.standard_normal((3, 4, 2))
    Omega = rng.random((3, 4, 2)) > 0.5
    P_X = sample_operator(X, Omega)
    check("zeros at unobserved",
          np.all(P_X[~Omega] == 0))
    check("preserves at observed",
          np.allclose(P_X[Omega], X[Omega]))

    # ---- generate_problem tests ----
    print("\n[generate_problem]")
    T_true = rng.standard_normal((10, 8, 4))
    M_obs, Omega, S_true = generate_problem(T_true, 0.7, 0.1, seed=99)
    total = np.prod(T_true.shape)
    obs_count = Omega.sum()

    check("sampling ratio within 10%",
          abs(obs_count / total - 0.7) < 0.10,
          f"ratio={obs_count / total:.3f}")

    # Uncorrupted observed entries should match ground truth
    corrupt_mask = np.abs(S_true) > 1e-15
    clean_obs = Omega & ~corrupt_mask
    if clean_obs.sum() > 0:
        check("clean observed entries match ground truth",
              np.allclose(M_obs[clean_obs], T_true[clean_obs]))
    else:
        check("clean observed entries match ground truth", True)

    check("S_true is zero off Omega",
          np.all(S_true[~Omega] == 0))

    # ---- robust_tensor_completion on tiny low-rank tensor ----
    print("\n[robust_tensor_completion — tiny low-rank tensor]")

    # Build a rank-2 tensor of shape (16, 16, 8) normalised to [0, 1]
    n1, n2, n3 = 16, 16, 8
    rank = 2
    Phi = get_dft_matrix(n3)

    # Construct low-rank tensor in Fourier domain
    L_hat = np.zeros((n1, n2, n3), dtype=complex)
    for k in range(n3):
        U = np.linalg.qr(rng.standard_normal((n1, rank)))[0]
        V = np.linalg.qr(rng.standard_normal((n2, rank)))[0]
        s = rng.uniform(2, 8, size=rank)
        L_hat[:, :, k] = U @ np.diag(s) @ V.T
    L_true = np.real(np.fft.ifft(L_hat, axis=2))
    # Normalize to [0, 1] for realistic conditions
    L_true = L_true - L_true.min()
    L_true = L_true / (L_true.max() + 1e-8)

    # Generate problem
    M_obs, Omega, S_true = generate_problem(L_true, 0.8, 0.05, seed=42)

    # Solve (use beta=0.05, matching MATLAB defaults for [0,1] data)
    L_rec, E_rec, info = robust_tensor_completion(
        M_obs, Omega, Phi, max_iter=500, tol=1e-5, verbose=False
    )

    psnr = compute_psnr(L_true, L_rec)
    check(f"PSNR > 18 dB on small tensor (got {psnr:.1f})",
          psnr > 18, f"psnr={psnr:.2f}")
    check("info has iterations",
          'iterations' in info and info['iterations'] > 0)
    check("rel_change is generally available",
          len(info['rel_change']) > 0)

    print(f"\n  Recovery: PSNR={psnr:.2f} dB, iters={info['iterations']}, "
          f"converged={info['converged']}")

    # ---- Summary ----
    print(f"\n{'=' * 60}")
    print(f"  {passed} passed, {failed} failed")
    print(f"{'=' * 60}")
    return failed == 0


import os

if __name__ == '__main__':
    success = _run_tests()
    raise SystemExit(0 if success else 1)
