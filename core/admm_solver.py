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

        MATLAB Demo.m-aligned generation:
            a) Sample exactly round(sample_ratio * N) observed entries (random permutation)
            b) Generate sparse corruption on the full tensor with density=corrupt_ratio
            c) Corruption values are Uniform(0, 1), matching sptenrand default range
            d) Build observed tensor as M_observed = P_Omega(tensor_true + S_true)

    Parameters
    ----------
    tensor_true    : (n1, n2, n3) ground truth tensor
    sample_ratio   : float in (0, 1], fraction of entries to observe
    corrupt_ratio  : float in [0, 1), sparse corruption density on full tensor
    seed           : int, random seed for reproducibility

    Returns
    -------
    M_observed : (n1, n2, n3) observed tensor (0 at unobserved positions)
    Omega      : (n1, n2, n3) boolean mask
    S_true     : (n1, n2, n3) ground truth sparse corruption
    """
    rng = np.random.default_rng(seed)
    shape = tensor_true.shape

    total = int(np.prod(shape))

    # (a) MATLAB-style fixed-count sampling mask via random permutation.
    k_obs = int(round(sample_ratio * total))
    obs_idx = rng.permutation(total)[:k_obs]
    Omega = np.zeros(total, dtype=bool)
    Omega[obs_idx] = True
    Omega = Omega.reshape(shape)

    # (b,c) Sparse corruption over full tensor (sptenrand-like values in [0, 1]).
    k_corrupt = int(round(corrupt_ratio * total))
    corrupt_idx = rng.choice(total, size=k_corrupt, replace=False)
    S_true = np.zeros(total, dtype=np.float64)
    S_true[corrupt_idx] = rng.random(k_corrupt)
    S_true = S_true.reshape(shape)

    # (d) Build observed tensor.
    M_observed = np.zeros(shape, dtype=np.float64)
    ZZ = tensor_true + S_true
    M_observed[Omega] = ZZ[Omega]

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
    svt_thresh_scale: float = 1.0,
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
      2. L update:    L = t_svt(Mbar + Z/beta - E, svt_thresh_scale/beta, Phi)
      3. M update:    M = L + E - Z/beta;  M[Omega] = M_observed[Omega]
      4. E update:    E = soft_threshold(M + Z/beta - L, lam/beta)
      5. Z update:    Z = Z - gamma * beta * (L + E - M)
      6. Convergence: KKT residuals after 30 iterations

    Parameters
    ----------
    M_observed : (n1, n2, n3) observed tensor (0 at unobserved positions)
    Omega      : (n1, n2, n3) boolean mask (True = observed)
    Phi        : (n3, n3) unitary transform matrix
    lam        : float, sparsity regularization weight.
                 If None, defaults to 2/sqrt(max(n1,n2)*n3).
    beta       : float, ADMM penalty parameter (default: 0.05)
    gamma      : float, dual step size (default: 1.618, over-relaxation)
    mu_max     : float, unused (kept for API compatibility)
    max_iter   : int, maximum iterations
    tol        : float, KKT convergence tolerance
    svt_thresh_scale : float, SVT threshold multiplier.
                 MATLAB's TNN.m uses unnormalized FFT which inflates
                 singular values by sqrt(n3), making the effective SVT
                 threshold = 1/(beta*sqrt(n3)).  In our unitary framework
                 this is achieved by setting svt_thresh_scale = 1/sqrt(n3)
                 for DFT.  For orthogonal transforms (wavelet, data-driven),
                 use 1.0 (default), matching MATLAB's UTNN.m.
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
        L = t_svt(Mbar + Z / beta - E, svt_thresh_scale / beta, Phi)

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
        if it >= 30:
            # KKT residual for L (proximal stationarity)
            # MATLAB TNN.m uses threshold=1 (not 1/beta): prox_tnn(L+Z, 1)
            eta_x = frobenius_norm(L - t_svt(L + Z, svt_thresh_scale, Phi))
            eta_x /= (1.0 + frobenius_norm(Z) + frobenius_norm(L))

            # KKT residual for E (proximal stationarity)
            # MATLAB TNN.m uses threshold=mu (not mu/beta): prox_l1(Z+E, mu)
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
