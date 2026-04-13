import numpy as np

def generate_low_rank_tensor(n1, n2, n3, rank, seed=None):
    rng = np.random.default_rng(seed)

    # Fourier domain tensor
    L_hat = np.zeros((n1, n2, n3), dtype=complex)

    for k in range(n3):
        U, _ = np.linalg.qr(rng.standard_normal((n1, rank)))
        V, _ = np.linalg.qr(rng.standard_normal((n2, rank)))
        s = rng.uniform(1, 10, size=rank)

        L_hat[:, :, k] = U @ np.diag(s) @ V.T

    # Inverse FFT → spatial domain
    L = np.real(np.fft.ifft(L_hat, axis=2))
    return L


def generate_completion_problem(L_true, sample_ratio, corrupt_ratio, seed=None):
    rng = np.random.default_rng(seed)

    n1, n2, n3 = L_true.shape

    # Sampling mask
    Omega = rng.random((n1, n2, n3)) < sample_ratio

    # Corruption
    S_true = np.zeros_like(L_true)
    C = np.max(np.abs(L_true))

    corrupt_mask = (rng.random((n1, n2, n3)) < corrupt_ratio) & Omega
    S_true[corrupt_mask] = rng.uniform(-C, C, size=np.sum(corrupt_mask))

    # Observed tensor
    M_obs = (L_true + S_true) * Omega

    return M_obs, Omega, S_true