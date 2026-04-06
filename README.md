# Robust Tensor Completion via Transformed t-SVD

A Python implementation of robust tensor completion using the transformed tensor Singular Value Decomposition (t-SVD) framework with sGS-ADMM optimization.

This project recovers low-rank tensors from incomplete and corrupted observations by solving:

```
min_{L, S}  ||L||_* + λ||S||_1
s.t.        P_Ω(M) = P_Ω(L + S)
```

where `||L||_*` is the transformed tensor nuclear norm under a unitary transform `Φ`.

## Project Structure

```
robust-tensor-completion-tsvd/
├── core/
│   ├── tensor_ops.py          # Tensor algebra: t-SVD, t-SVT, tubal rank, norms
│   ├── admm_solver.py         # sGS-ADMM solver for robust tensor completion
│   ├── transforms.py          # Transform matrices: DFT, Wavelet, Data-driven
│   └── metrics.py             # Quality metrics: PSNR, RSE, SSIM
├── loaders/
│   ├── loader_faces.py        # Face image datasets (AT&T ORL, Georgia Tech, Yale)
│   ├── loader_video.py        # Video data loader
│   └── loader_hyper.py        # Hyperspectral data loader
├── experiments/
│   ├── exp_faces.py           # Face recovery experiments (12-run grid)
│   ├── exp_video.py           # Video recovery experiments
│   └── exp_hyper.py           # Hyperspectral recovery experiments
├── data/
│   ├── face/                  # Face datasets
│   │   ├── AT&T_ORL_Face_Dataset/    # 40 subjects, 10 images each (.pgm)
│   │   ├── Georgia_Tech_Face_Database/  # 50 subjects, 15 images each (.jpg)
│   │   └── Yale_Face_Dataset/        # 2 subjects, ~580 images each (.pgm)
│   ├── video/                 # Video datasets
│   └── hyperspectral/         # Hyperspectral datasets
├── results/                   # Experiment outputs (CSV, plots, tables)
├── requirements.txt
└── README.md
```

## Setup

### Requirements

- Python 3.10+
- Dependencies listed in `requirements.txt`

### Installation

```bash
pip install -r requirements.txt
```

## Core Modules

### `core/tensor_ops.py` — Tensor Algebra

Implements the transformed t-SVD framework:

| Function | Description |
|----------|-------------|
| `apply_transform(A, Φ)` | Apply unitary transform along tube dimension |
| `inverse_transform(A̅, Φ)` | Inverse transform back to original domain |
| `t_svd(A, Φ)` | Transformed tensor SVD |
| `t_svt(Y, τ, Φ)` | Tensor singular value thresholding (proximal operator) |
| `tensor_nuclear_norm(A, Φ)` | Transformed tensor nuclear norm |
| `tubal_rank(A, Φ)` | Tubal rank under transform Φ |
| `frobenius_norm(A)` | Tensor Frobenius norm |

### `core/admm_solver.py` — sGS-ADMM Solver

Solves the robust tensor completion problem:

```python
from core.admm_solver import robust_tensor_completion, generate_problem

# Generate test problem
M_observed, Omega, S_true = generate_problem(tensor_true, sample_ratio=0.7, corrupt_ratio=0.1)

# Solve
L, S, info = robust_tensor_completion(M_observed, Omega, Phi)
```

**Parameters:**
- `lam` — Sparsity weight (default: `2/√(max(n1,n2)·n3)`)
- `beta` — ADMM penalty parameter (default: 0.05)
- `gamma` — Dual step size (default: 1.618)
- `max_iter` — Maximum iterations (default: 500)
- `tol` — Convergence tolerance (default: 5e-4)

### `core/transforms.py` — Transform Matrices

Three invertible transforms for the t-SVD framework:

| Transform | Function | Description |
|-----------|----------|-------------|
| **DFT** | `get_dft_matrix(n)` | Normalized discrete Fourier transform |
| **Wavelet** | `get_wavelet_matrix(n, wavelet)` | Haar wavelet (requires n = power of 2) |
| **Data-driven** | `get_data_driven_transform(data, Ω)` | PCA-based transform learned from observed data |

Factory function:
```python
from core.transforms import get_transform
Phi = get_transform('data_driven', n3, tensor_data=M_observed, Omega=Omega)
```

### `core/metrics.py` — Quality Metrics

| Metric | Function | Description |
|--------|----------|-------------|
| **PSNR** | `compute_psnr(original, recovered)` | Peak Signal-to-Noise Ratio (dB) |
| **RSE** | `compute_rse(original, recovered)` | Relative Square Error |
| **SSIM** | `compute_ssim(original, recovered)` | Structural Similarity Index |

## Experiments

### Face Recovery (`experiments/exp_faces.py`)

Runs a 12-experiment grid: **3 transforms × 2 sampling ratios × 2 corruption ratios**.

| Parameter | Values |
|-----------|--------|
| Transforms | DFT, Wavelet (Haar), Data-driven |
| Sampling ratios | 50%, 70% |
| Corruption ratios | 10%, 20% |

#### Usage

```bash
# Single dataset, single subject
python experiments/exp_faces.py --data data/face/AT&T_ORL_Face_Dataset --subject s1

# Single dataset, auto-pick first subject
python experiments/exp_faces.py --data data/face/Yale_Face_Dataset

# All 3 datasets, all subjects (takes a long time)
python experiments/exp_faces.py --data data/face/ --all-datasets

# Custom resolution and image count
python experiments/exp_faces.py --data data/face/Yale_Face_Dataset \
    --subject yaleB11 --resize 96 84 --max_images 64

# Lambda tuning (>1 = more sparse penalty, <1 = more low-rank)
python experiments/exp_faces.py --data data/face/AT&T_ORL_Face_Dataset \
    --subject s1 --lam-scale 0.8
```

#### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--data` | None | Path to dataset root or parent dir (`data/face/`) |
| `--subject` | first found | Subject folder (e.g. `s1`, `yaleB11`, `s01`) |
| `--all-datasets` | off | Run on ALL discovered datasets/subjects |
| `--resize H W` | 96 84 | Image dimensions |
| `--max_images` | 64 | Max images per subject |
| `--save_dir` | `results/faces/` | Output directory |
| `--lam-scale` | 1.0 | Lambda multiplier for tuning |
| `--mean-sub` | off | Enable mean subtraction (experimental) |
| `--verbose` | off | Print per-iteration ADMM progress |
| `--seed` | 42 | Random seed |

#### Outputs

Each dataset/subject gets its own subfolder under `results/faces/`:

```
results/faces/
├── ORL_s1/
│   ├── face_results.csv              # Tabular results
│   ├── face_psnr_comparison.png      # PSNR bar chart
│   ├── face_recovery_sr70_cr10.png   # Recovery image grid
│   ├── face_convergence_sr70_cr10.png # Convergence curves
│   └── face_tubal_rank.png           # Tubal rank comparison
├── GT_s01/
│   └── ...
└── Yale_yaleB11/
    └── ...
```

### Video Recovery (`experiments/exp_video.py`)

```bash
python experiments/exp_video.py --data data/video/ --n_frames 16
```

### Hyperspectral Recovery (`experiments/exp_hyper.py`)

```bash
python experiments/exp_hyper.py --data data/hyperspectral/
```

## Supported Face Datasets

| Dataset | Subjects | Images/Subject | Format | Path Pattern |
|---------|----------|----------------|--------|--------------|
| AT&T ORL | 40 | 10 | .pgm | `s{N}/{1..10}.pgm` |
| Georgia Tech | 50 | 15 | .jpg | `s{NN}_{MM}.jpg` |
| Yale Face B | 3 | ~580 | .pgm | `yaleB{N}/yaleB{N}_P00A+*.pgm` |

## Typical Results

With the real sGS-ADMM solver (SR=70%, CR=10%):

| Dataset | DFT | Wavelet | Data-driven |
|---------|-----|---------|-------------|
| AT&T ORL s1 (8 img) | 19.6 dB | 19.8 dB | **20.3 dB** |
| Georgia Tech s01 (8 img) | 20.1 dB | 20.4 dB | **20.4 dB** |
| Yale yaleB11 (64 img) | 16.2 dB | 16.3 dB | **19.0 dB** |

The data-driven transform consistently achieves the best recovery, validating the transformed t-SVD framework.

## References

- Song, Y., et al. "Robust Tensor Completion Using Transformed Tensor SVD." *Numerical Linear Algebra with Applications*, 2020.
- Kilmer, M. E., and Martin, C. D. "Factorization strategies for third-order tensors." *Linear Algebra and its Applications*, 2011.
