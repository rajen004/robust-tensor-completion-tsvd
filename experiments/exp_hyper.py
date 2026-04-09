"""
experiments/exp_hyper.py  —  workItem 1
======================================
Robust tensor completion experiments on hyperspectral image data.

Experiment grid: 3 transforms × 2 sampling ratios × 2 corruption ratios = 12 runs

Transforms       : DFT, Wavelet (Haar), Data-driven
Sampling ratios  : 60 %, 80 %
Corruption ratios: 10 %, 30 %

Outputs (saved to results/hyper/):
  - PSNR/RSE/Rank results table  (CSV + printed)
  - Recovered spectral band images: Original | Observed | DFT | Wavelet | Data
  - Tubal rank bar chart across 3 transforms
"""

import os
import sys
import time
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Imports — own modules (workItem 1 & workItem 3)
# ---------------------------------------------------------------------------

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.tensor_ops import tubal_rank
from core.admm_solver import robust_tensor_completion, generate_problem
from core.transforms import get_transform
from core.metrics import compute_psnr, compute_rse, compute_ssim
from loaders.loader_hyper import load_hyperspectral, generate_synthetic_hyperspectral


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

TRANSFORM_NAMES = ['dft', 'wavelet', 'data_driven']
SAMPLE_RATIOS   = [0.60]
CORRUPT_RATIOS  = [0.20]

def _condition_label(sr, cr):
    return f"{int(sr*100)}%samp/{int(cr*100)}%corr"


def _matlab_default_lam(
    transform_name: str,
    n1: int,
    n2: int,
    n3: int,
) -> float:
    """
        Regularization weight:
            DFT        : mu = 2  / sqrt(max(n1,n2) * n3)   (Demo.m, TNN)
            Wavelet    : mu = 25 / sqrt(max(n1,n2) * n3)   (UTNN-style unitary)
            Data-driven: mu = 25 / sqrt(max(n1,n2) * n3)   (Demo.m, UTNN)
    """
    return 2 / np.sqrt(max(n1, n2) * n3)

def _svt_thresh_scale(transform_name: str, n3: int) -> float:
    """
    SVT threshold multiplier matching MATLAB:
      DFT: MATLAB uses unnormalised FFT, inflating SVs by sqrt(n3).
           Effective normalised threshold = 1/(beta*sqrt(n3)),
           achieved by svt_thresh_scale = 1/sqrt(n3).
      Wavelet / Data-driven: MATLAB UTNN.m uses the unitary transform
           directly with threshold = 1/beta.  svt_thresh_scale = 1.0.
    """
    return 1.0 / np.sqrt(n3)





# ---------------------------------------------------------------------------
# Single experiment run
# ---------------------------------------------------------------------------

def run_single(
    tensor_true, sample_ratio, corrupt_ratio,
    transform_name, seed=42, verbose=False
):
    """
    One complete experiment run.

    Returns a dict with:
      psnr, rse, ssim, tubal_rank, time_s, iterations, converged,
      L_recovered, S_recovered, info, M_observed, Omega
    """
    n1, n2, n3 = tensor_true.shape
    M_observed, Omega, S_true = generate_problem(
        tensor_true, sample_ratio, corrupt_ratio, seed=seed
    )

    # ------------------------------------------------------------------
    # Two-stage procedure matching MATLAB Demo.m:
    #   Stage 1 (for data_driven only): run DFT-TNN first to get a clean
    #            recovered tensor, then compute the PCA-based U from it.
    #   All other transforms: build Phi directly and run once.
    # ------------------------------------------------------------------
    stage1_info = None
    stage1_lam = None
    stage1_scale = None
    if transform_name == 'data_driven':
        # Stage 1 — DFT recovery (matches MATLAB Demo.m)
        Phi_dft = get_transform('dft', n3)
        lam_dft = _matlab_default_lam('dft', n1, n2, n3)
        scale_dft = _svt_thresh_scale('dft', n3)
        L_dft, _, stage1_info = robust_tensor_completion(
            M_observed, Omega, Phi_dft,
            lam=lam_dft, svt_thresh_scale=scale_dft, verbose=False
        )
        stage1_lam = lam_dft
        stage1_scale = scale_dft
        # Stage 2 — data-driven U derived from the DFT-recovered tensor
        Phi = get_transform('data_driven', n3, tensor_data=L_dft)
    else:
        Phi = get_transform(transform_name, n3)

    lam = _matlab_default_lam(transform_name, n1, n2, n3)
    scale = _svt_thresh_scale(transform_name, n3)

    t0 = time.time()
    L, S, info = robust_tensor_completion(
        M_observed, Omega, Phi, lam=lam,
        svt_thresh_scale=scale, verbose=verbose, max_iter=500
    )
    elapsed = time.time() - t0

    rank, _ = tubal_rank(L, Phi)

    return {
        'transform'    : transform_name,
        'sample_ratio' : sample_ratio,
        'corrupt_ratio': corrupt_ratio,
        'lam'          : lam,
        'psnr'         : compute_psnr(tensor_true, L),
        'rse'          : compute_rse(tensor_true, L),
        'ssim'         : compute_ssim(tensor_true, L),
        'tubal_rank'   : rank,
        'time_s'       : elapsed,
        'iterations'   : info['iterations'],
        'converged'    : info['converged'],
        'L_recovered'  : L,
        'S_recovered'  : S,
        'info'         : info,
        'M_observed'   : M_observed,
        'Omega'        : Omega,
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_psnr_table(results, save_dir):
    """Grouped bar chart: PSNR by condition and transform."""
    fig, ax = plt.subplots(figsize=(10, 5))
    conditions   = [_condition_label(sr, cr)
                    for sr in SAMPLE_RATIOS for cr in CORRUPT_RATIOS]
    n_cond       = len(conditions)
    n_transforms = len(TRANSFORM_NAMES)
    bar_width    = 0.22
    offsets = np.linspace(
        -(n_transforms - 1) * bar_width / 2,
         (n_transforms - 1) * bar_width / 2,
        n_transforms
    )
    colors = ['#4C72B0', '#55A868', '#C44E52']

    for ti, (tname, offset, color) in enumerate(
            zip(TRANSFORM_NAMES, offsets, colors)):
        psnr_vals = []
        for sr in SAMPLE_RATIOS:
            for cr in CORRUPT_RATIOS:
                psnr_vals.append(results[(tname, sr, cr)]['psnr'])
        xs = np.arange(n_cond) + offset
        bars = ax.bar(xs, psnr_vals, width=bar_width, label=tname.upper(),
                      color=color, alpha=0.85, edgecolor='white')
        for bar, v in zip(bars, psnr_vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.3,
                    f'{v:.1f}', ha='center', va='bottom', fontsize=7)

    ax.set_xticks(np.arange(n_cond))
    ax.set_xticklabels(conditions)
    ax.set_ylabel('PSNR (dB)')
    ax.set_title('Hyperspectral Dataset — PSNR by Transform and Condition')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, 'hyper_psnr_comparison.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def _plot_recovery_grid(tensor_true, results, sr, cr, save_dir):
    """
    Recovered spectral band images for one condition:
      rows = 4 selected bands, columns = Original | Observed | DFT | Wavelet | Data
    """
    n3        = tensor_true.shape[2]
    slice_ids = np.linspace(0, n3 - 1, 4, dtype=int)
    col_labels = ['Original', 'Observed'] + [t.upper() for t in TRANSFORM_NAMES]
    n_cols = len(col_labels)
    n_rows = len(slice_ids)

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(2.5 * n_cols, 2.5 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    M_obs = results[(TRANSFORM_NAMES[0], sr, cr)]['M_observed']

    for ri, k in enumerate(slice_ids):
        images = [tensor_true[:, :, k], M_obs[:, :, k]]
        for tname in TRANSFORM_NAMES:
            images.append(results[(tname, sr, cr)]['L_recovered'][:, :, k])

        for ci, (img, label) in enumerate(zip(images, col_labels)):
            ax = axes[ri, ci]
            ax.imshow(np.clip(img, 0, 1), cmap='gray', vmin=0, vmax=1)
            ax.axis('off')
            if ri == 0:
                ax.set_title(label, fontsize=9)
            if ci == 0:
                ax.set_ylabel(f'Band {k}', fontsize=8)

    cond = _condition_label(sr, cr)
    fig.suptitle(f'Hyperspectral Recovery — {cond}', fontsize=11)
    plt.tight_layout()
    fname = f"hyper_recovery_sr{int(sr*100)}_cr{int(cr*100)}.png"
    path  = os.path.join(save_dir, fname)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def _plot_tubal_rank(results, sr, cr, save_dir):
    """Bar chart of tubal rank across transforms for one condition."""
    ranks  = [results[(t, sr, cr)]['tubal_rank'] for t in TRANSFORM_NAMES]
    colors = ['#4C72B0', '#55A868', '#C44E52']
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar([t.upper() for t in TRANSFORM_NAMES], ranks,
                  color=colors, alpha=0.85, edgecolor='white')
    for bar, v in zip(bars, ranks):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1, str(v),
                ha='center', va='bottom', fontsize=10)
    cond = _condition_label(sr, cr)
    ax.set_title(f'Tubal Rank Comparison — Hyperspectral ({cond})')
    ax.set_ylabel('Tubal Rank')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, 'hyper_tubal_rank.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def _save_csv(results, save_dir):
    """Write a CSV results table."""
    fieldnames = [
        'transform', 'sample_ratio', 'corrupt_ratio',
        'psnr', 'rse', 'ssim', 'tubal_rank', 'time_s',
        'iterations', 'converged'
    ]
    path = os.path.join(save_dir, 'hyper_results.csv')
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for (tname, sr, cr), res in sorted(results.items()):
            writer.writerow({
                'transform'    : tname,
                'sample_ratio' : sr,
                'corrupt_ratio': cr,
                'psnr'         : f"{res['psnr']:.4f}",
                'rse'          : f"{res['rse']:.6f}",
                'ssim'         : f"{res['ssim']:.4f}",
                'tubal_rank'   : res['tubal_rank'],
                'time_s'       : f"{res['time_s']:.2f}",
                'iterations'   : res['iterations'],
                'converged'    : res['converged'],
            })
    print(f"  Saved: {path}")
    return path


def _print_table(results):
    """Print a formatted PSNR table to stdout."""
    header = (
        f"{'Transform':<14} {'Sampling':>9} {'Corrupt':>9} "
        f"{'PSNR(dB)':>10} {'RSE':>10} {'SSIM':>8} "
        f"{'Rank':>6} {'Iters':>6} {'Time(s)':>8}"
    )
    print("\n" + "=" * len(header))
    print("Hyperspectral Dataset Results")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for (tname, sr, cr), res in sorted(results.items()):
        print(
            f"{tname:<14} {sr:>8.0%} {cr:>8.0%} "
            f"{res['psnr']:>10.2f} {res['rse']:>10.6f} {res['ssim']:>8.4f} "
            f"{res['tubal_rank']:>6d} {res['iterations']:>6d} {res['time_s']:>8.2f}"
        )
    print("=" * len(header) + "\n")


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def _next_power_of_2(n: int) -> int:
    """Return the smallest power of 2 >= n."""
    p = 1
    while p < n:
        p <<= 1
    return p


def run_hyper_experiment(
    data_path: str = None,
    crop_size: tuple = (100, 100, 32),
    save_dir: str = None,
    seed: int = 42,
    verbose: bool = True,
):
    """
    Run the full 12-run hyperspectral experiment grid.

    Parameters
    ----------
    data_path  : path to .mat or .npy hyperspectral file. If None or not
                 found, falls back to a synthetic tensor for testing.
    crop_size  : (n1, n2, n3) spatial-spatial-spectral crop
    save_dir   : where to save plots and CSV (default: results/hyper/)
    seed       : random seed
    verbose    : print per-iteration progress

    Returns
    -------
    results : dict keyed by (transform_name, sample_ratio, corrupt_ratio)
    """
    if save_dir is None:
        save_dir = os.path.join(
            os.path.dirname(__file__), '..', 'results', 'hyper'
        )
    os.makedirs(save_dir, exist_ok=True)

    # Snap n3 to the next power of 2 only when an explicit crop is requested.
    if crop_size is not None:
        n1, n2, n3 = crop_size
        n3_snapped = _next_power_of_2(n3)
        if n3_snapped != n3:
            print(f"  INFO: n3={n3} is not a power of 2; snapping to {n3_snapped} for wavelet compatibility.")
            crop_size = (n1, n2, n3_snapped)

    # ---- Load dataset ----
    tensor_true = None
    if data_path is not None and os.path.exists(data_path):
        try:
            print(f"Loading hyperspectral data from: {data_path}")
            tensor_true = load_hyperspectral(data_path, crop_size=crop_size)
            print(f"  Loaded tensor shape: {tensor_true.shape}")
        except (FileNotFoundError, ValueError) as e:
            print(f"  WARNING: {e}")
            tensor_true = None

    if tensor_true is None:
        print(f"Using synthetic hyperspectral tensor (shape {crop_size}).")
        print("  -> Provide --data path to a valid .mat/.npy file OR dataset folder for real results.")
        tensor_true = generate_synthetic_hyperspectral(
            crop_size=crop_size, rank=5, seed=seed
        )
        print(f"  Synthetic tensor shape: {tensor_true.shape}")

    # ---- 12-run grid ----
    results = {}
    total   = len(TRANSFORM_NAMES) * len(SAMPLE_RATIOS) * len(CORRUPT_RATIOS)
    run_num = 0

    for sr in SAMPLE_RATIOS:
        for cr in CORRUPT_RATIOS:
            for tname in TRANSFORM_NAMES:
                run_num += 1
                cond = _condition_label(sr, cr)
                print(f"\n[{run_num}/{total}]  transform={tname}  {cond}")
                res = run_single(
                    tensor_true, sr, cr, tname,
                    seed=seed, verbose=verbose,
                )
                results[(tname, sr, cr)] = res
                print(
                    f"  PSNR={res['psnr']:.2f} dB  RSE={res['rse']:.4f}  "
                    f"SSIM={res['ssim']:.4f}  rank={res['tubal_rank']}  "
                    f"iters={res['iterations']}  "
                    f"{'CONVERGED' if res['converged'] else 'NOT CONVERGED'}  "
                    f"({res['time_s']:.1f}s)"
                )

    # ---- Print table ----
    _print_table(results)

    # ---- Save outputs ----
    print("Saving outputs...")
    _save_csv(results, save_dir)
    _plot_psnr_table(results, save_dir)

    # Recovery grid and rank chart for one representative condition
    sr_plot = SAMPLE_RATIOS[0]
    cr_plot = CORRUPT_RATIOS[0]
    _plot_recovery_grid(tensor_true, results, sr=sr_plot, cr=cr_plot, save_dir=save_dir)
    _plot_tubal_rank(results, sr=sr_plot, cr=cr_plot, save_dir=save_dir)

    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description="workItem 1 — Hyperspectral robust tensor completion experiments"
    )
    parser.add_argument(
        '--data', type=str, default=None,
        help='Path to hyperspectral .mat or .npy file'
    )
    parser.add_argument(
        '--crop', type=int, nargs=3, default=[100, 100, 32],
        metavar=('N1', 'N2', 'N3'),
        help='Crop size (default: 100 100 32; n3 is snapped to next power of 2)'
    )
    parser.add_argument(
        '--no_crop', action='store_true',
        help='Use full dataset tensor shape without cropping'
    )
    parser.add_argument(
        '--save_dir', type=str, default=None,
        help='Directory to save results (default: results/hyper/)'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed (default: 42)'
    )
    parser.add_argument(
        '--verbose', action='store_true',
        help='Print per-iteration ADMM progress'
    )
    args = parser.parse_args()

    run_crop = None if args.no_crop else tuple(args.crop)

    run_hyper_experiment(
        data_path=args.data,
        crop_size=run_crop,
        save_dir=args.save_dir,
        seed=args.seed,
        verbose=args.verbose,
    )
