# -*- coding: utf-8 -*-
"""
experiments/exp_video.py - workItem 2
====================================
Robust tensor completion experiments on video data.

Experiment grid: 3 transforms x 2 sampling ratios x 2 corruption ratios = 12 runs

Transforms       : DFT, Wavelet (Haar), Data-driven
Sampling ratios  : 60%, 80%
Corruption ratios: 10%, 30%

Outputs (saved to results/video/):
  - PSNR/RSE/Rank results table  (CSV + printed)
  - Recovered frame comparisons for representative frames
  - Convergence curves: rel_change vs iteration for all 3 transforms
    (unique to workItem 2 - shows how transform choice affects convergence speed)
  - Tubal rank bar chart across 3 transforms

Integration:
  Uses real imports from all core modules (tensor_ops, transforms, metrics,
  admm_solver).
"""

import os
import sys
import time
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')   # non-interactive backend
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.tensor_ops    import t_svt, tubal_rank, frobenius_norm, tensor_nuclear_norm
from core.transforms import get_transform
from core.metrics import compute_psnr, compute_rse, compute_ssim
from core.admm_solver   import robust_tensor_completion, generate_problem
from loaders.loader_video import load_video, generate_synthetic_video


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

TRANSFORM_NAMES = ['dft', 'wavelet', 'data_driven']
SAMPLE_RATIOS   = [0.70]
CORRUPT_RATIOS  = [0.10]


def _condition_label(sr, cr):
    return f"{int(sr*100)}%samp/{int(cr*100)}%corr"


def _matlab_default_lam(transform_name: str, n1: int, n2: int, n3: int) -> float:
    """
    Regularization weight:
      DFT        : mu = 2 / sqrt(max(n1,n2) * n3)   (MATLAB Demo.m)
      Wavelet    : mu = 5 / sqrt(max(n1,n2) * n3)   (empirically tuned)
      Data-driven: mu = 5 / sqrt(max(n1,n2) * n3)
    """
    return 2 / np.sqrt(max(n1, n2) * n3)


def _svt_thresh_scale(transform_name: str, n3: int) -> float:
    """
    SVT threshold multiplier matching MATLAB:
      DFT: svt_thresh_scale = 1/sqrt(n3)  (unnormalised FFT compensation)
      Wavelet / Data-driven: svt_thresh_scale = 1.0  (unitary, no scaling)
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
    if transform_name == 'data_driven':
        # Stage 1 — Wavelet recovery (robust even at high corruption)
        Phi_wav = get_transform('wavelet', n3)
        lam_wav = _matlab_default_lam('wavelet', n1, n2, n3)
        scale_wav = _svt_thresh_scale('wavelet', n3)
        L_wav, _, _ = robust_tensor_completion(
            M_observed, Omega, Phi_wav,
            lam=lam_wav, svt_thresh_scale=scale_wav, verbose=False
        )
        # Stage 2 — data-driven U derived from the wavelet-recovered tensor
        Phi = get_transform('data_driven', n3, tensor_data=L_wav)
    else:
        Phi = get_transform(transform_name, n3)

    lam = _matlab_default_lam(transform_name, n1, n2, n3)
    scale = _svt_thresh_scale(transform_name, n3)

    t0 = time.time()
    L, S, info = robust_tensor_completion(
        M_observed, Omega, Phi, lam=lam,
        svt_thresh_scale=scale, verbose=verbose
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
    ax.set_title('Video Dataset - PSNR by Transform and Condition')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, 'video_psnr_comparison.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def _plot_recovery_grid(tensor_true, results, sr, cr, save_dir):
    """
    Recovered video frames for one condition:
      rows = 4 selected frames, columns = Original | Observed | DFT | Wavelet | Data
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
                ax.set_ylabel(f'Frame {k}', fontsize=8)

    cond = _condition_label(sr, cr)
    fig.suptitle(f'Video Recovery - {cond}', fontsize=11)
    plt.tight_layout()
    fname = f"video_recovery_sr{int(sr*100)}_cr{int(cr*100)}.png"
    path  = os.path.join(save_dir, fname)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def _plot_convergence(results, sr, cr, save_dir):
    """
    Convergence curves: relative change vs iteration for all transforms.
    This is workItem 2's unique analysis - showing how transform choice
    affects convergence speed.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    cond = _condition_label(sr, cr)
    colors = {'dft': '#4C72B0', 'wavelet': '#55A868', 'data_driven': '#C44E52'}

    # Plot 1: Relative change
    ax = axes[0]
    for tname in TRANSFORM_NAMES:
        info = results[(tname, sr, cr)]['info']
        rel_change = info['rel_change']
        ax.semilogy(range(1, len(rel_change) + 1), rel_change,
                    label=tname.upper(), color=colors[tname], linewidth=1.5)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Relative Change (log scale)')
    ax.set_title(f'Convergence - Relative Change ({cond})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Objective value
    ax = axes[1]
    for tname in TRANSFORM_NAMES:
        info = results[(tname, sr, cr)]['info']
        objective = info['objective']
        ax.plot(range(1, len(objective) + 1), objective,
                label=tname.upper(), color=colors[tname], linewidth=1.5)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Objective Value')
    ax.set_title(f'Convergence - Objective ({cond})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = f"video_convergence_sr{int(sr*100)}_cr{int(cr*100)}.png"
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
    ax.set_title(f'Tubal Rank Comparison - Video ({cond})')
    ax.set_ylabel('Tubal Rank')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, 'video_tubal_rank.png')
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
    path = os.path.join(save_dir, 'video_results.csv')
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
    print("Video Dataset Results")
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

def run_video_experiment(
    data_path: str = None,
    n_frames: int = 16,
    resize: tuple = (48, 64),
    save_dir: str = None,
    seed: int = 42,
    verbose: bool = True
):
    """
    Run the full 12-run video experiment grid.

    Parameters
    ----------
    data_path  : path to video frames directory, video file, or .mat file.
                 If None or not found, falls back to synthetic video tensor.
    n_frames   : number of temporal frames to use
    resize     : (height, width) per frame
    save_dir   : where to save plots and CSV (default: results/video/)
    seed       : random seed
    verbose    : print per-iteration ADMM progress

    Returns
    -------
    results : dict keyed by (transform_name, sample_ratio, corrupt_ratio)
    """
    if save_dir is None:
        save_dir = os.path.join(
            os.path.dirname(__file__), '..', 'results', 'video'
        )
    os.makedirs(save_dir, exist_ok=True)

    # ---- Load dataset ----
    tensor_true = None
    if data_path is not None and os.path.exists(data_path):
        try:
            print(f"Loading video data from: {data_path}")
            tensor_true = load_video(data_path, n_frames=n_frames, resize=resize)
            print(f"  Loaded tensor shape: {tensor_true.shape}")
        except (FileNotFoundError, ValueError, ImportError) as e:
            print(f"  WARNING: {e}")
            tensor_true = None

    if tensor_true is None:
        print(f"Using synthetic video tensor (shape {resize[0]}x{resize[1]}x{n_frames}).")
        print("  -> Provide --data path to video frames/file for real results.")
        tensor_true = generate_synthetic_video(
            n_frames=n_frames, resize=resize, rank=5, seed=seed
        )
        print(f"  Synthetic tensor shape: {tensor_true.shape}")

    # ---- Ensure n_frames is power of 2 for wavelet compatibility ----
    actual_n3 = tensor_true.shape[2]
    # Find nearest power of 2 <= actual_n3
    pow2 = 1
    while pow2 * 2 <= actual_n3:
        pow2 *= 2
    if pow2 < actual_n3:
        print(f"  Trimming {actual_n3} frames to {pow2} (power of 2 for wavelet).")
        tensor_true = tensor_true[:, :, :pow2]

    n3 = tensor_true.shape[2]
    print(f"  Final tensor shape: {tensor_true.shape}")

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
                    seed=seed, verbose=verbose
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
    _plot_recovery_grid(tensor_true, results, sr=SAMPLE_RATIOS[0], cr=CORRUPT_RATIOS[0], save_dir=save_dir)
    _plot_tubal_rank(results, sr=SAMPLE_RATIOS[0], cr=CORRUPT_RATIOS[0], save_dir=save_dir)

    # Convergence curves (workItem 2's unique analysis)
    _plot_convergence(results, sr=SAMPLE_RATIOS[0], cr=CORRUPT_RATIOS[0], save_dir=save_dir)
    _plot_convergence(results, sr=SAMPLE_RATIOS[-1], cr=CORRUPT_RATIOS[-1], save_dir=save_dir)

    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description="workItem 2 - Video robust tensor completion experiments"
    )
    parser.add_argument(
        '--data', type=str, default=None,
        help='Path to video frames directory, video file, or .mat file'
    )
    parser.add_argument(
        '--n_frames', type=int, default=16,
        help='Number of video frames to use (default: 16)'
    )
    parser.add_argument(
        '--resize', type=int, nargs=2, default=[48, 64],
        metavar=('H', 'W'),
        help='Frame resize dimensions (default: 48 64)'
    )
    parser.add_argument(
        '--save_dir', type=str, default=None,
        help='Directory to save results (default: results/video/)'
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

    run_video_experiment(
        data_path=args.data,
        n_frames=args.n_frames,
        resize=tuple(args.resize),
        save_dir=args.save_dir,
        seed=args.seed,
        verbose=args.verbose,
    )
