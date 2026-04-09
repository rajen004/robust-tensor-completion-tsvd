# -*- coding: utf-8 -*-
"""
experiments/exp_faces.py
========================
Robust tensor completion experiments on face image data.

Experiment grid: 3 transforms x 2 sampling ratios x 2 corruption ratios = 12 runs

Transforms       : DFT, Wavelet (Haar), Data-driven
Sampling ratios  : 60%, 80%
Corruption ratios: 10%, 30%

Outputs (saved to results/faces/{subject}/):
  - PSNR/RSE/Rank results table  (CSV + printed)
  - Recovered face image grids: Original | Observed | DFT | Wavelet | Data-driven
  - Convergence curves: rel_change vs iteration for all 3 transforms
  - Tubal rank bar chart across 3 transforms

Integration:
  Uses real imports from all core modules (tensor_ops, transforms, metrics,
  admm_solver).  No stubs.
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

from core.tensor_ops   import tubal_rank, frobenius_norm
from core.transforms    import get_transform
from core.metrics       import compute_psnr, compute_rse, compute_ssim
from core.admm_solver   import robust_tensor_completion, generate_problem
from loaders.loader_faces import load_faces, generate_synthetic_faces, discover_datasets


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

TRANSFORM_NAMES = ['dft', 'wavelet', 'data_driven']
SAMPLE_RATIOS   = [0.60, 0.80]
CORRUPT_RATIOS  = [0.10, 0.20]
SEED = 42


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

def run_single(tensor_true, sample_ratio, corrupt_ratio,
               transform_name, seed=42, verbose=False,
               mean_subtract=False, lam_scale=1.0):
    """
    One complete experiment run.

    Parameters
    ----------
    tensor_true    : ground-truth tensor (n1, n2, n3)
    sample_ratio   : fraction of entries observed
    corrupt_ratio  : fraction of observed entries corrupted
    transform_name : 'dft', 'wavelet', or 'data_driven'
    seed           : random seed
    verbose        : print per-iteration ADMM info
    mean_subtract  : if True, subtract per-pixel mean across slices before
                     solving (makes tensor more low-rank), then add back.
                     NOTE: can hurt when observations are sparse/corrupted.
    lam_scale      : multiplier for the default lambda.  >1 = more sparse
                     penalty, <1 = more low-rank penalty.

    Returns a dict with:
      psnr, rse, ssim, tubal_rank, time_s, iterations, converged,
      L_recovered, S_recovered, info, M_observed, Omega
    """
    n1, n2, n3 = tensor_true.shape

    # Generate corrupted + incomplete problem
    M_observed, Omega, S_true = generate_problem(
        tensor_true, sample_ratio, corrupt_ratio, seed=seed
    )

    # --- Mean subtraction pre-processing ---
    # Subtracting the mean face makes the residual much more low-rank,
    # which is exactly what nuclear-norm minimisation exploits.
    # IMPORTANT: only subtract from observed entries; unobserved must stay 0.
    if mean_subtract:
        # Compute mean only from observed entries per pixel
        mean_face = np.zeros((n1, n2), dtype=np.float64)
        count     = np.zeros((n1, n2), dtype=np.float64)
        for k in range(n3):
            mask_k = Omega[:, :, k]
            mean_face[mask_k] += M_observed[:, :, k][mask_k]
            count[mask_k] += 1
        count[count == 0] = 1  # avoid division by zero
        mean_face /= count

        # Subtract mean ONLY from observed entries (unobserved stay 0)
        M_centered = M_observed.copy()
        for k in range(n3):
            mask_k = Omega[:, :, k]
            M_centered[:, :, k][mask_k] -= mean_face[mask_k]
    else:
        M_centered = M_observed
        mean_face  = None

    # ------------------------------------------------------------------
    # Two-stage procedure matching MATLAB Demo.m:
    #   Stage 1 (for data_driven only): run DFT-TNN first to get a clean
    #            recovered tensor, then compute the PCA-based Phi from it.
    #   All other transforms: build Phi directly and run once.
    # ------------------------------------------------------------------
    scale = _svt_thresh_scale(transform_name, n3)
    lam_base = _matlab_default_lam(transform_name, n1, n2, n3)
    lam = lam_base * lam_scale

    if transform_name == 'data_driven':
        # Stage 1 — Wavelet recovery (robust even at high corruption)
        Phi_wav = get_transform('wavelet', n3)
        lam_wav = _matlab_default_lam('wavelet', n1, n2, n3) * lam_scale
        scale_wav = _svt_thresh_scale('wavelet', n3)
        L_wav, _, _ = robust_tensor_completion(
            M_centered, Omega, Phi_wav,
            lam=lam_wav, svt_thresh_scale=scale_wav, verbose=False
        )
        # Stage 2 — data-driven Phi derived from the wavelet-recovered tensor
        Phi = get_transform('data_driven', n3, tensor_data=L_wav)
    else:
        Phi = get_transform(
            transform_name, n3,
            tensor_data=M_centered,
            Omega=Omega
        )

    # Run real ADMM solver
    t0 = time.time()
    L_out, S_out, info = robust_tensor_completion(
        M_centered, Omega, Phi, lam=lam,
        svt_thresh_scale=scale, verbose=verbose
    )
    elapsed = time.time() - t0

    # --- Add mean back ---
    if mean_subtract and mean_face is not None:
        for k in range(n3):
            L_out[:, :, k] += mean_face

    # Clip to valid range
    L_out = np.clip(L_out, 0, 1)

    rank, _ = tubal_rank(L_out, Phi)

    return {
        'transform'    : transform_name,
        'sample_ratio' : sample_ratio,
        'corrupt_ratio': corrupt_ratio,
        'psnr'         : compute_psnr(tensor_true, L_out),
        'rse'          : compute_rse(tensor_true, L_out),
        'ssim'         : compute_ssim(tensor_true, L_out),
        'tubal_rank'   : rank,
        'time_s'       : elapsed,
        'iterations'   : info['iterations'],
        'converged'    : info['converged'],
        'L_recovered'  : L_out,
        'S_recovered'  : S_out,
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
    ax.set_title('Face Dataset - PSNR by Transform and Condition')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, 'face_psnr_comparison.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def _plot_recovery_grid(tensor_true, results, sr, cr, save_dir):
    """
    Recovered face images for one condition:
      rows = 4 selected slices, columns = Original | Observed | DFT | Wavelet | Data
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
                if ci >= 2:
                    tname = TRANSFORM_NAMES[ci - 2]
                    psnr_val = results[(tname, sr, cr)]['psnr']
                    ax.set_title(f'{label}\n({psnr_val:.1f} dB)', fontsize=9)
                else:
                    ax.set_title(label, fontsize=9)
            if ci == 0:
                ax.set_ylabel(f'Slice {k}', fontsize=8)

    cond = _condition_label(sr, cr)
    fig.suptitle(f'Face Recovery - {cond}', fontsize=11)
    plt.tight_layout()
    fname = f"face_recovery_sr{int(sr*100)}_cr{int(cr*100)}.png"
    path  = os.path.join(save_dir, fname)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def _plot_convergence(results, sr, cr, save_dir):
    """
    Convergence curves: relative change and objective vs iteration.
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
    fname = f"face_convergence_sr{int(sr*100)}_cr{int(cr*100)}.png"
    path  = os.path.join(save_dir, fname)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def _plot_tubal_rank(tensor_true, results, sr, cr, save_dir):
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
    ax.set_title(f'Tubal Rank Comparison - Face ({cond})')
    ax.set_ylabel('Tubal Rank')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, 'face_tubal_rank.png')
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
    path = os.path.join(save_dir, 'face_results.csv')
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
    """Print a formatted results table to stdout."""
    header = (
        f"{'Transform':<14} {'Sampling':>9} {'Corrupt':>9} "
        f"{'PSNR(dB)':>10} {'RSE':>10} {'SSIM':>8} "
        f"{'Rank':>6} {'Iters':>6} {'Time(s)':>8}"
    )
    print("\n" + "=" * len(header))
    print("Face Dataset Results")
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

def _run_one_dataset(tensor_true, label, save_dir, seed=42, verbose=False,
                     mean_subtract=False, lam_scale=1.0):
    """
    Run the 12-experiment grid on one loaded tensor and save results
    into save_dir/{label}/.
    """
    out_dir = os.path.join(save_dir, label)
    os.makedirs(out_dir, exist_ok=True)

    # ---- Ensure n_images is power of 2 for wavelet compatibility ----
    actual_n3 = tensor_true.shape[2]
    pow2 = 1
    while pow2 * 2 <= actual_n3:
        pow2 *= 2
    if pow2 < actual_n3:
        print(f"  Trimming {actual_n3} images to {pow2} (power of 2 for wavelet).")
        tensor_true = tensor_true[:, :, :pow2]

    print(f"  Final tensor shape: {tensor_true.shape}")
    print(f"  Value range: [{tensor_true.min():.3f}, {tensor_true.max():.3f}]")
    print(f"  Mean subtraction: {mean_subtract},  Lambda scale: {lam_scale}")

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
                    mean_subtract=mean_subtract, lam_scale=lam_scale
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
    _save_csv(results, out_dir)
    _plot_psnr_table(results, out_dir)

    for sr in SAMPLE_RATIOS:
        for cr in CORRUPT_RATIOS:
            _plot_recovery_grid(tensor_true, results, sr, cr, out_dir)

    _plot_tubal_rank(tensor_true, results, sr=0.70, cr=0.10, save_dir=out_dir)
    _plot_convergence(results, sr=0.70, cr=0.10, save_dir=out_dir)
    _plot_convergence(results, sr=0.50, cr=0.20, save_dir=out_dir)

    print(f"\nResults saved to: {out_dir}/")
    return results


def run_face_experiment(
    data_path: str = None,
    subject: str = None,
    all_datasets: bool = False,
    resize: tuple = (96, 84),
    max_images: int = 64,
    save_dir: str = None,
    seed: int = 42,
    verbose: bool = False,
    mean_subtract: bool = False,
    lam_scale: float = 1.0,
):
    """
    Run the full 12-run face experiment grid.

    Parameters
    ----------
    data_path      : path to a specific dataset dir, a parent dir containing
                     multiple datasets (e.g. data/face/), or a .npy file.
                     If None, falls back to synthetic faces.
    subject        : subject folder name (e.g. 's1' for ORL, 'yaleB11' for Yale).
                     If None, uses first available subject.
    all_datasets   : if True and data_path is a parent dir, run experiments on
                     ALL discovered datasets/subjects (each gets its own output
                     subfolder).  If False, runs only on the first found.
    resize         : (height, width) per image.
    max_images     : max images to load per subject.
    save_dir       : base directory for results (default: results/faces/).
                     Each dataset/subject writes to save_dir/{label}/.
    seed           : random seed.
    verbose        : print per-iteration ADMM progress.
    mean_subtract  : subtract per-pixel mean before solving (improves low-rank).
    lam_scale      : multiplier for default lambda (tune per dataset).

    Returns
    -------
    all_results : dict mapping label -> results dict
    """
    if save_dir is None:
        save_dir = os.path.join(
            os.path.dirname(__file__), '..', 'results', 'faces'
        )
    os.makedirs(save_dir, exist_ok=True)

    all_results = {}

    # ---- Try auto-discovery if data_path is a parent dir ----
    if data_path is not None and os.path.isdir(data_path):
        entries = discover_datasets(data_path)
        if entries:
            print(f"Discovered {len(entries)} dataset/subject combinations "
                  f"in {data_path}:")
            for e in entries:
                print(f"  - {e['label']}  ({e['path']}, subject={e['subject']})")

            if not all_datasets:
                # Pick just the first entry
                entries = entries[:1]
                print(f"\nRunning on first entry only. "
                      f"Use --all-datasets to run on all {len(discover_datasets(data_path))}.")

            for entry in entries:
                label = entry['label']
                print(f"\n{'=' * 60}")
                print(f"  Dataset: {label}")
                print(f"{'=' * 60}")
                try:
                    tensor_true = load_faces(
                        entry['path'], subject=entry['subject'],
                        resize=resize, max_images=max_images
                    )
                    print(f"  Loaded tensor shape: {tensor_true.shape}")
                    res = _run_one_dataset(
                        tensor_true, label, save_dir,
                        seed=seed, verbose=verbose,
                        mean_subtract=mean_subtract, lam_scale=lam_scale
                    )
                    all_results[label] = res
                except (FileNotFoundError, ValueError, ImportError) as e:
                    print(f"  SKIPPED ({e})")

            print(f"\n{'=' * 60}")
            print(f"All experiments completed! "
                  f"({len(all_results)} datasets processed)")
            print(f"Results in: {save_dir}/")
            print(f"{'=' * 60}")
            return all_results

        # No auto-discovered entries — try loading directly
        try:
            print(f"Loading face data from: {data_path}")
            tensor_true = load_faces(
                data_path, subject=subject,
                resize=resize, max_images=max_images
            )
            print(f"  Loaded tensor shape: {tensor_true.shape}")
            label = subject or os.path.basename(data_path.rstrip('/'))
            res = _run_one_dataset(
                tensor_true, label, save_dir,
                seed=seed, verbose=verbose,
                mean_subtract=mean_subtract, lam_scale=lam_scale
            )
            all_results[label] = res
            return all_results
        except (FileNotFoundError, ValueError, ImportError) as e:
            print(f"  WARNING: {e}")

    # ---- Synthetic fallback ----
    print(f"Using synthetic face tensor "
          f"(shape {resize[0]}x{resize[1]}x{max_images}).")
    print("  -> Provide --data path to face dataset for real results.")
    tensor_true = generate_synthetic_faces(
        height=resize[0], width=resize[1],
        n_images=max_images, seed=seed
    )
    print(f"  Synthetic tensor shape: {tensor_true.shape}")
    res = _run_one_dataset(
        tensor_true, 'synthetic', save_dir,
        seed=seed, verbose=verbose,
        mean_subtract=mean_subtract, lam_scale=lam_scale
    )
    all_results['synthetic'] = res
    return all_results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description="Face dataset — robust tensor completion experiments"
    )
    parser.add_argument(
        '--data', type=str, default=None,
        help='Path to face dataset root (e.g. data/face/ for all datasets, '
             'or data/face/AT&T_ORL_Face_Dataset for one)'
    )
    parser.add_argument(
        '--subject', type=str, default=None,
        help='Subject folder name (e.g. s1 for ORL, yaleB11 for Yale)'
    )
    parser.add_argument(
        '--all-datasets', action='store_true',
        help='Run experiments on ALL discovered datasets/subjects'
    )
    parser.add_argument(
        '--resize', type=int, nargs=2, default=[96, 84],
        metavar=('H', 'W'),
        help='Image resize dimensions (default: 96 84)'
    )
    parser.add_argument(
        '--max_images', type=int, default=64,
        help='Max images per subject (default: 64)'
    )
    parser.add_argument(
        '--save_dir', type=str, default=None,
        help='Base directory for results (default: results/faces/)'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed (default: 42)'
    )
    parser.add_argument(
        '--verbose', action='store_true',
        help='Print per-iteration ADMM progress'
    )
    parser.add_argument(
        '--mean-sub', action='store_true',
        help='Enable mean subtraction pre-processing (experimental)'
    )
    parser.add_argument(
        '--lam-scale', type=float, default=1.0,
        help='Lambda scaling factor (default: 1.0). '
             '>1 = more sparse penalty, <1 = more low-rank penalty'
    )
    args = parser.parse_args()

    run_face_experiment(
        data_path=args.data,
        subject=args.subject,
        all_datasets=args.all_datasets,
        resize=tuple(args.resize),
        max_images=args.max_images,
        save_dir=args.save_dir,
        seed=args.seed,
        verbose=args.verbose,
        mean_subtract=args.mean_sub,
        lam_scale=args.lam_scale,
    )
