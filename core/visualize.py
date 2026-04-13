import matplotlib.pyplot as plt
import numpy as np

def plot_psnr_comparison(results, conditions, title, save_path):
    transforms = list(results.keys())
    x = np.arange(len(conditions))

    width = 0.2

    plt.figure()

    for i, t in enumerate(transforms):
        values = results[t]
        plt.bar(x + i*width, values, width, label=t)

    plt.xticks(x + width, conditions)
    plt.ylabel("PSNR (dB)")
    plt.title(title)
    plt.legend()
    plt.savefig(save_path)
    plt.close()


def plot_recovery_images(original, observed, recovered_dict, slice_idx, save_path):
    titles = ["Original", "Observed"] + list(recovered_dict.keys())
    images = [original[:, :, slice_idx],
              observed[:, :, slice_idx]] + \
             [rec[:, :, slice_idx] for rec in recovered_dict.values()]

    plt.figure(figsize=(12, 3))

    for i, img in enumerate(images):
        plt.subplot(1, len(images), i+1)
        plt.imshow(img, cmap='gray')
        plt.title(titles[i])
        plt.axis('off')

    plt.savefig(save_path)
    plt.close()


def plot_convergence(info_dict, save_path):
    plt.figure()

    for name, info in info_dict.items():
        plt.plot(info['rel_change'], label=name)

    plt.yscale('log')
    plt.xlabel("Iteration")
    plt.ylabel("Relative Change")
    plt.legend()
    plt.savefig(save_path)
    plt.close()


def plot_tubal_rank_comparison(rank_dict, save_path):
    names = list(rank_dict.keys())
    values = list(rank_dict.values())

    plt.figure()
    plt.bar(names, values)
    plt.ylabel("Tubal Rank")
    plt.title("Tubal Rank Comparison")
    plt.savefig(save_path)
    plt.close()


def format_results_table(results, save_path):
    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv(save_path, index=False)