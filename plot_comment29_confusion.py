import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('MPLCONFIGDIR', os.path.join(HERE, 'result2', '.mpl_cache'))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def _normalize_rows(confusion):
    confusion = np.asarray(confusion, dtype=np.float64)
    row_sum = confusion.sum(axis=1, keepdims=True)
    return np.divide(confusion, row_sum, out=np.zeros_like(confusion), where=row_sum != 0)


def _load_matrices(result_path):
    with open(result_path, 'r', encoding='utf-8') as f:
        payload = json.load(f)

    matrices = {}
    for item in payload['metrics']:
        method = item['train_type']
        matrices[method] = _normalize_rows(item['test_confusion_matrix'])
    return matrices


def plot_comment29_confusion(result_path, output_prefix):
    mpl.rcParams['font.family'] = 'Times New Roman'
    mpl.rcParams['mathtext.fontset'] = 'stix'
    mpl.rcParams['axes.unicode_minus'] = False

    matrices = _load_matrices(result_path)
    methods = [
        ('fedavg', 'FedAvg', '(a) FedAvg confusion matrix'),
        ('fedprox', 'FedProx', '(b) FedProx confusion matrix'),
        ('fedfocal', 'FedFocal', '(c) FedFocal confusion matrix'),
        ('dg-fl', 'DG-FL', '(d) DG-FL confusion matrix'),
    ]
    labels = ['N', 'IF', 'OF', 'CF']

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 8.8), dpi=300)
    axes = axes.reshape(-1)

    for ax, (key, title, caption) in zip(axes, methods):
        matrix = matrices[key]
        image = ax.imshow(matrix, cmap='Greens', vmin=0.0, vmax=1.0, aspect='equal')

        ax.set_title(title, fontsize=20, pad=8)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, fontsize=15)
        ax.set_yticklabels(labels, fontsize=15)
        ax.set_xlabel('Forecast category', fontsize=14)
        ax.set_ylabel('Real category', fontsize=14)
        ax.tick_params(axis='both', which='major', length=3, width=0.8)

        ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=1.0)

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.0)
            spine.set_color('0.25')

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(
                    j,
                    i,
                    f'{matrix[i, j]:.2f}',
                    ha='center',
                    va='center',
                    fontsize=10,
                    color='black',
                )

        cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.045)
        cbar.set_ticks(np.linspace(0, 1, 6))
        cbar.ax.tick_params(labelsize=14, width=0.8, length=3)
        cbar.outline.set_linewidth(0.8)

        ax.text(
            0.5,
            -0.23,
            caption,
            transform=ax.transAxes,
            ha='center',
            va='top',
            fontsize=15,
        )

    fig.subplots_adjust(left=0.08, right=0.95, top=0.94, bottom=0.08, wspace=0.30, hspace=0.46)

    os.makedirs(os.path.dirname(output_prefix), exist_ok=True)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(f'{output_prefix}.{ext}', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    result_path = os.path.join(HERE, 'result2', 'foxconn-al7075-fedavg-clients-methods-4.json')
    output_prefix = os.path.join(HERE, 'result2', 'comment29_confusion_matrices')
    plot_comment29_confusion(result_path, output_prefix)
    print('saved:', output_prefix + '.png')
    print('saved:', output_prefix + '.pdf')
    print('saved:', output_prefix + '.svg')
