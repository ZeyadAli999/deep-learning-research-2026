"""Render vector MobileNetV2 curves from verified aggregate epoch records."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(summary: dict, output: Path, *, progress: bool = False) -> None:
    train = summary['training']
    seeds = ('17', '41', '83')
    if (not train or not set(train) <= set(seeds)
            or (not progress and (set(train) != set(seeds) or summary.get('status') == 'partial'))):
        raise ValueError('Need all 90 verified epochs for the full-study figure')
    for seed, run in train.items():
        rows = run['epochs']
        if [row['epoch'] for row in rows] != list(range(30)) or any(row['seed'] != int(seed) for row in rows):
            raise ValueError('Need all 30 ordered epochs for each plotted seed')
        metrics = ('train_accuracy', 'train_loss', 'validation_accuracy', 'validation_loss')
        if any(not math.isfinite(row[key]) or row[key] < 0 or (key.endswith('accuracy') and row[key] > 1)
               for row in rows for key in metrics):
            raise ValueError('Invalid learning-curve metric')
        if run['best'] != max(rows, key=lambda row: row['validation_accuracy']):
            raise ValueError('Selected epoch differs from the registered clean-validation criterion')
    style = {'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
             'pdf.fonttype': 42, 'svg.fonttype': 'none', 'svg.hashsalt': 'aie332-v2-training'}
    colors = ('#155A8A', '#A33F20', '#147459')
    with plt.rc_context(style):
        figure, panels = plt.subplots(2, 2, sharex=True, figsize=(7.1, 4.3), layout='constrained')
        for ax, (kind, metric) in zip(panels.flat, (
                ('train', 'loss'), ('validation', 'loss'),
                ('train', 'accuracy'), ('validation', 'accuracy')), strict=True):
            for seed, color, line in zip(seeds, colors, ('-', '--', '-.'), strict=True):
                if seed not in train:
                    continue
                run = train[seed]
                values = [row[f'{kind}_{metric}'] for row in run['epochs']]
                if metric == 'accuracy':
                    values = [100 * value for value in values]
                ax.plot(range(1, 31), values, label=f'Seed {seed}', color=color, linestyle=line, linewidth=1.3)
                if kind == 'validation':
                    best = run['best']['epoch']
                    ax.plot(best + 1, values[best], marker='o', markersize=4.0, markerfacecolor='white',
                            markeredgecolor=color)
            label = 'Training' if kind == 'train' else 'Clean validation'
            ax.set_title(f'{label} {metric}', loc='left', fontsize=9, weight='semibold')
            ax.set_ylabel('Accuracy (%)' if metric == 'accuracy' else 'Cross-entropy')
            ax.set_xlim(.5, 30.5)
            ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
            ax.grid(axis='y', linewidth=.4, color='#DDE1E4')
            ax.set_axisbelow(True)
        for ax in panels[1]:
            ax.set_xlabel('Training epoch')
        handles, labels = panels[0, 0].get_legend_handles_labels()
        heading = f'Training progress ({len(train)}/3 seeds)' if progress else None
        figure.legend(handles, labels, loc='outside upper center', frameon=False, ncol=3, title=heading)
        figure.get_layout_engine().set(h_pad=.065, w_pad=.06)
        output.mkdir(parents=True, exist_ok=True)
        stem = 'mobilenetv2-training-progress' if progress else 'mobilenetv2-learning-curves'
        for ext in ('pdf', 'svg'):
            date_key = 'CreationDate' if ext == 'pdf' else 'Date'
            path = output / f'{stem}.{ext}'
            figure.savefig(path, format=ext,
                           metadata={'Title': heading or 'MobileNetV2-0.5 training and clean validation by seed',
                                     date_key: None})
            if ext == 'svg':
                path.write_bytes(b''.join(line.rstrip() + b'\n' for line in path.read_bytes().splitlines()))
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--progress', action='store_true', help='Label incomplete seed coverage in a separate figure')
    args = parser.parse_args()
    render(json.loads(args.summary.read_bytes()), args.output, progress=args.progress)


if __name__ == '__main__':
    main()
