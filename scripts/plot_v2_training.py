"""Render vector MobileNetV2 curves from verified aggregate epoch records."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(summary: dict, output: Path) -> None:
    train = summary['training']
    if set(train) != {'17', '41', '83'} or any(
            [row['epoch'] for row in run['epochs']] != list(range(30)) for run in train.values()):
        raise ValueError('Need all 90 verified epochs')
    style = {'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
             'pdf.fonttype': 42, 'svg.fonttype': 'none'}
    colors = ('#155A8A', '#A33F20', '#147459')
    with plt.rc_context(style):
        figure, panels = plt.subplots(2, 2, sharex=True, figsize=(7.1, 4.3), layout='constrained')
        for ax, (kind, metric) in zip(panels.flat, (
                ('train', 'loss'), ('validation', 'loss'),
                ('train', 'accuracy'), ('validation', 'accuracy')), strict=True):
            for (seed, run), color, line in zip(sorted(train.items()), colors, ('-', '--', '-.'), strict=True):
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
        figure.legend(handles, labels, loc='outside upper center', frameon=False, ncol=3)
        figure.get_layout_engine().set(h_pad=.065, w_pad=.06)
        output.mkdir(parents=True, exist_ok=True)
        for ext in ('pdf', 'svg'):
            figure.savefig(output / f'mobilenetv2-learning-curves.{ext}', format=ext,
                           metadata={'Title': 'MobileNetV2-0.5 training and clean validation by seed'})
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    render(json.loads(args.summary.read_bytes()), args.output)


if __name__ == '__main__':
    main()
