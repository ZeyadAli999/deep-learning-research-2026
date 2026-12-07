"""Export the 48 aggregate candidate diagnostics from verified Task 14 evidence."""

import argparse
import csv
import io
import json
from pathlib import Path

from aie332.provenance import atomic_write
from aie332.v2.design import ARCHITECTURES, LAMBDAS, SEEDS

VARIANTS = ('full', 'entropy_only')
FIELDS = ('architecture', 'seed', 'fit', 'lambda', 'validation_nll', 'iterations', 'gradient_inf',
          'solver_status', 'selected', 'unique_fit_help', 'unique_fit_harm', 'unique_fit_neutral',
          'selected_help_brier', 'selected_harm_brier', 'checkpoint_sha256', 'selected_predictor_sha256')


def diagnostic_rows(summary: dict) -> list[dict]:
    development = summary.get('development', {})
    keys = {(architecture, seed): f'{architecture}-{seed}' for architecture in ARCHITECTURES for seed in SEEDS}
    if summary.get('status') == 'partial' or set(development) != set(keys.values()):
        raise ValueError('Need verified development evidence for all six checkpoints')
    rows = []
    for (architecture, seed), key in keys.items():
        model = development[key]
        variants = model['diagnostics']
        if set(variants) != set(VARIANTS):
            raise ValueError(f'Missing registered fit variant for {key}')
        for variant in VARIANTS:
            fit = variants[variant]
            candidates = fit['candidates']
            selected = [row['penalty'] for row in candidates if row['selected']]
            if tuple(row['penalty'] for row in candidates) != LAMBDAS or selected != [fit['selected_lambda']]:
                raise ValueError(f'Incomplete candidate grid or invalid selection for {key} {variant}')
            help_ids, harm_ids, neutral_ids = fit['support']
            brier_help, brier_harm = fit['event_brier']
            for row in candidates:
                rows.append({'architecture': architecture, 'seed': seed, 'fit': variant, 'lambda': row['penalty'],
                             'validation_nll': row['nll'], 'iterations': row['iterations'],
                             'gradient_inf': row['gradient_inf'], 'solver_status': row['status'],
                             'selected': row['selected'], 'unique_fit_help': help_ids, 'unique_fit_harm': harm_ids,
                             'unique_fit_neutral': neutral_ids, 'selected_help_brier': brier_help,
                             'selected_harm_brier': brier_harm, 'checkpoint_sha256': model['checkpoint_sha256'],
                             'selected_predictor_sha256': fit['predictor_sha256']})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('output_csv', type=Path)
    args = parser.parse_args()
    rows = diagnostic_rows(json.loads(args.summary.read_bytes()))
    content = io.StringIO()
    writer = csv.DictWriter(content, fieldnames=FIELDS, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(args.output_csv, content.getvalue().encode('utf-8'))


if __name__ == '__main__':
    main()
