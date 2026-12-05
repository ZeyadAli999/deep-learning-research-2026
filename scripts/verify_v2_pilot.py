"""Verify the three private Task 13 outputs and export aggregate recovery evidence."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from aie332.checkpoints import load_checkpoint
from aie332.provenance import file_digest
from aie332.study import write_json
from aie332.v2.pilot_checks import compare_recovery


def read_stage(directory: Path, mode: str) -> tuple[dict, dict]:
    report = json.loads((directory / 'v2-pilot.json').read_text(encoding='utf-8'))
    if report.get('mode') != mode or report.get('purpose') != 'pilot only':
        raise ValueError('Incorrect stage or a nonpilot output')
    if report['new_epochs'] != (2 if mode == 'reference' else 1):
        raise ValueError('Unexpected number of executed pilot epochs')
    for artifact, key in (('last.ckpt', 'last_sha256'), ('best.ckpt', 'best_sha256'), ('epochs.jsonl', 'epochs_sha256')):
        if file_digest(directory / artifact) != report[key]:
            raise ValueError(f'{mode}: invalid digest for {artifact}')
    state = load_checkpoint(directory / 'last.ckpt', report['identity'])
    best = load_checkpoint(directory / 'best.ckpt', report['identity'])
    if best['epoch'] != state['best_epoch'] or best['accuracy'] != state['best_accuracy']:
        raise ValueError('Inconsistent selected checkpoint')
    if report['epochs'] != state['history'] or report['identity']['purpose'] != 'pilot':
        raise ValueError('Pilot history or purpose mismatch')
    torch.testing.assert_close(best['model'], state['best_model'], atol=0, rtol=0)
    durable_history = [json.loads(line) for line in (directory / 'epochs.jsonl').read_text(encoding='utf-8').splitlines()]
    if durable_history != state['history']:
        raise ValueError('Saved epoch log differs from the checkpoint')
    report['checkpoint_io'] = json.loads((directory / 'checkpoint-io.json').read_bytes())
    if (report['checkpoint_io']['sha256'] != report['last_sha256']
            or report['checkpoint_io']['bytes'] != (directory / 'last.ckpt').stat().st_size):
        raise ValueError('Checkpoint storage receipt differs from the retrieved artifact')
    return report, state


def project(reports: dict) -> dict:
    observed = [reports['start']['epochs'][0], reports['resume']['epochs'][1], *reports['reference']['epochs']]
    training = median(row['training_seconds'] for row in observed)
    validation = median(row['validation_seconds'] for row in observed)
    dev = reports['resume']['dev']
    rates = {name: value['forwards'] / value['forward_wall_seconds'] for name, value in dev.items()}
    unknown_fit = [f'{name}/{key}' for name, item in dev.items() for key, fit in item['fits'].items()
                   if fit.get('gate_failure')]
    shard = reports['resume']['synthetic_shard']
    components = {'three_mobile_training_minutes': 90 * (training + validation) / 60,
                  'six_development_forwards_minutes': sum(150_000 / speed / 60 for speed in rates.values()),
                  'target_model_forwards_minutes': sum(8_100_000 / speed / 60 for speed in rates.values())}
    total = sum(components.values())
    return {'median_training_images_per_second': 45_000 / training,
            'median_validation_images_per_second': 5_000 / validation,
            'dev_image_view_forwards_per_second': rates, 'pilot_fit_gates_failed': unknown_fit,
            'projected_minutes': components | {'model_work_total': total, 'including_25pct_headroom': total * 1.25},
            'projected_sealed_condition_shard_bytes': shard['archive_bytes'] * 450,
            'projected_mask_bytes': shard['mask_bytes'] * 450,
            'projected_prediction_bytes': shard['prediction_bytes'] * 450,
            'projected_event_bytes': shard['event_bytes'] * 450,
            'projected_probabilities_bytes': shard['probability_bytes'] * 450,
            'projected_steward_shard_verify_minutes': shard['verify_seconds'] * 450 / 60,
            'projected_shard_write_minutes': shard['write_seconds'] * 450 / 60}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('start', 'resume', 'reference', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    if len({p.resolve() for p in (args.start, args.resume, args.reference)}) != 3:
        raise ValueError('Three separately retrieved sessions are required')
    reports, states = {}, {}
    for mode in ('start', 'resume', 'reference'):
        reports[mode], states[mode] = read_stage(getattr(args, mode), mode)
    if len({r['runtime_sha256'] for r in reports.values()}) != 1 or len(
            {r['synthetic_shard']['array_digest'] for r in reports.values()}) != 1:
        raise ValueError('Numerical profile or representative shard differs across fresh sessions')
    restore = json.loads((args.resume / 'recovery-input.json').read_text(encoding='utf-8'))
    if (states['start']['next_epoch'] != 1 or len(states['start']['history']) != 1
            or states['resume']['history'][:1] != states['start']['history']
            or restore.get('restored_checkpoint_sha256') != reports['start']['last_sha256']):
        raise ValueError('The resumed job did not continue the exact start state')
    proof = compare_recovery(states['resume'], states['reference'])
    write_json(args.output, {'stages': reports, 'recovery': proof, 'recovery_input': restore,
                             'representative_replay_equal': True, 'projection': project(reports)})


if __name__ == '__main__':
    main()
