"""Verify private Task 14 artifacts and export aggregate evidence only."""

import argparse
import json
import math
import statistics
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from aie332.checkpoints import load_checkpoint, run_identity
from aie332.preflight import runtime_profile_sha256
from aie332.provenance import digest, file_digest
from aie332.study import verified, write_json
from aie332.training import TrainingConfig, make_optimizer
from aie332.v2.design import ARCHITECTURES, LAMBDAS, SEEDS, VERSION
from aie332.v2.model import CifarMobileNetV2
from aie332.v2.pilot import mobile_config
from aie332.v2.workflow import frozen_predictors
from stage_v2_full import cloud_settings

TRAIN_ARTIFACTS = {'best.ckpt', 'last.ckpt', 'epochs.jsonl', 'checkpoint-io.json'}


def verify_epochs(rows, seed):
    if len(rows) != 30 or any(row['epoch'] != i or row['seed'] != seed for i, row in enumerate(rows)):
        raise ValueError('Expected exactly 30 ordered epochs of one seed')
    if len({row['order_sha256'] for row in rows}) != 30:
        raise ValueError('Duplicate training epoch orders')
    for i, row in enumerate(rows):
        expected_lr = .1 * (1 + math.cos(math.pi * i / 30)) / 2
        durations = row['training_seconds'], row['validation_seconds']
        if (not math.isclose(row['lr'], expected_lr, abs_tol=1e-15)
                or any(not math.isfinite(value) or value <= 0 for value in durations)
                or any(not 0 <= row[f'{stage}_accuracy'] <= 1
                       or not math.isfinite(row[f'{stage}_loss']) or row[f'{stage}_loss'] < 0
                       for stage in ('train', 'validation'))):
            raise ValueError('Invalid epoch metric or learning-rate schedule')
    return max(rows, key=lambda row: row['validation_accuracy'])


def verify_training(folder, settings, seed, approval_sha):
    run = json.loads((folder / 'training.json').read_bytes())
    identity = run_identity(seed, mobile_config('full-training'), settings['source_sha'], settings['split_sha256'])
    identity.update(input_sha256=settings['train_manifest_sha256'],
                    runtime_sha256=settings['runtime_profile_sha256'], approval_sha256=approval_sha,
                    purpose='full-training')
    if (run['identity'] != identity or run['version'] != VERSION or run['completed_epochs'] != 30
            or runtime_profile_sha256(run['runtime']) != identity['runtime_sha256']
            or run['replay']['array_digest'] != settings['replay_array_sha256']
            or set(run['artifact_sha256']) != TRAIN_ARTIFACTS):
        raise ValueError('Foreign or incomplete training report')
    files = {name: verified(folder / name, sha) for name, sha in run['artifact_sha256'].items()}
    best = load_checkpoint(files['best.ckpt'], identity)
    last = load_checkpoint(files['last.ckpt'], identity)
    rows = [json.loads(line) for line in files['epochs.jsonl'].read_bytes().splitlines()]
    winner = verify_epochs(rows, seed)
    check_io = json.loads(files['checkpoint-io.json'].read_bytes())
    stats = np.asarray(last['stats'])
    if (winner != run['best'] or rows[-1] != run['final'] or rows != last['history']
            or best['epoch'] != winner['epoch'] or last['best_epoch'] != winner['epoch']
            or best['accuracy'] != winner['validation_accuracy'] or best['accuracy'] != last['best_accuracy']
            or last['next_epoch'] != 30 or last['scheduler']['last_epoch'] != 30
            or not last['optimizer']['state'] or last['rng']['cuda'] is None
            or not 0 < run['peak_reserved_vram_bytes'] <= .8 * run['runtime']['vram_total_bytes']
            or check_io['epoch'] != 29 or check_io['sha256'] != run['artifact_sha256']['last.ckpt']
            or check_io['bytes'] != files['last.ckpt'].stat().st_size
            or stats.shape != (2, 3) or not np.isfinite(stats).all() or min(stats[1]) <= 0
            or stats.tolist() != run['normalization']):
        raise ValueError('Invalid checkpoint, selection, recovery state, or memory limit')
    for name, value in last['best_model'].items():
        if not torch.isfinite(value).all().item() or not torch.equal(best['model'][name], value):
            raise ValueError('Best checkpoint disagrees with its saved weights')
    if set(best['model']) != set(last['model']) or not all(
            torch.isfinite(value).all().item() for value in last['model'].values()):
        raise ValueError('Invalid final checkpoint tensors')
    model = CifarMobileNetV2()
    model.load_state_dict(best['model'], strict=True)
    model.load_state_dict(last['model'], strict=True)
    config = TrainingConfig()
    if best['config'] != asdict(config) or last['config'] != asdict(config):
        raise ValueError('Checkpoint training recipe differs from the approved recipe')
    optimizer = make_optimizer(model, config)
    optimizer.load_state_dict(last['optimizer'])
    for group in optimizer.param_groups:
        if group['momentum'] != config.momentum or group['lr'] != 0:
            raise ValueError('Recovery optimizer differs from the approved end-of-run schedule')
        for param in group['params']:
            buf = optimizer.state[param].get('momentum_buffer')
            if buf is None or buf.shape != param.shape or not torch.isfinite(buf).all().item():
                raise ValueError('Invalid recovery momentum buffer')
    return run | {'epochs': rows, 'checkpoint_io': check_io,
                  'artifact_bytes': {name: path.stat().st_size for name, path in files.items()}}


def candidate_rows(data, penalty):
    fields = ('candidate_nll', 'candidate_iterations', 'candidate_gradient_inf', 'candidate_status')
    if any(len(data[field]) != len(LAMBDAS) for field in fields):
        raise ValueError('Incomplete lambda grid')
    result = []
    for value, (nll, iterations, gradient, status) in zip(
            LAMBDAS, zip(*(data[field] for field in fields), strict=True), strict=True):
        if (type(status) is not int or status != 0 or type(iterations) is not int
                or not math.isfinite(nll) or nll < 0 or not 0 <= iterations <= 1000
                or not math.isfinite(gradient) or gradient < 0):
            raise ValueError('Nonconverged or nonfinite candidate fit')
        result.append(dict(penalty=value, nll=nll, iterations=iterations, gradient_inf=gradient,
                           status=status, selected=value == penalty))
    expected = max(row['penalty'] for row in result if row['nll'] <= min(data['candidate_nll']) + 1e-8)
    support = data['support']
    if (penalty != expected or len(support) != 3 or any(type(count) is not int or not 1 <= count <= 3500
                                                      for count in support) or min(support[:2]) < 20):
        raise ValueError('Invalid selection or benefit support')
    if len(data['event_brier']) != 2 or any(not 0 <= x <= 1 for x in data['event_brier']):
        raise ValueError('Invalid development event Brier score')
    if len(data['reliability']) != 2 or any(
            len(event) != 10 or sum(row[0] for row in event) != 3000 for event in data['reliability']):
        raise ValueError('Incomplete development reliability bins')
    for event in data['reliability']:
        for bin_index, (count, probability_sum, positives) in enumerate(event):
            tolerance = 1e-9 * max(count, 1)
            if (type(count) is not int or not 0 <= count <= 3000
                    or not math.isfinite(positives) or positives != int(positives) or not 0 <= positives <= count
                    or not bin_index * count / 10 - tolerance <= probability_sum <= (bin_index + 1) * count / 10 + tolerance):
                raise ValueError('Invalid development reliability bin')
    return result


def verify_development(path, approval_path, settings, architecture, seed, selected_checkpoint_sha, selected_identity):
    approval, result = (json.loads(p.read_bytes()) for p in (approval_path, path))
    file_sha = file_digest(path)
    if (any(approval.get(field) != value for field, value in settings.items())
            or approval['scope'] != 'v2-train-only-development'
            or result['approval_sha256'] != file_digest(approval_path)
            or result['runtime_sha256'] != settings['runtime_profile_sha256']
            or result['replay_array_sha256'] != settings['replay_array_sha256']
            or result['architecture'] != architecture or approval['architecture'] != architecture
            or result['seed'] != seed or approval['seed'] != seed
            or approval['checkpoint_sha256'] != selected_checkpoint_sha
            or approval['checkpoint_identity'] != selected_identity
            or not 0 < result['peak_reserved_vram_bytes'] <= .8 * result['cuda_vram_total_bytes']
            or result['actual_forwards'] != 50000 or result['warmup_forwards'] != 640
            or not math.isfinite(result['forward_wall_seconds']) or result['forward_wall_seconds'] <= 0
            or set(result['diagnostics']) != {'full', 'entropy_only'}):
        raise ValueError('Foreign or incomplete development result')
    lock = {key: approval[key] for key in ('checkpoint_sha256', 'development_sha256')}
    lock.update(predictor_sha256=result['predictor_sha256'], predictor_file_sha256=file_sha)
    full, reduced = frozen_predictors(path, lock)
    diagnostics = {}
    for name, predictor in (('full', full), ('entropy_only', reduced)):
        fit = result['diagnostics'][name]
        keys = ('support', 'event_brier', 'reliability')
        diagnostics[name] = {key: fit[key] for key in keys} | {
            'selected_lambda': predictor.penalty, 'predictor_sha256': digest(asdict(predictor)),
            'candidates': candidate_rows(fit, predictor.penalty)}
    full_fit, entropy_fit = (diagnostics[name] for name in ('full', 'entropy_only'))
    if (full_fit['support'] != entropy_fit['support'] or any(
            sum(row[2] for row in left) != sum(row[2] for row in right)
            for left, right in zip(full_fit['reliability'], entropy_fit['reliability'], strict=True))):
        raise ValueError('Fit variants disagree on shared development outcomes')
    return lock | {key: result[key] for key in ('approval_sha256', 'actual_forwards', 'warmup_forwards',
                  'forward_wall_seconds', 'peak_reserved_vram_bytes', 'runtime_sha256', 'replay_array_sha256')} | {
        'checkpoint_identity': approval['checkpoint_identity'], 'predictor_bytes': path.stat().st_size,
        'diagnostics': diagnostics}


def aggregate(work, destination, settings, receipt, training):
    v1 = json.loads(Path('paper/results/task06/summary.json').read_bytes())['runs']
    dev = {}
    for architecture in ARCHITECTURES:
        for seed in SEEDS:
            key = f'{architecture}-{seed}'
            run = training[seed] if architecture == 'mobilenetv2-05' else v1[str(seed)]
            dev[key] = verify_development(work / 'out-development' / 'development' / f'{key}.json',
                                          work / 'selected' / f'task14-dev-{key}.json', settings,
                                          architecture, seed, run['artifact_sha256']['best.ckpt'], run['identity'])
    if len({row['development_sha256'] for row in dev.values()}) != 1:
        raise ValueError('Development splits must match across the frozen backbones')
    session_path = work / 'out-development' / 'development' / 'session.json'
    session = json.loads(session_path.read_bytes())
    durations = session['standalone_process_seconds']
    if (set(durations) != {f'task14-dev-{key}.json' for key in dev}
            or any(not math.isfinite(seconds) for seconds in durations.values())
            or any(durations[f'task14-dev-{key}.json'] <= row['forward_wall_seconds'] for key, row in dev.items())
            or not math.isfinite(session['notebook_wall_seconds'])
            or session['notebook_wall_seconds'] < sum(durations.values())):
        raise ValueError('Invalid development runtime accounting')
    metrics = {}
    for phase in ('best', 'final'):
        metrics[phase] = {}
        for metric in ('train_accuracy', 'train_loss', 'validation_accuracy', 'validation_loss'):
            values = [run[phase][metric] for run in training.values()]
            metrics[phase][metric] = {'mean': statistics.mean(values), 'sample_sd': statistics.stdev(values)}
    write_json(destination, {'training': training, 'development': dev, 'metrics_across_seeds': metrics,
                              'cloud_settings': settings, 'receipt': receipt,
                              'development_session': session | {'sha256': file_digest(session_path)}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if bool(args.output) == bool(args.seed):
        parser.error('Select --seed for verification or --output for complete aggregate evidence')
    settings = cloud_settings(args.commit)
    receipt = json.loads((args.work / 'source-receipt.json').read_bytes())
    training = {seed: verify_training(args.work / f'out-{seed}' / 'train', settings, seed,
                                      receipt['approvals'][f'task14-train-{seed}.json'])
                for seed in ((args.seed,) if args.seed else SEEDS)}
    if args.seed:
        print(f'Verified 30 epochs and persisted state for seed {args.seed}')
    else:
        aggregate(args.work, args.output, settings, receipt, training)


if __name__ == '__main__':
    main()
