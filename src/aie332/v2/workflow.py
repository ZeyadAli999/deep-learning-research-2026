"""Private offline condition worker and separately authorized steward entry point."""

import argparse
import os
import platform
from pathlib import Path

import numpy as np
import torch

from ..checkpoints import load_checkpoint
from ..model import CifarResNet20
from ..provenance import canonical_json, digest
from ..study import read_json, verified, write_json
from .analysis import condition_counts, paired_bootstrap, primary_tensor, secondary_summary, steward_score
from .benefit import Predictor, Scaler
from .design import ARCHITECTURES, CONDITIONS, SEEDS, VERSION
from .model import CifarMobileNetV2
from .pilot_checks import numerical_profile, qualify_cuda, shard_bench
from .shards import official_specs, predictor_digest, run_condition


def frozen_predictors(path: Path, model_lock: dict) -> tuple[Predictor, Predictor]:
    data = read_json(path, model_lock['predictor_file_sha256'])
    if data.get('version') != VERSION or data.get('development_sha256') != model_lock['development_sha256']:
        raise ValueError('Foreign predictor development provenance')
    if data.get('checkpoint_sha256') != model_lock['checkpoint_sha256']:
        raise ValueError('Predictor belongs to a different checkpoint')
    result = []
    for name in ('full', 'entropy_only'):
        row = dict(data[name])
        row['scaler'] = Scaler(**row['scaler'])
        result.append(Predictor(**row))
    full, reduced = result
    if full.entropy_only or not reduced.entropy_only or predictor_digest(full, reduced) != model_lock['predictor_sha256']:
        raise ValueError('Unexpected predictor identities')
    return full, reduced


def worker(args, specs, lock):
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8' or not torch.cuda.is_available():
        raise ValueError('Worker requires an approved deterministic Kaggle CUDA runtime')
    qualify_cuda(lock, args.output)
    name = f'{args.architecture}-{args.seed}'
    entry = lock['models'][name]
    state = load_checkpoint(verified(args.checkpoint, entry['checkpoint_sha256']), entry['checkpoint_identity'])
    if (entry['checkpoint_identity']['seed'] != args.seed or state.get('accuracy') is None
            or entry['checkpoint_identity'].get('purpose') in {'pilot', 'synthetic'}):
        raise ValueError('Expected the approved validation-selected checkpoint')
    full, reduced = frozen_predictors(args.predictors, entry)
    model = (CifarResNet20() if args.architecture == 'resnet20' else CifarMobileNetV2()).cuda()
    model.load_state_dict(state['model'])
    ids = np.load(verified(args.targets / 'ids.npy', lock['ids_file_sha256']), allow_pickle=False)
    selected = [k for k in specs if (k.architecture, k.seed) == (args.architecture, args.seed)
                and k.condition in args.conditions]
    if len(selected) != len(args.conditions):
        raise ValueError('Duplicate or invalid condition selection')
    prior = read_json(args.recovery, args.recovery_sha) if args.recovery is not None else {}
    if prior and (prior.get('lock_sha256') != args.lock_sha or not set(prior['seals']) <= {k.name for k in selected}):
        raise ValueError('Foreign recovery seal manifest')
    seals, actual = dict(prior.get('seals', {})), 0
    stats = tuple(tuple(channel) for channel in entry['normalization'])
    if np.asarray(stats).shape != (2, 3) or not np.isfinite(stats).all() or min(stats[1]) <= 0:
        raise ValueError('Invalid pinned train-only normalization')
    for key in selected:
        seal, forwards = run_condition(args.output, specs[key], ids,
                                       args.targets / f'{key.condition}.npy', model, stats, full, reduced,
                                       device='cuda:0', previous_seal=seals.get(key.name))
        seals[key.name] = seal
        actual += forwards
        write_json(args.output / 'segment-seals.json', {'lock_sha256': args.lock_sha, 'seals': seals,
                   'new_forwards': actual})


def steward(args, specs, lock):
    approval = read_json(args.approval, args.approval_sha)
    if (approval.get('version') != VERSION or approval.get('scope') != 'v2-locked-scoring'
            or approval.get('eval_lock_sha256') != args.lock_sha or not approval.get('approval_reference')):
        raise ValueError('Missing separate steward scoring approval')
    torch.set_num_threads(1)
    profile = numerical_profile({'system': platform.system(), 'python': platform.python_version(),
                                 'numpy': np.__version__, 'torch': str(torch.__version__)})
    if digest(profile) != approval.get('steward_runtime_sha256') or platform.system() != 'Linux':
        raise ValueError('Unapproved Linux steward numerical runtime')
    if shard_bench(args.output)['array_digest'] != lock.get('replay_array_sha256'):
        raise ValueError('Steward runtime does not reproduce the pinned array digest')
    frozen = {(a, s): frozen_predictors(args.predictors / f'{a}-{s}.json', lock['models'][f'{a}-{s}'])
              for a in ARCHITECTURES for s in SEEDS}
    sealed = approval['seals']
    if set(sealed) != {k.name for k in specs}:
        raise ValueError('Scoring approval must pin the full matrix')
    seals = {key: sealed[key.name] for key in specs}
    args.output.mkdir(parents=True, exist_ok=True)
    # Exclusive markers prevent silent reuse or overwrites after the steward starts a scoring run.
    with (args.output / 'scoring-start.json').open('xb') as handle:
        handle.write(canonical_json({'approval_sha256': args.approval_sha, 'lock_sha256': args.lock_sha}))
    primary, secondary = {}, {}
    with (args.output / 'chunk-counts.jsonl').open('xb') as results:
        for key, rows in steward_score(args.shards, specs, seals, frozen, args.labels, approval['labels_sha256']):
            results.write(canonical_json({'condition': key.condition, 'architecture': key.architecture,
                                          'seed': key.seed, 'chunks': rows}) + b'\n')
            primary[key] = [{'policies': {p: row['policies'][p] for p in ('3_benefit', '3_entropy')}} for row in rows]
            secondary[key] = condition_counts(rows)
    write_json(args.output / 'inference-summary.json', paired_bootstrap(primary_tensor(primary)))
    write_json(args.output / 'descriptive-summary.json', secondary_summary(secondary))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--lock-sha', required=True)
    stages = parser.add_subparsers(dest='stage', required=True)
    infer, score = stages.add_parser('infer'), stages.add_parser('steward-score')
    for stage, paths in ((infer, ('checkpoint', 'predictors', 'targets', 'output')),
                         (score, ('approval', 'predictors', 'shards', 'labels', 'output'))):
        for path in paths:
            stage.add_argument(f'--{path}', type=Path, required=True)
    infer.add_argument('--architecture', choices=ARCHITECTURES, required=True)
    infer.add_argument('--seed', choices=SEEDS, type=int, required=True)
    infer.add_argument('--conditions', choices=CONDITIONS, nargs='+', required=True)
    infer.add_argument('--recovery', type=Path)
    infer.add_argument('--recovery-sha')
    score.add_argument('--approval-sha', required=True)
    args = parser.parse_args()
    specs, lock = official_specs(args.lock, args.lock_sha)
    if os.environ.get('AIE332_SOURCE_SHA') != lock['source_sha']:
        raise ValueError('Source bundle does not match the evaluation lock')
    if args.stage == 'infer':
        if (args.recovery is None) != (args.recovery_sha is None):
            raise ValueError('Pin the private recovery manifest digest')
        worker(args, specs, lock)
    else:
        steward(args, specs, lock)


if __name__ == '__main__':
    main()
