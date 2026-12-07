"""Produce frozen full and entropy-only coefficients from an authorized training bundle."""

import argparse
import os
from dataclasses import asdict
from pathlib import Path

import torch

from ..checkpoints import load_checkpoint
from ..data import channel_stats
from ..model import CifarResNet20
from ..pilot import load_pilot_inputs
from ..study import read_json, verified, write_json
from .benefit import fit_predictor
from .design import ARCHITECTURES, SEEDS, VERSION
from .model import CifarMobileNetV2
from .pilot import development_views
from .pilot_checks import qualify_cuda
from .shards import predictor_digest
from .benefit import Predictor, Scaler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('approval', 'bundle', 'checkpoint', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--approval-sha', required=True)
    args = parser.parse_args()
    entry = read_json(args.approval, args.approval_sha)
    if (entry.get('version') != VERSION or entry.get('scope') != 'v2-train-only-development'
            or not entry.get('approval_reference') or entry.get('architecture') not in ARCHITECTURES
            or entry.get('seed') not in SEEDS or entry['checkpoint_identity']['seed'] != entry['seed']
            or entry['checkpoint_identity'].get('purpose') in {'pilot', 'synthetic'}
            or os.environ.get('AIE332_SOURCE_SHA') != entry.get('source_sha')
            or os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8' or not torch.cuda.is_available()):
        raise ValueError('Missing approved train-only development context')
    if args.output.exists():
        raise FileExistsError(args.output)
    profile, runtime_sha, replay = qualify_cuda(entry, args.output.parent)
    checkpoint = load_checkpoint(verified(args.checkpoint, entry['checkpoint_sha256']), entry['checkpoint_identity'])
    if checkpoint.get('accuracy') is None or checkpoint['identity']['split_sha256'] != entry['split_sha256']:
        raise ValueError('Expected a validation-selected checkpoint on the original split')
    if entry['architecture'] == 'mobilenetv2-05' and checkpoint['identity'].get('purpose') != 'full-training':
        raise ValueError('Expected a V2 full-training checkpoint')
    images, labels, split = load_pilot_inputs(args.bundle, entry['train_manifest_sha256'])
    if split.sha256 != entry['split_sha256']:
        raise ValueError('Unexpected training split')
    model = (CifarResNet20() if entry['architecture'] == 'resnet20' else CifarMobileNetV2()).cuda()
    model.load_state_dict(checkpoint['model'])
    ids, clean, noisy, labels, partition, wall = development_views(model, images, labels, split,
                                                                  channel_stats(images, split), 'cuda:0')
    if partition.sha256 != entry['development_sha256']:
        raise ValueError('Unexpected predictor development split')
    result = {'version': VERSION, 'development_sha256': partition.sha256,
              'checkpoint_sha256': entry['checkpoint_sha256'], 'approval_sha256': args.approval_sha,
              'forward_wall_seconds': wall, 'actual_forwards': clean.actual_forwards + noisy.actual_forwards,
              'warmup_forwards': 640, 'runtime_sha256': runtime_sha, 'replay_array_sha256': replay['array_digest'],
              'peak_reserved_vram_bytes': torch.cuda.max_memory_reserved(), 'cuda_vram_total_bytes': profile['vram_total_bytes'],
              'architecture': entry['architecture'], 'seed': entry['seed'], 'diagnostics': {}}
    for name in ('full', 'entropy_only'):
        fit = asdict(fit_predictor(ids, clean.probabilities, noisy.probabilities, labels, partition,
                                   entropy_only=name == 'entropy_only'))
        result[name] = fit.pop('predictor')
        result['diagnostics'][name] = fit
    def frozen(name):
        row = dict(result[name])
        row['scaler'] = Scaler(**row['scaler'])
        return Predictor(**row)
    result['predictor_sha256'] = predictor_digest(frozen('full'), frozen('entropy_only'))
    write_json(args.output, result)


if __name__ == '__main__':
    main()
