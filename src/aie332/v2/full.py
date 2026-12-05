"""Hash-approved train-only MobileNetV2 full-run entry point."""

import argparse
import os
import re
import shutil
import time
from pathlib import Path

import torch

from ..pilot import load_pilot_inputs
from ..provenance import digest, file_digest
from ..study import read_json, write_json
from .design import SEEDS, VERSION
from .pilot import fit_mobile, mobile_config
from .pilot_checks import qualify_cuda


def validate_approval(record: dict, source: str, seed: int, until: int, resume: bool) -> None:
    if (not re.fullmatch('[0-9a-f]{40}', source) or record.get('source_sha') != source
            or record.get('version') != VERSION or record.get('scope') != 'v2-mobile-full-training'
            or not record.get('approval_reference') or record.get('seed') != seed or seed not in SEEDS
            or record.get('max_epochs') != 30 or not 1 <= until <= 30
            or record.get('config_sha256') != digest(mobile_config('full-training'))):
        raise ValueError('Unapproved V2 full-training configuration, seed or source')
    if resume and until < 2:
        raise ValueError('Resume requires a later epoch boundary')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('approval', 'bundle', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--approval-sha', required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--until', type=int, default=30)
    parser.add_argument('--resume-sha')
    args = parser.parse_args()
    record = read_json(args.approval, args.approval_sha)
    validate_approval(record, os.environ.get('AIE332_SOURCE_SHA', ''), args.seed, args.until, args.resume_sha is not None)
    if not torch.cuda.is_available() or os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('Full training requires the approved deterministic CUDA settings')
    if args.output.exists() and set(p.name for p in args.output.iterdir()) != ({'last.ckpt'} if args.resume_sha else set()):
        raise ValueError('Choose a fresh output or attach only the verified last checkpoint')
    profile, runtime_sha, replay = qualify_cuda(record, args.output)
    images, labels, split = load_pilot_inputs(args.bundle, record['train_manifest_sha256'])
    if split.sha256 != record.get('split_sha256'):
        raise ValueError('Unexpected training split')
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    state = fit_mobile(images, labels, split, args.output, seed=args.seed, source_sha=record['source_sha'],
                       input_sha=record['train_manifest_sha256'], runtime_sha=runtime_sha, until=args.until,
                       device=torch.device('cuda:0'), purpose='full-training', approval_sha=args.approval_sha,
                       resume_sha=args.resume_sha)
    import resource

    hashes = {name: file_digest(args.output / name) for name in ('best.ckpt', 'last.ckpt', 'epochs.jsonl', 'checkpoint-io.json')}
    write_json(args.output / 'training.json', {'version': VERSION, 'identity': state['identity'],
               'completed_epochs': state['next_epoch'], 'best': state['history'][state['best_epoch']],
               'final': state['history'][-1], 'normalization': state['stats'], 'artifact_sha256': hashes,
               'resumed_checkpoint_sha256': args.resume_sha, 'runtime': profile, 'replay': replay,
               'wall_seconds': time.perf_counter() - began, 'free_scratch_bytes': shutil.disk_usage(args.output).free,
               'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               'peak_allocated_vram_bytes': torch.cuda.max_memory_allocated(),
               'peak_reserved_vram_bytes': torch.cuda.max_memory_reserved()})


if __name__ == '__main__':
    main()
