"""Review-gated train-only Kaggle pilot. No test-input option is provided."""

import argparse
import hashlib
import math
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..checkpoints import capture_rng, load_checkpoint, restore_rng, run_identity, write_run_artifacts
from ..data import TrainingSplit, channel_stats, source_assignments, source_image
from ..inference import create_view_cache
from ..model import CifarResNet20
from ..pilot import load_pilot_inputs
from ..preflight import runtime, runtime_profile_sha256
from ..provenance import digest, file_digest
from ..study import read_json, verified, write_json
from ..training import (TrainingConfig, augmented_image, epoch_ids, evaluate, make_optimizer,
                        normalized, seed_run, update_group)
from .benefit import fit_predictor
from .design import SEEDS, VERSION, development_split
from .model import CifarMobileNetV2
from .pilot_checks import numerical_profile, shard_bench


def validate_stage(mode: str, until: int, resume_sha: str | None, expected_runtime: str | None) -> None:
    if (mode, until, resume_sha is not None) not in {('start', 1, False), ('resume', 2, True),
                                                     ('reference', 2, False)}:
        raise ValueError('Invalid pilot mode, epoch boundary or recovery digest')
    if (mode != 'start') != (expected_runtime is not None):
        raise ValueError('Fresh follow-up sessions require the start numerical runtime digest')


def check_memory(device: torch.device) -> None:
    if device.type == 'cuda' and torch.cuda.max_memory_reserved(device) > .8 * torch.cuda.mem_get_info(device)[1]:
        raise RuntimeError('Run exceeded the 80% reserved VRAM limit')


def mobile_config(purpose: str) -> dict:
    return {'version': VERSION, 'backbone': 'mobilenetv2-05', 'purpose': purpose, **asdict(TrainingConfig())}


def fit_mobile(images: np.ndarray, labels: np.ndarray, split: TrainingSplit, output: Path, *, seed: int,
               source_sha: str, input_sha: str, runtime_sha: str, until: int, device: torch.device,
               purpose: str, approval_sha: str, resume_sha: str | None = None) -> dict:
    config = TrainingConfig()
    if purpose == 'full-training':
        if (device.type != 'cuda' or seed not in SEEDS or not 1 <= until <= config.epochs
                or images.shape != (50000, 32, 32, 3) or images.dtype != np.uint8
                or len(split.train) != 45000 or len(split.validation) != 5000):
            raise ValueError('Full training requires the registered training-only data and CUDA scope')
    elif (purpose not in {'pilot', 'synthetic'} or not 1 <= until <= 2 or seed != 17
          or (purpose == 'synthetic' and device.type != 'cpu')):
        raise ValueError('Invalid pilot or synthetic training scope')
    if (sorted(split.train + split.validation) != list(range(len(images))) or not split.train
            or not split.validation or len(images) != len(labels)):
        raise ValueError('Invalid train-only partition')
    identity = run_identity(seed, mobile_config(purpose), source_sha, split.sha256)
    identity.update({'input_sha256': input_sha, 'runtime_sha256': runtime_sha, 'approval_sha256': approval_sha,
                     'purpose': purpose})
    sample_digest = hashlib.sha256()
    for values in (images, labels):
        sample_digest.update(f'{values.dtype}:{values.shape}'.encode('ascii'))
        sample_digest.update(memoryview(np.ascontiguousarray(values)).cast('B'))
    sample_sha = sample_digest.hexdigest()
    last = output / 'last.ckpt'
    if last.exists() != (resume_sha is not None):
        raise ValueError('Use a fresh run directory or a hash-verified checkpoint')
    seed_run(seed, device)
    model = CifarMobileNetV2().to(device)
    optimizer = make_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: (1 + math.cos(math.pi * e / 30)) / 2)
    scaler = torch.amp.GradScaler(device.type, enabled=False)
    stats = channel_stats(images, split)
    start, history, best_acc, best_epoch, best_weights = 0, [], -1.0, None, None
    if resume_sha is not None:
        state = load_checkpoint(verified(last, resume_sha), identity)
        if (state['stats'] != stats or state['samples_sha256'] != sample_sha or not 0 < state['next_epoch'] < until
                or [row['epoch'] for row in state['history']] != list(range(state['next_epoch']))
                or any(row['seed'] != seed for row in state['history'])):
            raise ValueError('Invalid recovery normalization or epoch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        restore_rng(state['rng'], device)
        start, history = state['next_epoch'], state['history']
        best_acc, best_epoch, best_weights = state['best_accuracy'], state['best_epoch'], state['best_model']

    def snapshot():
        return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    for epoch in range(start, until):
        if purpose == 'full-training':
            print(f'Full MobileNet seed {seed}: epoch {epoch + 1}/{until}', flush=True)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        began = time.perf_counter()
        model.train()
        order = epoch_ids(split.train, seed, epoch)
        lr = optimizer.param_groups[0]['lr']
        loss_sum, correct = 0.0, 0
        for offset in range(0, len(order), config.physical_batch):
            group = order[offset:offset + config.physical_batch]
            pixels = np.stack([augmented_image(images[i], seed, epoch, int(i)) for i in group])
            y = torch.as_tensor(labels[group], dtype=torch.long, device=device)
            loss, matches = update_group(model, optimizer, scaler, normalized(pixels, stats, device), y,
                                          config.physical_batch, amp=False, count_correct=True)
            loss_sum += loss
            correct += matches
            check_memory(device)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - began
        acc, val_loss = evaluate(model, images, labels, split.validation, stats, device,
                                 config.physical_batch, include_loss=True)
        validation_seconds = time.perf_counter() - began - train_seconds
        if acc > best_acc:
            best_acc, best_epoch, best_weights = acc, epoch, snapshot()
        scheduler.step()
        history.append({'epoch': epoch, 'seed': seed, 'lr': lr, 'train_loss': loss_sum / len(order),
                        'train_accuracy': correct / len(order), 'validation_accuracy': acc,
                        'validation_loss': val_loss, 'order_sha256': digest(order.tolist()),
                        'training_seconds': train_seconds, 'validation_seconds': validation_seconds})
        state = dict(identity=identity, config=asdict(config), stats=stats, next_epoch=epoch + 1,
                     samples_sha256=sample_sha,
                     history=history, best_epoch=best_epoch, best_accuracy=best_acc, best_model=best_weights,
                     model=snapshot(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     rng=capture_rng(device))
        started = time.perf_counter()
        write_run_artifacts(output, state)
        write_json(output / 'checkpoint-io.json', {'epoch': epoch, 'seconds': time.perf_counter() - started,
                                                   'bytes': last.stat().st_size, 'sha256': file_digest(last)})
    return state


def development_views(model: torch.nn.Module, images: np.ndarray, labels: np.ndarray, split: TrainingSplit,
                      stats: tuple, device: str) -> tuple:
    ids = np.asarray(split.validation, dtype=np.int64)
    shape = labels[ids]
    partition = development_split(ids, shape)
    assignments = source_assignments(split.validation)
    noisy_images = np.stack([source_image(images[i], int(i), assignments[i]) for i in ids])
    clean_images = images[ids]
    if torch.device(device).type == 'cuda':
        create_view_cache(model, clean_images[:128], ids[:128], stats, device=device)
        torch.cuda.synchronize(device)
    began = time.perf_counter()
    clean = create_view_cache(model, clean_images, ids, stats, device=device)
    noisy = create_view_cache(model, noisy_images, ids, stats, device=device)
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)
        check_memory(torch.device(device))
    return ids, clean, noisy, shape, partition, time.perf_counter() - began


def development_bench(model: torch.nn.Module, images: np.ndarray, labels: np.ndarray, split: TrainingSplit,
                      stats: tuple, device: str) -> dict:
    ids, clean, noisy, shape, partition, seconds = development_views(model, images, labels, split, stats, device)
    result = {'forward_wall_seconds': seconds, 'split_sha256': partition.sha256,
              'forwards': clean.actual_forwards + noisy.actual_forwards,
              'warmup_forwards': 640 if torch.device(device).type == 'cuda' else 0, 'fits': {}}
    for reduced in (False, True):
        name = 'entropy_only' if reduced else 'full'
        started = time.perf_counter()
        try:
            report = fit_predictor(ids, clean.probabilities, noisy.probabilities, shape,
                                   partition, entropy_only=reduced)
            result['fits'][name] = {'fit_seconds': time.perf_counter() - started,
                                    'support': report.support, 'candidate_nll': report.candidate_nll,
                                    'event_brier': report.event_brier, 'reliability': report.reliability}
        except ValueError as exc:
            result['fits'][name] = {'fit_seconds': time.perf_counter() - started, 'gate_failure': str(exc)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('approval', 'bundle', 'output', 'resnet-start'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--approval-sha', required=True)
    parser.add_argument('--until', type=int, choices=(1, 2), required=True)
    parser.add_argument('--resume-sha')
    parser.add_argument('--mode', choices=('start', 'resume', 'reference'), default='start')
    parser.add_argument('--expected-runtime')
    args = parser.parse_args()
    validate_stage(args.mode, args.until, args.resume_sha, args.expected_runtime)
    approval = read_json(args.approval, args.approval_sha)
    if (approval.get('version') != VERSION or approval.get('scope') != 'v2-kaggle-train-only-pilot'
            or not approval.get('approval_reference') or args.until > approval.get('max_epochs', 0)
            or os.environ.get('AIE332_SOURCE_SHA') != approval.get('source_sha')
            or os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8'):
        raise ValueError('Missing scoped pilot approval or pinned source environment')
    if args.mode != 'resume' and args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Start and uninterrupted reference require a fresh output directory')
    if not torch.cuda.is_available():
        raise ValueError('A verified Kaggle GPU is required for the measured pilot')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    hardware = runtime()
    if runtime_profile_sha256(hardware) != approval.get('runtime_profile_sha256'):
        raise ValueError('Unexpected Kaggle accelerator/runtime profile')
    profile = numerical_profile(hardware)
    runtime_sha = runtime_profile_sha256(profile)
    if args.expected_runtime is not None and runtime_sha != args.expected_runtime:
        raise ValueError('Fresh session numerical runtime differs from start')
    images, labels, split = load_pilot_inputs(args.bundle, approval['train_manifest_sha256'])
    if split.sha256 != approval.get('training_split_sha256'):
        raise ValueError('Unexpected training-only split')
    resnet = load_checkpoint(verified(args.resnet_start, approval['resnet_checkpoint_sha256']),
                             approval['resnet_identity'])
    if (resnet['identity']['split_sha256'] != split.sha256 or resnet['identity']['seed'] != 17
            or resnet.get('epoch') != 28 or resnet.get('accuracy') != .9058):
        raise ValueError('Expected the verified V1 seed-17 best checkpoint')
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    state = fit_mobile(images, labels, split, args.output, seed=17, source_sha=approval['source_sha'],
                       input_sha=approval['train_manifest_sha256'], runtime_sha=runtime_sha,
                       until=args.until, device=torch.device('cuda:0'), purpose='pilot',
                       approval_sha=args.approval_sha, resume_sha=args.resume_sha)
    benchmarks = {}
    if args.mode == 'resume':
        mobile = CifarMobileNetV2().cuda()
        mobile.load_state_dict(state['best_model'])
        benchmarks['mobilenetv2-05'] = development_bench(mobile, images, labels, split, state['stats'], 'cuda:0')
        del mobile
        reference = CifarResNet20().cuda()
        reference.load_state_dict(resnet['model'])
        benchmarks['resnet20'] = development_bench(reference, images, labels, split, state['stats'], 'cuda:0')
    check_memory(torch.device('cuda:0'))
    shard = shard_bench(args.output)
    import resource  # Kaggle is Linux. ru_maxrss is reported in KiB.

    write_json(args.output / 'v2-pilot.json', {'version': VERSION, 'purpose': 'pilot only',
               'mode': args.mode, 'new_epochs': 2 if args.mode == 'reference' else 1,
               'runtime': profile, 'runtime_sha256': runtime_sha, 'identity': state['identity'],
               'epochs': state['history'], 'dev': benchmarks, 'synthetic_shard': shard,
               'best_sha256': file_digest(args.output / 'best.ckpt'),
               'epochs_sha256': file_digest(args.output / 'epochs.jsonl'),
               'last_sha256': file_digest(args.output / 'last.ckpt'), 'wall_seconds': time.perf_counter() - started,
               'root_free_bytes': shutil.disk_usage(args.output).free,
               'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               'max_allocated_bytes': torch.cuda.max_memory_allocated(),
               'max_reserved_bytes': torch.cuda.max_memory_reserved()})


if __name__ == '__main__':
    main()
