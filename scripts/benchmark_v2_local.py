"""Measure the frozen V2 pipeline using generated inputs in a separate local runtime."""

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import resource
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

import aie332
from aie332.checkpoints import load_checkpoint
from aie332.inference import create_view_cache
from aie332.model import CifarResNet20
from aie332.preflight import runtime_profile_sha256
from aie332.provenance import digest, file_digest
from aie332.study import verified, write_json
from aie332.v2.analysis import condition_counts, score_chunk
from aie332.v2.design import ARCHITECTURES, CHUNK, SEEDS, TEST_SIZE
from aie332.v2.model import CifarMobileNetV2
from aie332.v2.pilot_checks import numerical_profile, shard_bench
from aie332.v2.policies import replay_chunk
from aie332.v2.shards import ShardKey, ShardSpec, verify_shard, write_shard
from aie332.v2.workflow import frozen_predictors

REGISTRATION = Path('docs/v2/evidence/task15/phase-a.json')
SOURCE_RECEIPT = Path('docs/v2/evidence/task14/summary.json')
SYNTHETIC_SEED = 20261207
BATCH = 128
FIELDS = ('temperature.gpu', 'memory.total', 'memory.used', 'memory.free', 'power.draw',
          'utilization.gpu', 'clocks.current.sm')


def smi(*fields):
    executable = shutil.which('nvidia-smi') or '/usr/lib/wsl/lib/nvidia-smi'
    reply = subprocess.check_output([executable, '-i', '0', f'--query-gpu={",".join(fields)}',
                                     '--format=csv,noheader,nounits'], text=True, timeout=6)
    return next(csv.reader(io.StringIO(reply), skipinitialspace=True))


def read_telemetry():
    return dict(zip(FIELDS, (float(value) if value not in ('[N/A]', 'N/A', '[Not Supported]') else None
                             for value in smi(*FIELDS)), strict=True)) | {'time': time.time()}


def guard(sample):
    temperature, free_vram = sample['temperature.gpu'], sample['memory.free']
    if temperature is None or free_vram is None or temperature >= 80 or free_vram < 512:
        raise RuntimeError(f'Synthetic GPU safety stop: {temperature} C, {free_vram} MiB free VRAM')


class Telemetry:
    def __init__(self, paced):
        self.samples = []
        self.failure = None
        self.paced = paced
        self.cooling_seconds = 0.
        self.done = threading.Event()
        self.task = threading.Thread(target=self.poll, daemon=True)

    def poll(self):
        while not self.done.is_set():
            try:
                sample = read_telemetry()
                self.samples.append(sample)
                guard(sample)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                self.failure = error
                return
            self.done.wait(2)

    def __enter__(self):
        sample = read_telemetry()
        guard(sample)
        self.samples.append(sample)
        self.task.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.task.join()

    def before_batch(self):
        if self.failure:
            raise self.failure
        if not self.paced or self.samples[-1]['temperature.gpu'] < 70:
            return
        started = time.monotonic()
        while self.samples[-1]['temperature.gpu'] > 60:
            if self.failure:
                raise self.failure
            if time.monotonic() - started > 120:
                raise RuntimeError('GPU failed to cool below 60 C within two minutes')
            time.sleep(1)
        self.cooling_seconds += time.monotonic() - started


def local_profile(output):
    if platform.system() != 'Linux' or not torch.cuda.is_available():
        raise RuntimeError('Use the isolated CUDA-enabled Linux/WSL2 environment')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise RuntimeError('Set the registered CUDA workspace configuration before importing PyTorch')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    free, total = torch.cuda.mem_get_info(0)
    disk = shutil.disk_usage(output)
    gpu_name, driver, smi_total = smi('name', 'driver_version', 'memory.total')
    return numerical_profile({'python': platform.python_version(), 'numpy': np.__version__,
        'torch': str(torch.__version__), 'torch_cuda_build': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(), 'gpu': torch.cuda.get_device_name(0),
        'visible_gpus': torch.cuda.device_count(), 'vram_free_bytes': free, 'vram_total_bytes': total,
        'nvidia_smi': f'{gpu_name}, {driver}, {smi_total} MiB',
        'working_disk_total_bytes': disk.total, 'working_disk_free_bytes': disk.free,
        'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'], 'amp': False,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic, 'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cudnn_tf32': torch.backends.cudnn.allow_tf32, 'matmul_tf32': torch.backends.cuda.matmul.allow_tf32})


def sha_array(array):
    return hashlib.sha256(array.tobytes(order='C')).hexdigest()


def repeat_cache(model, images, ids, stats, monitor):
    # Keep batch sizes and view ordering identical to the registered worker.
    values = np.empty((len(ids), 5, 10), dtype=np.float32)
    actual = 0
    started = time.perf_counter()
    for begin in range(0, len(ids), BATCH):
        monitor.before_batch()
        end = begin + BATCH
        result = create_view_cache(model, images[begin:end], ids[begin:end], stats, device='cuda:0', batch_size=BATCH)
        values[begin:end] = result.probabilities
        actual += result.actual_forwards
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if actual != 5 * len(ids) or not np.isfinite(values).all():
        raise RuntimeError('Incorrect synthetic cached forward accounting')
    return values, elapsed


def compare_to_cpu(gpu, cpu, ids, full, reduced):
    gpu, cpu = gpu[:CHUNK], cpu[:CHUNK]
    left, right = (replay_chunk(p, ids[:CHUNK], full, reduced) for p in (gpu, cpu))
    delta = np.abs(gpu.astype(np.float64) - cpu)
    return {'max_probability_delta': float(delta.max()), 'mean_probability_delta': float(delta.mean()),
            'different_view_argmax': int(np.count_nonzero(gpu.argmax(-1) != cpu.argmax(-1))),
            'view_predictions_compared': int(gpu.shape[0] * gpu.shape[1]),
            'policy_mask_differences': {key: int(np.count_nonzero(value != right.selections[key]))
                                        for key, value in left.selections.items()},
            'policy_prediction_differences': {key: int(np.count_nonzero(value != right.predictions[key]))
                                              for key, value in left.predictions.items()}}


def check_model(architecture, seed, entry, fixtures, local_models, images, ids, seconds_per_architecture, paced):
    cls = CifarResNet20 if architecture == 'resnet20' else CifarMobileNetV2
    name = f'{architecture}-{seed}'
    path = local_models / f'{name}.ckpt'
    weights = load_checkpoint(verified(path, entry['checkpoint_sha256']), entry['checkpoint_identity'])['model']
    full, reduced = frozen_predictors(local_models / f'{name}.json', entry)
    model = cls().eval()
    model.load_state_dict(weights)
    stats = entry['normalization']
    cpu = create_view_cache(model, images[:BATCH], ids[:BATCH], stats, batch_size=BATCH).probabilities
    model.cuda().eval()
    bn = {key: value.clone() for key, value in model.named_buffers()}
    with Telemetry(paced) as monitor:
        repeat_cache(model, images[:BATCH], ids[:BATCH], stats, monitor)
        warm_cooling = monitor.cooling_seconds
        torch.cuda.reset_peak_memory_stats()
        caches, elapsed = [], []
        started = time.monotonic()
        while len(caches) < 2 or time.monotonic() - started < seconds_per_architecture:
            cache, duration = repeat_cache(model, images, ids, stats, monitor)
            caches.append(sha_array(cache))
            elapsed.append(duration)
        if monitor.failure:
            raise monitor.failure
    if len(set(caches)) != 1 or any(not torch.equal(value, bn[key]) for key, value in model.named_buffers()):
        raise RuntimeError('Same-environment cache or frozen BatchNorm check failed')
    with tempfile.TemporaryDirectory(dir=fixtures) as directory:
        spec = ShardSpec(ShardKey(architecture, seed, 'glass_blur-1'), digest('task15 synthetic local qualification'),
                         sha_array(images), digest(ids.tolist()), entry['checkpoint_sha256'], entry['predictor_sha256'])
        begin = time.perf_counter()
        seal = write_shard(Path(directory), spec, ids, cache, full, reduced)
        written = time.perf_counter() - begin
        begin = time.perf_counter()
        verify_shard(Path(directory), spec, seal, full, reduced)
        replayed = time.perf_counter() - begin
    synthetic_labels = (ids % 10).astype(np.int64)
    begin = time.perf_counter()
    rows = [score_chunk(ids[i:i + CHUNK], cache[i:i + CHUNK], synthetic_labels[i:i + CHUNK], full, reduced)
            for i in range(0, TEST_SIZE, CHUNK)]
    if condition_counts(rows)['images'] != TEST_SIZE:
        raise RuntimeError('Incomplete synthetic scoring census')
    scored = time.perf_counter() - begin
    samples = monitor.samples
    rates = 5 * TEST_SIZE / np.array(elapsed)
    return {'checkpoint_sha256': entry['checkpoint_sha256'], 'predictor_sha256': entry['predictor_sha256'],
            'identical_gpu_repeats': len(caches), 'cache_sha256': caches[0], 'frozen_batchnorm': True,
            'actual_image_view_forwards': len(elapsed) * TEST_SIZE * 5 + 5 * BATCH,
            'timed_cooling_seconds': monitor.cooling_seconds - warm_cooling,
            'timed_seconds': elapsed, 'forwards_per_second': rates.tolist(), 'seal_write_seconds': written,
            'seal_replay_seconds': replayed, 'synthetic_scoring_seconds': scored, 'synthetic_seal_sha256': seal,
            'gpu_allocated_peak_bytes': torch.cuda.max_memory_allocated(),
            'gpu_reserved_peak_bytes': torch.cuda.max_memory_reserved(),
            'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'telemetry_samples': len(samples), 'temperature_peak_c': max(r['temperature.gpu'] for r in samples),
            'temperature_start_c': samples[0]['temperature.gpu'], 'temperature_end_c': samples[-1]['temperature.gpu'],
            'host_vram_used_peak_mib': max(r['memory.used'] for r in samples),
            'host_vram_free_min_mib': min(r['memory.free'] for r in samples),
            'gpu_utilization_peak_pct': max((r['utilization.gpu'] for r in samples if r['utilization.gpu'] is not None), default=None),
            'average_power_w': float(np.mean([r['power.draw'] for r in samples if r['power.draw'] is not None]))
                              if any(r['power.draw'] is not None for r in samples) else None,
            'against_local_cpu': compare_to_cpu(cache, cpu, ids, full, reduced)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--models', required=True, type=Path, help='Directory with only the frozen checkpoints and predictor files')
    cli.add_argument('--output', required=True, type=Path)
    cli.add_argument('--soak-seconds', type=int, default=150)
    cli.add_argument('--paced', action='store_true', help='Pause GPU work at 70 C until it cools to 60 C')
    args = cli.parse_args()
    if not 30 <= args.soak_seconds <= 180:
        raise ValueError('Bound the synthetic soak to 30–180 seconds per architecture')
    args.output.mkdir()
    phase = json.loads(REGISTRATION.read_bytes())
    lock = phase['lock']
    source = json.loads(SOURCE_RECEIPT.read_bytes())
    if source['cloud_settings']['source_sha'] != lock['source_sha']:
        raise ValueError('Synthetic benchmark source receipt differs from the registered source')
    source_root = Path(aie332.__file__).resolve().parents[2]
    for name, checksum in source['receipt']['code'].items():
        verified(source_root / name, checksum)
    profile = local_profile(args.output)
    replay = shard_bench(args.output)
    rng = np.random.Generator(np.random.PCG64(SYNTHETIC_SEED))
    images = rng.integers(0, 256, size=(TEST_SIZE, 32, 32, 3), dtype=np.uint8)
    ids = np.arange(TEST_SIZE, dtype=np.int64)
    results = {}
    runtime = {'profile': profile, 'profile_sha256': runtime_profile_sha256(profile), 'replay': replay,
               'approved_profile_sha256': lock['runtime_profile_sha256'],
               'approved_replay_sha256': lock['replay_array_sha256'], 'system': platform.platform(),
               'compute_capability': torch.cuda.get_device_capability(0),
               'packages': sorted((d.metadata['Name'], d.version) for d in importlib.metadata.distributions()),
               'fixture_sha256': sha_array(images), 'harness_sha256': file_digest(Path(__file__)),
               'registration_evidence_sha256': file_digest(REGISTRATION), 'source_sha': lock['source_sha'],
               'scope': 'synthetic-local-qualification', 'soak_seconds_per_architecture': args.soak_seconds,
               'paced_cooling': args.paced}
    write_json(args.output / 'runtime.json', runtime)
    for arch in ARCHITECTURES:
        for seed in SEEDS:
            name = f'{arch}-{seed}'
            row = check_model(arch, seed, lock['models'][name], args.output, args.models, images, ids,
                              args.soak_seconds if seed == 17 else 0, args.paced)
            results[name] = row
            print(f'{name}: {len(row["timed_seconds"])} identical caches, {row["temperature_peak_c"]:.0f} C peak', flush=True)
            write_json(args.output / f'{name}.json', row)
    duration = {}
    for arch in ARCHITECTURES:
        rows = [results[f'{arch}-{s}'] for s in SEEDS]
        rates = [rate for row in rows for rate in row['forwards_per_second']]
        sustained = 5 * TEST_SIZE * rows[0]['identical_gpu_repeats'] / sum(rows[0]['timed_seconds'])
        projected_rate = min(sustained, float(np.quantile(rates, .25)))
        writes = [row['seal_write_seconds'] for row in rows]
        verifies = [row['seal_replay_seconds'] for row in rows]
        scores = [row['synthetic_scoring_seconds'] for row in rows]
        duration[arch] = {'median_forwards_per_second': float(np.median(rates)),
                          'slow_quartile_forwards_per_second': float(np.quantile(rates, .25)),
                          'sustained_seed17_forwards_per_second': sustained,
                          'projection_forwards_per_second': projected_rate,
                          'projected_inference_and_write_minutes': float((8_100_000 / projected_rate
                                                                          + 225 * np.median(writes)) / 60),
                          'projected_one_seal_replay_minutes': float(225 * np.median(verifies) / 60),
                          'projected_scoring_minutes': float(225 * np.median(scores) / 60)}
    write_json(args.output / 'summary.json', {'runtime': runtime, 'models': results, 'projection': duration})


if __name__ == '__main__':
    main()
