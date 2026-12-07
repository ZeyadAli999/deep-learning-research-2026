"""Verify the private V2 seal matrix and run the unchanged scoring entry point."""

import argparse
import hashlib
import io
import json
import os
import platform
import shutil
import tarfile
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from aie332.data import check_label_alignment, read_verified_batch
from aie332.provenance import digest, file_digest
from aie332.study import read_json, verified, write_json
from aie332.v2.design import ARCHITECTURES, SEEDS, VERSION
from aie332.v2.shards import official_specs, verify_matrix
from aie332.v2.workflow import frozen_predictors

MATRIX = 'aie332-t15-v2-seals'
LABELS = 'aie332-t15-v2-steward-labels'
TORONTO_SHA = '6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce'
TORONTO_TEST_SHA = 'f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831'


def matrix(work, owner):
    from stage_v2_evaluation import dataset_metadata

    lock_path = work / 'pixels' / 'task15-lock.json'
    lock_sha = file_digest(lock_path)
    specs, lock = official_specs(lock_path, lock_sha)
    shards = work / 'verified-shards'
    seals, segments = {}, {}
    for path in sorted((work / 'segment-receipts').glob('*.json')):
        row = json.loads(path.read_bytes())
        if row['lock_sha256'] != lock_sha or set(row['seals']) & set(seals):
            raise ValueError('Segment differs from the frozen lock or duplicates a completed condition')
        seals.update(row['seals'])
        segments[row['launch']['reference']] = {
            'bundle_sha256': row['bundle_sha256'], 'bundle_bytes': row['bundle_bytes'],
            'sealed_conditions': len(row['seals']), 'actual_forwards': row['actual_forwards'],
            'seconds': row['seconds'], 'status': row['status'], 'submitted_at': row['launch']['submitted_at'],
            'peak_reserved_bytes': row['peak_reserved_bytes'], 'peak_allocated_bytes': row['peak_allocated_bytes'],
            'scratch_free_bytes': row['scratch_free_bytes'], 'runtime': row['runtime']}
    if (set(seals) != {key.name for key in specs} or len(set(seals.values())) != len(specs)
            or {p.name for p in shards.glob('*.npz')} != set(seals)):
        raise ValueError('Refusing to stage an incomplete or ambiguous prediction matrix')
    target = work / 'matrix-upload'
    target.mkdir()
    bundle = target / 'task15-sealed-shards.zip'
    with ZipFile(bundle, 'x', compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for name, seal in sorted(seals.items()):
            archive.write(verified(shards / name, seal), name)
    shutil.copyfile(lock_path, target / lock_path.name)
    for name, entry in lock['models'].items():
        path = work / 'models' / f'{name}.json'
        shutil.copyfile(verified(path, entry['predictor_file_sha256']), target / path.name)
    write_json(target / 'task15-matrix.json', {
        'version': VERSION, 'lock_sha256': lock_sha, 'bundle_sha256': file_digest(bundle),
        'seals': seals, 'seals_sha256': digest(seals), 'segments': segments,
        'planned_forwards': len(specs) * 7200 * 5,
        'actual_forwards': sum(row['actual_forwards'] for row in segments.values())})
    dataset_metadata(target, owner, MATRIX)


def verify_only(args):
    import torch

    from aie332.v2.pilot_checks import numerical_profile, shard_bench

    start = time.monotonic()
    specs, lock = official_specs(args.lock, args.lock_sha)
    record = read_json(args.matrix, args.matrix_sha)
    names = {key.name for key in specs}
    if (record['lock_sha256'] != args.lock_sha or set(record['seals']) != names
            or digest(record['seals']) != record['seals_sha256'] or lock['source_sha'] != os.environ['AIE332_SOURCE_SHA']):
        raise ValueError('Independent replay received the wrong source or seal matrix')
    torch.set_num_threads(1)
    profile = numerical_profile({'system': platform.system(), 'python': platform.python_version(),
                                 'numpy': np.__version__, 'torch': str(torch.__version__)})
    if torch.cuda.is_available() or digest(profile) != lock['steward_runtime_sha256']:
        raise ValueError('Independent replay requires the qualified Linux CPU steward profile')
    replay = shard_bench(args.output)
    if replay['array_digest'] != lock['replay_array_sha256']:
        raise ValueError('Independent replay fails the frozen synthetic digest')
    predictors = {(a, s): frozen_predictors(args.predictors / f'{a}-{s}.json', lock['models'][f'{a}-{s}'])
                  for a in ARCHITECTURES for s in SEEDS}
    ids = verify_matrix(args.shards, specs, {key: record['seals'][key.name] for key in specs}, predictors)
    if len(ids) != 7200 or digest(ids.tolist()) != lock['ids_sha256']:
        raise ValueError('Replay returned an invalid official ID order')
    write_json(args.output / 'task15-verified-matrix.json', {
        'version': VERSION, 'scope': 'v2-independent-unlabeled-replay', 'lock_sha256': args.lock_sha,
        'matrix_sha256': args.matrix_sha, 'seals_sha256': record['seals_sha256'],
        'ids_sha256': lock['ids_sha256'], 'conditions_verified': len(specs),
        'forwards_verified': 7200 * 5 * len(specs), 'profile_sha256': digest(profile),
        'replay_sha256': replay['array_digest'], 'seconds': time.monotonic() - start})


def labels(work, owner, receipt_sha):
    from stage_v2_evaluation import ARCHIVE_SHA, dataset_metadata

    staged = work / 'matrix-upload'
    receipt = read_json(work / 'out-aie332-t15-seal-verifier' / 'task15-verified-matrix.json', receipt_sha)
    lock_sha = file_digest(staged / 'task15-lock.json')
    specs, lock = official_specs(staged / 'task15-lock.json', lock_sha)
    manifest = staged / 'task15-matrix.json'
    record = json.loads(manifest.read_bytes())
    if (receipt['scope'] != 'v2-independent-unlabeled-replay' or receipt['version'] != VERSION
            or receipt['matrix_sha256'] != file_digest(manifest) or receipt['lock_sha256'] != lock_sha
            or receipt['conditions_verified'] != 450 or len(specs) != 450
            or receipt['forwards_verified'] != 16_200_000 or receipt['seals_sha256'] != record['seals_sha256']
            or receipt['ids_sha256'] != lock['ids_sha256'] or receipt['profile_sha256'] != lock['steward_runtime_sha256']
            or receipt['replay_sha256'] != lock['replay_array_sha256']):
        raise ValueError('Do not open official labels before successful independent replay of all 450 seals')
    ids = np.load(verified(work / 'pixels' / 'ids.npy', lock['ids_file_sha256']), allow_pickle=False)
    toronto = verified(work.parent / 'task05-pilot' / 'cifar-10-python.tar.gz', TORONTO_SHA)
    corrupted = verified(work.parent / 'task07-evaluation' / 'CIFAR-10-C.tar', ARCHIVE_SHA)
    with TemporaryDirectory(dir=work) as root:
        batch = Path(root) / 'test-batch'
        with tarfile.open(toronto, 'r:gz') as archive:
            member = archive.getmember('cifar-10-batches-py/test_batch')
            if not member.isfile() or not 30_000_000 < member.size < 32_000_000:
                raise ValueError('Unexpected canonical Toronto test batch')
            with archive.extractfile(member) as src, batch.open('xb') as dest:
                shutil.copyfileobj(src, dest)
        original = read_verified_batch(batch, sha256=TORONTO_TEST_SHA)[1]
        with tarfile.open(corrupted, 'r:') as archive:
            member = archive.getmember('CIFAR-10-C/labels.npy')
            if not member.isfile() or not 0 < member.size < 500_000:
                raise ValueError('Unexpected canonical CIFAR-10-C label member')
            with archive.extractfile(member) as src:
                released_bytes = src.read()
        released = np.load(io.BytesIO(released_bytes), allow_pickle=False)
        check_label_alignment(released, original)
        target = work / 'labels-upload'
        target.mkdir()
        label_path = target / 'task15-steward-labels.npz'
        with label_path.open('xb') as f:
            np.savez(f, ids=ids, labels=original[ids].astype(np.int64))
    write_json(target / 'task15-scoring-approval.json', {
        'version': VERSION, 'scope': 'v2-locked-scoring',
        'approval_reference': 'TASK 15 Phase C explicit scoring authorization after the complete independent seal replay',
        'eval_lock_sha256': lock_sha, 'steward_runtime_sha256': lock['steward_runtime_sha256'],
        'seals': record['seals'], 'labels_sha256': file_digest(label_path), 'matrix_replay_sha256': receipt_sha,
        'canonical_label_member_sha256': hashlib.sha256(released_bytes).hexdigest(),
        'original_test_batch_sha256': TORONTO_TEST_SHA, 'aligned_severity_blocks': 5})
    dataset_metadata(target, owner, LABELS)


def jobs(work, owner, score):
    from stage_v2_evaluation import SOURCE, WHEELS, notebook

    root = work / 'matrix-upload'
    lock_sha = file_digest(root / 'task15-lock.json')
    _, lock = official_specs(root / 'task15-lock.json', lock_sha)
    if file_digest(Path(__file__)) != lock['steward_runner_sha256']:
        raise ValueError('Steward orchestration changed after the lock was frozen')
    matrix_path = root / 'task15-matrix.json'
    matrix_sha = file_digest(matrix_path)
    record = json.loads(matrix_path.read_bytes())
    output_path = '/kaggle/working'
    body = f"""    env['CUDA_VISIBLE_DEVICES'] = '-1'
    lock = verified('task15-lock.json', {lock_sha!r})
    manifest = verified('task15-matrix.json', {matrix_sha!r})
    shards = root / 'verified-shards'
    shards.mkdir()
    sealed = json.loads(manifest.read_bytes())['seals']
    if len(sealed) != 450 or any(Path(name).name != name for name in sealed):
        raise ValueError('Unexpected prediction manifest')
    try:
        packed = verified('task15-sealed-shards.zip', {record['bundle_sha256']!r})
    except ValueError:
        for name, expected in sealed.items():
            shutil.copyfile(verified(name, expected), shards / name)
    else:
        with zipfile.ZipFile(packed) as archive:
            if sorted(archive.namelist()) != sorted(sealed):
                raise ValueError('Unexpected prediction archive')
            for name in sealed:
                with archive.open(name) as src, (shards / name).open('xb') as dst:
                    shutil.copyfileobj(src, dst, 2**20)
    predictors = root / 'frozen-predictors'
    predictors.mkdir()
    for name, expected in {dict((k, v['predictor_file_sha256']) for k, v in lock['models'].items())!r}.items():
        shutil.copyfile(verified(name + '.json', expected), predictors / (name + '.json'))
    common = ['--lock', str(lock), '--lock-sha', {lock_sha!r}]
    inputs = ['--predictors', str(predictors), '--shards', str(shards), '--output', {output_path!r}]
"""
    mounts = [SOURCE, WHEELS, MATRIX]
    if score:
        approval_path = work / 'labels-upload' / 'task15-scoring-approval.json'
        approval_sha = file_digest(approval_path)
        label_sha = json.loads(approval_path.read_bytes())['labels_sha256']
        body += f"""    approval = verified('task15-scoring-approval.json', {approval_sha!r})
    label_mount = approval.parent / 'task15-steward-labels.npz'
    # Pass the private path without opening or hashing it. The worker verifies all seals first.
    subprocess.run([sys.executable, '-m', 'aie332.v2.workflow', *common, 'steward-score', *inputs,
                    '--approval', str(approval), '--approval-sha', {approval_sha!r},
                    '--labels', str(label_mount)], env=env, check=True)
    for name in ('inference-summary.json', 'descriptive-summary.json', 'chunk-counts.jsonl'):
        if not (Path({output_path!r}) / name).is_file():
            raise ValueError('Scoring output is incomplete')
    (Path({output_path!r}) / 'task15-score-receipt.json').write_text(json.dumps({{
        'approval_sha256': {approval_sha!r}, 'label_sha256': {label_sha!r}, 'lock_sha256': {lock_sha!r},
        'outputs': {{n: sha(Path({output_path!r}) / n) for n in
                    ('inference-summary.json', 'descriptive-summary.json', 'chunk-counts.jsonl')}}
    }}, sort_keys=True))"""
        mounts.append(LABELS)
    else:
        source = Path(__file__).read_text(encoding='utf-8')
        body += f"""    subprocess.run([sys.executable, '-c', {source!r}, 'verify', *common, *inputs,
                    '--matrix', str(manifest), '--matrix-sha', {matrix_sha!r}], env=env, check=True)"""
    slug = 'aie332-t15-locked-steward' if score else 'aie332-t15-seal-verifier'
    notebook(work, owner, slug, mounts, body, gpu=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    for stage in ('matrix', 'labels', 'verify-job', 'score-job'):
        command = commands.add_parser(stage)
        command.add_argument('--work', type=Path, required=True)
        command.add_argument('--owner', required=True)
        if stage == 'labels':
            command.add_argument('--receipt-sha', required=True)
    verify = commands.add_parser('verify')
    for name in ('lock', 'predictors', 'shards', 'output', 'matrix'):
        verify.add_argument(f'--{name}', type=Path, required=True)
    for name in ('lock-sha', 'matrix-sha'):
        verify.add_argument(f'--{name}', required=True)
    args = parser.parse_args()
    if args.stage == 'matrix':
        matrix(args.work, args.owner)
    elif args.stage == 'labels':
        labels(args.work, args.owner, args.receipt_sha)
    elif args.stage == 'verify':
        verify_only(args)
    else:
        jobs(args.work, args.owner, args.stage == 'score-job')


if __name__ == '__main__':
    main()
