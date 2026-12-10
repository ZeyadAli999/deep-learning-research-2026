"""Stage private Task 15 inference inputs and pin Kaggle notebook code."""

import argparse
import csv
import hashlib
import heapq
import io
import json
import shutil
import tarfile
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from aie332.data import corruption_rows, read_duplicate_metadata
from aie332.provenance import digest, file_digest
from aie332.study import read_json, verified, write_json
from aie332.v2.design import ARCHITECTURES, BLOBS, BUDGETS, CHUNK, CONDITIONS, SEEDS, TEST_SIZE, V1_IDS_SHA, V2_IDS_SHA, VERSION, official_id_manifest
from aie332.v2.shards import official_specs
from aie332.v2.workflow import frozen_predictors
from stage_v2_full import dataset_metadata
from stage_v2_pilot import save

SOURCE = 'aie332-t14-v2-source'
WHEELS = 'aie332-t13-v2-source'
MODELS = 'aie332-t15-v2-models'
PIXELS = 'aie332-t15-v2-pixels'
ARCHIVE_SHA = 'c72763e101c723b7c507b96205f7e938912a5d587376173b825850cf3cb876a7'
ARCHIVE_MD5 = '56bf5dcef84df0e2308c6dcbcbbd8499'
TASK14 = Path('docs/v2/evidence/task14')
V1 = Path('paper/results/task06/summary.json')
RUNNER = Path('scripts/run_v2_segment.py')
STEWARD = Path('scripts/steward_v2_evaluation.py')


def notebook(work, owner, slug, mounts, body, *, gpu=False):
    receipt = json.loads((TASK14 / 'summary.json').read_bytes())['receipt']
    anchor = next(iter(receipt['approvals'].items()))
    cell = f'''from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, tempfile, time, zipfile
def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()
def verified(name, expected):
    matches = [p for p in Path('/kaggle/input').rglob(name) if p.is_file() and sha(p) == expected]
    if len(matches) != 1:
        raise ValueError('Missing or ambiguous approved input: ' + name)
    return matches[0]
source = verified(*{anchor!r}).parent
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    bundle = source / 'task14-source.zip'
    code = {receipt['code']!r}
    if bundle.is_file():
        if sha(bundle) != {receipt['source']!r}:
            raise ValueError('Source archive hash mismatch')
        with zipfile.ZipFile(bundle) as archive:
            contents = {{name: archive.read(name) for name in code}}
    else:
        contents = {{name: (source / 'task14-source' / name).read_bytes() for name in code}}
    for name, data in contents.items():
        if hashlib.sha256(data).hexdigest() != code[name]:
            raise ValueError('Source file hash mismatch')
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    wheels = [str(verified(name, expected)) for name, expected in {receipt['wheels']!r}.items()]
    packages = root / 'offline-packages'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                    '--disable-pip-version-check', '--target', str(packages), *wheels], check=True, timeout=80)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root / 'src'), str(packages)]),
               AIE332_SOURCE_SHA='676d2bbe981c13d0fb08aa7c86e0d03f1f9c4df7', CUBLAS_WORKSPACE_CONFIG=':4096:8',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', BLIS_NUM_THREADS='1')
{body}
'''
    compile(cell, slug, 'exec')
    out = work / slug
    out.mkdir(parents=True, exist_ok=True)
    save(out / 'kernel-metadata.json', dict(id=f'{owner}/{slug}', title=slug.replace('-', ' '),
         code_file='run.ipynb', language='python', kernel_type='notebook', is_private=True,
         enable_gpu=gpu, enable_internet=False, dataset_sources=[f'{owner}/{name}/1' for name in mounts]))
    save(out / 'run.ipynb', dict(nbformat=4, nbformat_minor=4, metadata={'kernelspec': {
         'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}},
         cells=[dict(cell_type='code', source=cell.splitlines(keepends=True), metadata={},
                     outputs=[], execution_count=None)]))


def preflight(work, owner, use_t4_host):
    probe = """import platform
from pathlib import Path
import numpy as np
import torch
from aie332.provenance import digest
from aie332.study import write_json
from aie332.v2.pilot_checks import numerical_profile, shard_bench
torch.set_num_threads(1)
profile = numerical_profile({'system': platform.system(), 'python': platform.python_version(),
                             'numpy': np.__version__, 'torch': str(torch.__version__)})
out = Path('/kaggle/working')
write_json(out / 'steward-preflight.json', {'profile': profile, 'profile_sha256': digest(profile),
                                           'replay': shard_bench(out)})
"""
    body = f"""    env['CUDA_VISIBLE_DEVICES'] = '-1'
    subprocess.run([sys.executable, '-c', {probe!r}], env=env, check=True, timeout=180)"""
    slug = 'aie332-t15-steward-t4host' if use_t4_host else 'aie332-t15-steward-preflight'
    notebook(work, owner, slug, [SOURCE, WHEELS], body, gpu=use_t4_host)


def audited_ids(v1_dir):
    paths = (v1_dir / 'cross-duplicates.csv', v1_dir / 'within-duplicates.csv')
    metadata = [list(csv.DictReader(io.StringIO(read_duplicate_metadata(p, blob))))
                for p, blob in zip(paths, BLOBS, strict=True)]
    cross = {int(r['TestID']) for r in metadata[0]}
    within = {int(r[k]) for r in metadata[1] for k in ('TestID', 'TrainID')}
    excluded = cross | within
    v1_ids = tuple(json.loads((v1_dir / 'steward-id-order.json').read_bytes()))
    if len(v1_ids) != 2400 or digest(v1_ids) != V1_IDS_SHA or excluded & set(v1_ids):
        raise ValueError('V1 exposure manifest differs from the registration')
    v1_lock_path = v1_dir / 'evaluation-lock.json'
    v1_lock = read_json(v1_lock_path, '47a0f7957f2b13f7d2ebfacaa9b3976e0ed995a39c61fd4a8621ed80ff2ea92a')
    if v1_lock['ordered_ids_sha256'] != V1_IDS_SHA:
        raise ValueError('V1 exposure lock mismatch')
    exposure = {}
    for seed in SEEDS:
        root = v1_dir / 'seals' / str(seed)
        record = json.loads((v1_dir / f'verified-seal-{seed}.json').read_bytes())
        seal = read_json(root / 'seal.json', record['seal_sha256'])
        if seal['lock_sha256'] != file_digest(v1_lock_path):
            raise ValueError('V1 seal used a different lock')
        exposure[str(seed)] = record['seal_sha256']
        expected_conditions = {Path(name).stem for name in v1_lock['target_sha256'] if name != 'ids.npy'}
        predictions = seal['prediction_sha256']
        if set(predictions) != expected_conditions or len(predictions) != 8:
            raise ValueError('Incomplete V1 exposure')
        for condition, checksum in predictions.items():
            with np.load(verified(root / f'{condition}.npz', checksum), allow_pickle=False) as shard:
                if tuple(shard['ids'].tolist()) != v1_ids:
                    raise ValueError('V1 sealed prediction rows differ from the exposure manifest')
    eligible = set(range(10_000)) - excluded - set(v1_ids)
    independent = tuple(heapq.nsmallest(TEST_SIZE, eligible, key=lambda item: (
        hashlib.sha256(f'aie332-v2-test-order-v1:{item:05d}'.encode('ascii')).digest(), item)))
    if (len(excluded) != 329 or len(eligible) != 7271 or digest(independent) != V2_IDS_SHA
            or independent != official_id_manifest(*paths)):
        raise ValueError('Independent selection disagrees with the registered V2 IDs')
    return np.asarray(independent, dtype='<i8'), {'v1_ids': len(v1_ids), 'v1_seals': exposure,
         'duplicate_exclusions': len(excluded), 'eligible': len(eligible), 'v2_ids': len(independent),
         'overlap_v1': len(set(independent) & set(v1_ids)), 'overlap_excluded': len(set(independent) & excluded)}


def stage_pixels(archive, target, ids):
    counts = {}
    verified(archive, ARCHIVE_SHA)
    with archive.open('rb') as handle:
        if hashlib.file_digest(handle, 'md5').hexdigest() != ARCHIVE_MD5:
            raise ValueError('CIFAR-10-C deposit MD5 mismatch')
    required = {c.rsplit('-', 1)[0] for c in CONDITIONS}
    auxiliary = {'gaussian_blur', 'saturate', 'spatter', 'speckle_noise', 'labels'}
    with tarfile.open(archive, 'r:') as tar:
        members = [m for m in tar if not m.isdir()]
        prefixes = {m.name.rpartition('/')[0] for m in members}
        if len(prefixes) != 1 or prefixes - {'', 'CIFAR-10-C', 'CIFAR-10-C/cifar-10-c', 'cifar-10-c'}:
            raise ValueError('Unknown archive layout')
        names = {m.name.rpartition('/')[2]: m for m in members}
        if len(names) != len(members) or set(names) != {f'{c}.npy' for c in required | auxiliary}:
            raise ValueError('Archive member allowlist mismatch')
        if any(not m.isfile() or not 0 < m.size < 154_000_000 for m in members):
            raise ValueError('Unsafe archive member')
        target.mkdir()
        np.save(target / 'ids.npy', ids, allow_pickle=False)
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            image_source = Path(temporary) / 'corruption.npy'
            for corruption in sorted(required):
                with tar.extractfile(names[f'{corruption}.npy']) as handle, image_source.open('wb') as out:
                    shutil.copyfileobj(handle, out, 2**20)
                images = np.load(image_source, mmap_mode='r', allow_pickle=False)
                if images.shape != (50000, 32, 32, 3) or images.dtype != np.uint8:
                    raise ValueError(f'Official array shape mismatch for {corruption}')
                member_sha = file_digest(image_source)
                for severity in range(1, 6):
                    condition = f'{corruption}-{severity}'
                    path = target / f'{condition}.npy'
                    selection = images[corruption_rows(ids, severity)]
                    np.save(path, selection, allow_pickle=False)
                    independent = images.reshape(5, 10000, 32, 32, 3)[severity - 1, ids]
                    if not np.array_equal(np.load(path, mmap_mode='r', allow_pickle=False), independent):
                        raise ValueError('Stored pixels differ from the independently indexed archive rows')
                    counts[condition] = {'sha256': file_digest(path), 'member_sha256': member_sha,
                                         'severity_start': 10000 * (severity - 1)}
                del images
    return counts


def stage_models(work, local, owner):
    from aie332.checkpoints import load_checkpoint

    summary = json.loads((TASK14 / 'summary.json').read_bytes())
    audit = json.loads((TASK14 / 'development-input-audit.json').read_bytes())
    v1_dir = local / 'task07-evaluation'
    model_dir = work / 'models'
    model_dir.mkdir(exist_ok=True)
    v1_runs = json.loads(V1.read_bytes())['runs']
    models = {}
    for arch in ARCHITECTURES:
        for seed in SEEDS:
            name = f'{arch}-{seed}'
            row = summary['development'][name]
            selected = summary['training'][str(seed)] if arch != 'resnet20' else v1_runs[str(seed)]
            if (row['checkpoint_sha256'] != selected['artifact_sha256']['best.ckpt']
                    or row['checkpoint_identity'] != selected['identity']
                    or row['development_sha256'] != audit['development_sha256']):
                raise ValueError('Frozen development and training provenance mismatch')
            source_model = (local / 'task14-v2-training' / f'out-{seed}' / 'train' / 'best.ckpt'
                            if arch != 'resnet20' else
                            local / 'task06-training' / f'seed-{seed}-result' / f'seed-{seed}' / 'best.ckpt')
            state = load_checkpoint(verified(source_model, row['checkpoint_sha256']), row['checkpoint_identity'])
            if state.get('accuracy') is None:
                raise ValueError('Missing selected backbone metadata')
            predictor = local / 'task14-v2-training' / 'out-development' / 'development' / f'{name}.json'
            frozen_predictors(predictor, row)
            for variant in ('full', 'entropy_only'):
                if digest(json.loads(predictor.read_bytes())[variant]) != row['diagnostics'][variant]['predictor_sha256']:
                    raise ValueError('Individual coefficient hash mismatch')
            if arch == 'resnet20':
                norm = read_json(v1_dir / f'model-{seed}' / 'frozen.json',
                                 selected['artifact_sha256']['frozen.json'])['stats']
            else:
                norm = selected['normalization']
            models[name] = {k: row[k] for k in ('checkpoint_sha256', 'checkpoint_identity', 'development_sha256',
                                                'predictor_file_sha256', 'predictor_sha256')}
            models[name]['normalization'] = norm
            models[name]['coefficients'] = {k: r['predictor_sha256'] for k, r in row['diagnostics'].items()}
            for source, suffix in ((source_model, 'ckpt'), (predictor, 'json')):
                target = model_dir / f'{name}.{suffix}'
                if target.exists():
                    verified(target, file_digest(source))
                else:
                    shutil.copyfile(source, target)
    dataset_metadata(model_dir, owner, MODELS)
    return models


def stage_lock(work, local, owner, steward):
    settings = json.loads((TASK14 / 'summary.json').read_bytes())['cloud_settings']
    if (steward['profile']['system'] != 'Linux' or digest(steward['profile']) != steward['profile_sha256']
            or steward['replay']['array_digest'] != settings['replay_array_sha256']):
        raise ValueError('Unqualified Linux steward')
    v1_dir = local / 'task07-evaluation'
    ids, id_evidence = audited_ids(v1_dir)
    models = stage_models(work, local, owner)
    pixels = work / 'pixels'
    stage_receipt = work / 'pixel-index.json'
    if stage_receipt.exists():
        image_index = json.loads(stage_receipt.read_bytes())
        if set(image_index) != set(CONDITIONS) or not np.array_equal(np.load(pixels / 'ids.npy', allow_pickle=False), ids):
            raise ValueError('Previously staged pixels have a different matrix or ID order')
        for condition, row in image_index.items():
            if row['severity_start'] != (int(condition[-1]) - 1) * 10_000:
                raise ValueError('Previously staged severity differs from the registered offset')
            verified(pixels / f'{condition}.npy', row['sha256'])
    else:
        image_index = stage_pixels(v1_dir / 'CIFAR-10-C.tar', pixels, ids)
    lock = {'version': VERSION, 'scope': 'v2-locked-inference',
            'approval_reference': 'TASK 15 explicit authorization after scientific review 6214233451',
            'ids_sha256': V2_IDS_SHA, 'ids_file_sha256': file_digest(pixels / 'ids.npy'),
            'archive_sha256': ARCHIVE_SHA, 'images': {k: v['sha256'] for k, v in image_index.items()},
            'models': models, 'steward_runtime_sha256': steward['profile_sha256'],
            'configuration': {name: file_digest(Path('docs/v2') / name) for name in
                ('PROTOCOL.md', 'EXPERIMENT_MATRIX.md', 'STATISTICAL_ANALYSIS.md', 'PREDICTOR.md')},
            'budgets': BUDGETS, 'chunk_size': CHUNK, 'images_per_condition': TEST_SIZE,
            'segment_runner_sha256': file_digest(RUNNER),
            'steward_runner_sha256': file_digest(STEWARD),
            **{k: settings[k] for k in ('source_sha', 'runtime_profile_sha256', 'replay_array_sha256')}}
    lock_sha = write_json(pixels / 'task15-lock.json', lock)
    official_specs(pixels / 'task15-lock.json', lock_sha)
    shutil.copyfile(pixels / 'task15-lock.json', work / 'models' / 'task15-lock.json')
    write_json(work / 'phase-a-evidence.json', {'lock_sha256': lock_sha, 'lock': lock,
               'id_audit': id_evidence, 'image_index': image_index, 'steward': steward,
               'archive_md5': ARCHIVE_MD5})


def jobs(work, owner, architecture=None, seed=None, conditions=None, retry=0, cap=660):
    path = work / 'pixels' / 'task15-lock.json'
    lock_sha = file_digest(path)
    _, lock = official_specs(path, lock_sha)
    if file_digest(RUNNER) != lock['segment_runner_sha256']:
        raise ValueError('Segment runner changed after freezing the lock')
    if not 150 <= cap <= 780:
        raise ValueError('Invalid segment ceiling')
    container = work / 'pixels-upload' / 'task15-pixels.zip'
    pixel_zip_sha = file_digest(container) if (work / 'pixels-container-sha.txt').exists() else None
    if pixel_zip_sha and pixel_zip_sha != (work / 'pixels-container-sha.txt').read_text().strip():
        raise ValueError('Packed pixel input changed')
    runner = RUNNER.read_text(encoding='utf-8')
    for arch in (ARCHITECTURES if architecture is None else (architecture,)):
        for s in (SEEDS if seed is None else (seed,)):
            name = f'{arch}-{s}'
            model = lock['models'][name]
            selected = CONDITIONS if conditions is None else conditions
            if not selected or len(set(selected)) != len(selected) or set(selected) - set(CONDITIONS):
                raise ValueError('Invalid condition selection')
            suffix = f'-r{retry}' if retry else ''
            precheck = ('import json,sys; from pathlib import Path; from aie332.v2.pilot_checks import qualify_cuda; '
                        'qualify_cuda(json.loads(Path(sys.argv[1]).read_bytes()), Path(sys.argv[2]))')
            body = f"""    lock = verified('task15-lock.json', {lock_sha!r})
    subprocess.run([sys.executable, '-c', {precheck!r}, str(lock), str(root / 'runtime-check')],
                   env=env, check=True, timeout=90)
    checkpoint = verified({(name + '.ckpt')!r}, {model['checkpoint_sha256']!r})
    predictor = verified({(name + '.json')!r}, {model['predictor_file_sha256']!r})
    try:
        targets = verified('ids.npy', {lock['ids_file_sha256']!r}).parent
    except ValueError:
        targets = root / 'pixels'
        targets.mkdir()
        expected = {['ids.npy', *(f'{condition}.npy' for condition in CONDITIONS)]!r}
        with zipfile.ZipFile(verified('task15-pixels.zip', {pixel_zip_sha!r})) as archive:
            if sorted(archive.namelist()) != sorted(expected):
                raise ValueError('Packed target names differ from the lock')
            for member in expected:
                with archive.open(member) as source, (targets / member).open('wb') as destination:
                    shutil.copyfileobj(source, destination, 2**20)
    env['AIE332_SEGMENT_SECONDS'] = {str(cap-120)!r}
    subprocess.run([sys.executable, '-c', {runner!r}, '--lock', str(lock), '--lock-sha', {lock_sha!r},
                    'infer', '--checkpoint', str(checkpoint), '--predictors', str(predictor),
                    '--targets', str(targets), '--output', str(root / 'shards'), '--architecture', {arch!r},
                    '--seed', {str(s)!r}, '--conditions', *{list(selected)!r}], env=env, check=True)"""
            notebook(work, owner, f'aie332-t15-{name}{suffix}', [SOURCE, WHEELS, MODELS, PIXELS], body, gpu=True)


def pack_pixels(work, owner):
    target = work / 'pixels-upload'
    target.mkdir(exist_ok=True)
    source = work / 'pixels'
    path = target / 'task15-pixels.zip'
    receipt = work / 'pixels-container-sha.txt'
    if not receipt.exists():
        with ZipFile(path, 'x', compression=ZIP_DEFLATED, compresslevel=1) as bundle:
            for name in ('ids.npy', *(f'{condition}.npy' for condition in CONDITIONS)):
                bundle.write(source / name, name)
        receipt.write_text(file_digest(path) + '\n', encoding='utf-8')
    dataset_metadata(target, owner, PIXELS)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('preflight', 'pixels', 'models', 'lock', 'pack', 'jobs'))
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--owner', required=True)
    cli.add_argument('--steward', type=Path)
    cli.add_argument('--architecture', choices=ARCHITECTURES)
    cli.add_argument('--seed', type=int, choices=SEEDS)
    cli.add_argument('--conditions', nargs='+', choices=CONDITIONS)
    cli.add_argument('--retry', type=int, default=0)
    cli.add_argument('--cap', type=int, default=660)
    cli.add_argument('--t4-host', action='store_true')
    args = cli.parse_args()
    if args.stage == 'preflight':
        preflight(args.work, args.owner, args.t4_host)
    elif args.stage == 'pixels':
        v1_dir = args.work.parent / 'task07-evaluation'
        ids, _ = audited_ids(v1_dir)
        index = stage_pixels(v1_dir / 'CIFAR-10-C.tar', args.work / 'pixels', ids)
        write_json(args.work / 'pixel-index.json', index)
        print(f'Verified {len(index)} label-free conditions in the registered order')
    elif args.stage == 'lock':
        stage_lock(args.work, args.work.parent, args.owner, json.loads(args.steward.read_bytes()))
    elif args.stage == 'models':
        models = stage_models(args.work, args.work.parent, args.owner)
        write_json(args.work / 'model-audit.json', models)
        print(f'Verified {len(models)} checkpoints and {2 * len(models)} predictor coefficient hashes')
    elif args.stage == 'pack':
        pack_pixels(args.work, args.owner)
    else:
        jobs(args.work, args.owner, args.architecture, args.seed, args.conditions, args.retry, args.cap)


if __name__ == '__main__':
    main()
