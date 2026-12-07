"""Stage, run and collect the private, disjoint Task 15 MobileNetV2 assignment."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

LOCK = '2244d1e37be130e5345f1c38ad9660f263aa3537fae79aa9864f085784d11d62'
PRIMARY = 'zeyadsaid777'
CHECKPOINTS = tuple(f'mobilenetv2-05-{seed}' for seed in (17, 41, 83))
MODELS = 'aie332-t15-v2-peer-models'
MOUNTS = (f'{PRIMARY}/aie332-t14-v2-source/1', f'{PRIMARY}/aie332-t13-v2-source/1',
          f'{PRIMARY}/{MODELS}/2', f'{PRIMARY}/aie332-t15-v2-pixels/1')
CAP_SECONDS = 660
RESERVE_MINUTES = 34


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, data, *, exclusive=False):
    mode = 'x' if exclusive else 'w'
    with path.open(mode, encoding='utf-8') as handle:
        json.dump(data, handle, sort_keys=True, indent=2)
        handle.write('\n')


def now():
    return datetime.now(timezone.utc).isoformat()


def run(cli, *args):
    return subprocess.run([cli, *map(str, args)], capture_output=True, text=True, encoding='utf-8',
                          errors='replace', timeout=360)


def checked(cli, *args):
    response = run(cli, *args)
    if response.returncode:
        raise RuntimeError(f'Kaggle operation failed: {args[:2]}\n{response.stderr.strip()}')
    return response.stdout.strip()


def slug(name):
    return f'aie332-t15-{name}'


def cell(notebook):
    found = load(notebook)['cells']
    if len(found) != 1 or found[0]['cell_type'] != 'code':
        raise ValueError('Expected one approved execution cell')
    return ''.join(found[0]['source'])


def stage(work, peer=None):
    if peer is not None and (not re.fullmatch(r'[a-z0-9][a-z0-9_-]{1,49}', peer) or peer == PRIMARY):
        raise ValueError('Provide the distinct collaborator Kaggle username')
    locked = work / 'pixels' / 'task15-lock.json'
    if sha(locked) != LOCK:
        raise ValueError('Frozen evaluation lock changed')
    data = load(locked)
    target = work / 'peer-models-upload'
    target.mkdir(exist_ok=True)
    for name in CHECKPOINTS:
        entry = data['models'][name]
        for suffix, pin in (('ckpt', 'checkpoint_sha256'), ('json', 'predictor_file_sha256')):
            file = work / 'models' / f'{name}.{suffix}'
            if sha(file) != entry[pin]:
                raise ValueError(f'Unexpected frozen model input: {file.name}')
            shutil.copyfile(file, target / file.name)
    shutil.copyfile(locked, target / locked.name)
    save(target / 'dataset-metadata.json', {'id': f'{PRIMARY}/{MODELS}',
         'title': 'AIE332 Task 15 private MobileNetV2 inputs', 'licenses': [{'name': 'other'}]})
    if peer is None:
        return
    package = work / 'peer-package'
    package.mkdir(exist_ok=True)
    receipt_path = Path(__file__).resolve().parent.parent / 'docs/v2/evidence/task15/grouped-scheduling-proof.json'
    approved = {r['segment']: r['cell_sha256'] for r in load(receipt_path)['exact_staged_cells']}
    for name in CHECKPOINTS:
        folder = package / slug(name)
        folder.mkdir(exist_ok=True)
        initial = work / slug(name)
        notebook = initial / 'run.ipynb'
        if hashlib.sha256(cell(notebook).encode()).hexdigest() != approved[name]:
            raise ValueError(f'Staged execution cell changed: {name}')
        shutil.copyfile(notebook, folder / notebook.name)
        metadata = load(initial / 'kernel-metadata.json')
        metadata['id'] = f'{peer}/{slug(name)}'
        metadata['dataset_sources'] = list(MOUNTS)
        save(folder / 'kernel-metadata.json', metadata)
    contract = {'lock_sha256': LOCK, 'primary': PRIMARY, 'peer': peer, 'peer_reserve_minutes': RESERVE_MINUTES,
                'checkpoints': list(CHECKPOINTS), 'conditions': list(data['images'])}
    save(package / 'assignment.json', contract)
    launcher = Path(__file__).resolve()
    archive = work / 'task15-peer-launch.zip'
    with ZipFile(archive, 'w', ZIP_DEFLATED) as bundle:
        bundle.write(launcher, 'task15_collaboration.py')
        bundle.write(package / 'assignment.json', 'assignment.json')
        bundle.writestr('START.txt',
                        'Use your own authenticated official Kaggle CLI. Extract this ZIP in an empty folder.\n'
                        'From that folder run: python task15_collaboration.py execute .\n'
                        'Leave the launcher running. It submits each assigned notebook after the previous one completes.\n'
                        'Keep each notebook private. While the launcher runs, share each notebook as Can view\n'
                        f'with {PRIMARY} using Share > Collaborators. Return peer-gpu-meter.json privately after completion.\n'
                        'If submission is uncertain or the runtime guard fails, preserve the notebook and ledger.\n')
        for name in CHECKPOINTS:
            for filename in ('run.ipynb', 'kernel-metadata.json'):
                path = package / slug(name) / filename
                bundle.write(path, path.relative_to(package))
    shutil.copyfile(archive, target / archive.name)
    save(work / 'collaboration-staged.json', contract)
    print(f'Prepared private launcher package: {archive}')


def contract(path):
    assignment = load(path)
    if (assignment['lock_sha256'] != LOCK or assignment['primary'] != PRIMARY
            or assignment['peer'] == PRIMARY or assignment['checkpoints'] != list(CHECKPOINTS)
            or assignment['peer_reserve_minutes'] != RESERVE_MINUTES or len(set(assignment['conditions'])) != 75):
        raise ValueError('Unexpected collaboration assignment')
    return assignment


def status(cli, reference):
    response = run(cli, 'kernels', 'status', reference)
    if response.returncode == 0:
        result = re.search(r'KernelWorkerStatus\.([A-Z_]+)', response.stdout)
        if result:
            return result[1]
    return None


def require_missing_version(cli, reference):
    response = run(cli, 'kernels', 'status', reference)
    if response.returncode == 0 or not re.search(r'404 Client Error|resource was not found',
                                                 response.stdout + response.stderr, re.I):
        raise RuntimeError(f'Could not establish that {reference} has never run')


def gpu_quota(cli):
    output = checked(cli, 'quota')
    match = re.search(r'^GPU\s+([\d.]+)h\s+([\d.]+)h', output, re.M)
    if not match:
        raise RuntimeError('Kaggle GPU meter unavailable')
    return tuple(map(Decimal, match.groups()))


def peer_minutes(path, assignment):
    meter = load(path)
    baseline = Decimal(meter['baseline_hours'])
    last = baseline
    peer = assignment['peer']
    if (meter['owner'] != peer or meter['lock_sha256'] != LOCK
            or set(meter['records']) != set(CHECKPOINTS)):
        raise ValueError('Collaborator ledger is incomplete or belongs to another assignment')
    for name in CHECKPOINTS:
        record = meter['records'][name]
        before, after = (Decimal(record[field]) for field in ('used_before_hours', 'used_after_hours'))
        if (record['reference'] != f'{peer}/{slug(name)}/2' or record['timeout_seconds'] != CAP_SECONDS
                or not last <= before <= after or record['submitted_at'] > record['complete_at']):
            raise ValueError('Collaborator ledger does not match the planned sequential submissions')
        last = after
    minutes = (last - baseline) * 60
    if not 0 <= minutes <= RESERVE_MINUTES:
        raise ValueError('Collaborator ledger exceeds the reserved GPU allowance')
    return float(minutes)


def compare_preview(cli, job, reference, out):
    checked(cli, 'kernels', 'pull', reference, '-p', out, '-m')
    remote = load(out / 'kernel-metadata.json')
    expected = load(job / 'kernel-metadata.json')
    if (not remote['is_private'] or remote['enable_internet'] or remote['machine_shape'] != 'NvidiaTeslaT4'
            or remote.get('kernel_sources') or remote.get('competition_sources') or remote.get('model_sources')
            or {re.sub(r'/[0-9]+$', '', item) for item in remote['dataset_sources']}
               != {item.rsplit('/', 1)[0] for item in MOUNTS}
            or expected['dataset_sources'] != list(MOUNTS)
            or cell(out / remote['code_file']) != cell(job / expected['code_file'])):
        raise ValueError('Remote notebook differs from the private, offline assigned T4 worker')


def wait(cli, reference):
    prior = None
    failures = 0
    while True:
        state = status(cli, reference)
        if state != prior:
            print(f'{reference} {state or "status unavailable"}', flush=True)
            prior = state
        if state == 'COMPLETE':
            return
        if state is None:
            failures += 1
            if failures >= 3:
                raise RuntimeError(f'Cannot resolve existing Kaggle version {reference}')
        elif state not in {'QUEUED', 'RUNNING'}:
            raise RuntimeError(f'Existing Kaggle job ended with {state}: {reference}')
        else:
            failures = 0
        time.sleep(45)


def execute(package, cli):
    assignment = contract(package / 'assignment.json')
    peer = assignment['peer']
    identity = checked(cli, 'config', 'view')
    if not re.search(r'^- username:\s*' + re.escape(peer) + r'\s*$', identity, re.M):
        raise ValueError('Use the assigned Kaggle account in your own CLI session')
    for source in load(package / slug(CHECKPOINTS[0]) / 'kernel-metadata.json')['dataset_sources']:
        # Dataset status is owner-only. Listing the pinned version verifies that
        # this collaborator can access its files without downloading them.
        listing = checked(cli, 'datasets', 'files', source, '--page-size', '1', '--format', 'json')
        files = json.loads('\n'.join(line for line in listing.splitlines()
                                     if not line.startswith('Next Page Token =')))
        if not isinstance(files, list) or len(files) != 1 or not files[0].get('name'):
            raise RuntimeError(f'Private dataset files are unavailable: {source}')
    ledger = package / 'peer-gpu-meter.json'
    if ledger.exists():
        meter = load(ledger)
    else:
        used, _ = gpu_quota(cli)
        meter = {'owner': peer, 'lock_sha256': LOCK, 'baseline_hours': str(used), 'records': {}}
        save(ledger, meter, exclusive=True)
    if meter['owner'] != peer or meter['lock_sha256'] != LOCK:
        raise ValueError('Foreign peer GPU ledger')
    for name in CHECKPOINTS:
        notebook = slug(name)
        folder = package / notebook
        ref = f'{peer}/{notebook}'
        if name not in meter['records']:
            listed = checked(cli, 'kernels', 'list', '--mine', '-s', notebook, '--format', 'json')
            if listed == 'Not found' or listed == '[]':
                checked(cli, 'kernels', 'push', '-p', folder, '--no-run', '--accelerator', 'NvidiaTeslaT4',
                        '--timeout', CAP_SECONDS)
            compare_preview(cli, folder, ref + '/1', package / 'preview' / notebook)
            wait(cli, ref + '/1')
            if status(cli, ref) != 'COMPLETE':
                raise RuntimeError(f'Cannot establish a setup-only notebook for {ref}')
            require_missing_version(cli, ref + '/2')
            used, available = gpu_quota(cli)
            committed = (used - Decimal(meter['baseline_hours'])) * 60
            if committed < 0 or committed + Decimal('11.6') > RESERVE_MINUTES or available * 60 < 11:
                raise RuntimeError('Proposed segment exceeds the collaborator GPU reservation')
            marker = package / f'{notebook}.launch.json'
            record = {'reference': ref + '/2', 'submitted_at': now(), 'timeout_seconds': CAP_SECONDS,
                      'used_before_hours': str(used)}
            save(marker, record, exclusive=True)
            meter['records'][name] = record
            save(ledger, meter)
            checked(cli, 'kernels', 'push', '-p', folder, '--accelerator', 'NvidiaTeslaT4', '--timeout', CAP_SECONDS)
            print(f'Share https://www.kaggle.com/code/{ref} with {PRIMARY} as Can view.', flush=True)
        record = meter['records'][name]
        if record['reference'] != ref + '/2' or record['timeout_seconds'] != CAP_SECONDS:
            raise ValueError('Foreign or changed launch record')
        wait(cli, record['reference'])
        used, _ = gpu_quota(cli)
        if (used - Decimal(meter['baseline_hours'])) * 60 > RESERVE_MINUTES:
            raise RuntimeError('Collaborator GPU meter exceeds the reserved allowance')
        record['used_after_hours'] = str(used)
        record['complete_at'] = now()
        save(ledger, meter)
        print(f'Share {record["reference"]} privately with {PRIMARY} as Can view.', flush=True)
    print(f'Return the GPU ledger to the primary collaborator: {ledger}', flush=True)


def collect(work, cli):
    from collect_v2_segment import collect as retain

    assignment = contract(work / 'collaboration.json')
    package = work / 'peer-package'
    for name in CHECKPOINTS:
        notebook = slug(name)
        reference = f'{assignment["peer"]}/{notebook}/2'
        receipt = work / 'segment-receipts' / f'{notebook}.json'
        if receipt.exists():
            if load(receipt)['launch']['reference'] != reference:
                raise ValueError(f'Found a seal receipt from an unassigned executor: {notebook}')
            continue
        state = status(cli, reference)
        if state in {None, 'QUEUED', 'RUNNING'}:
            continue
        if state != 'COMPLETE':
            raise RuntimeError(f'Collaborator notebook ended with {state}: {reference}')
        compare_preview(cli, package / notebook, reference, work / 'peer-verified-notebooks' / notebook)
        out = work / 'peer-results' / notebook
        checked(cli, 'kernels', 'output', reference, '-p', out, '--page-size', 200, '--file-pattern', r'^segment\.zip$', '--quiet')
        local_launch = package / f'{notebook}.launch.json'
        submitted_at = None
        if local_launch.is_file():
            record = load(local_launch)
            if record['reference'] != reference or record['timeout_seconds'] != CAP_SECONDS:
                raise ValueError(f'Collaborator output conflicts with its local launch receipt: {reference}')
            submitted_at = record['submitted_at']
        launch = {'slug': notebook, 'reference': reference, 'architecture': 'mobilenetv2-05',
                  'seed': int(name.rsplit('-', 1)[1]), 'conditions': assignment['conditions'],
                  'timeout_seconds': CAP_SECONDS, 'submitted_at': submitted_at}
        result = retain(work, out / 'segment.zip', launch)
        if result['status'] != 'complete' or len(result['seals']) != 75:
            raise RuntimeError(f'Peer segment requires bounded recovery: {reference}')
        print(f'Verified 75 assigned conditions from {reference}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('stage', 'execute', 'collect'))
    parser.add_argument('path', type=Path)
    parser.add_argument('--peer')
    parser.add_argument('--kaggle', default='kaggle')
    args = parser.parse_args()
    if args.action == 'stage':
        stage(args.path, args.peer)
    elif args.action == 'execute':
        execute(args.path, args.kaggle)
    else:
        collect(args.path, args.kaggle)


if __name__ == '__main__':
    main()
