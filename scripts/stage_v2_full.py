"""Stage private Task 14 Kaggle jobs without reading any dataset images."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from stage_v2_pilot import save, sha

from aie332.provenance import digest, file_digest
from aie332.v2.design import ARCHITECTURES, SEEDS, VERSION
from aie332.v2.pilot import mobile_config

TRAIN_SLUG = 'aie332-t05-pilot-train'
SOURCE_SLUG = 'aie332-t14-v2-source'
WHEELS_SLUG = 'aie332-t13-v2-source'
SELECTED_SLUG = 'aie332-t14-v2-selected'
TRAIN_SECONDS = 1920
DEVELOP_SECONDS = 480
PILOT_EVIDENCE = Path('docs/v2/evidence/task13')


def cloud_settings(commit):
    measured = json.loads((PILOT_EVIDENCE / 'verified-evidence.json').read_bytes())
    pilot = measured['stages']['resume']
    return dict(version=VERSION, approval_reference='TASK 14', source_sha=commit,
                runtime_profile_sha256=pilot['runtime_sha256'],
                replay_array_sha256=pilot['synthetic_shard']['array_digest'],
                train_manifest_sha256=pilot['identity']['input_sha256'],
                split_sha256=pilot['identity']['split_sha256'])


def dataset_metadata(directory, owner, slug):
    save(directory / 'dataset-metadata.json', {'id': f'{owner}/{slug}',
         'title': slug.replace('-', ' '), 'licenses': [{'name': 'other'}]})


def stage_source(work, owner, config):
    dest = work / 'source'
    dest.mkdir(parents=True, exist_ok=False)
    path = dest / 'task14-source.zip'
    names = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only',
                                     config['source_sha'], '--', 'src/aie332'], text=True).splitlines()
    hashes = {}
    with ZipFile(path, 'w') as bundle:
        for name in names:
            if name.endswith('.py'):
                content = subprocess.check_output(['git', 'show', f"{config['source_sha']}:{name}"])
                bundle.writestr(ZipInfo(name, (2026, 12, 5, 0, 0, 0)), content, compress_type=ZIP_DEFLATED)
                hashes[name] = sha(content)
    approvals = {}
    for seed in SEEDS:
        record = config | dict(scope='v2-mobile-full-training', seed=seed, max_epochs=30,
                               config_sha256=digest(mobile_config('full-training')))
        filename = f'task14-train-{seed}.json'
        save(dest / filename, record)
        approvals[filename] = file_digest(dest / filename)
    dataset_metadata(dest, owner, SOURCE_SLUG)
    wheels = json.loads((PILOT_EVIDENCE / 'source-receipt.json').read_bytes())['wheels']
    receipt = {'source': file_digest(path), 'code': hashes, 'approvals': approvals, 'wheels': wheels}
    save(work / 'source-receipt.json', receipt)
    return receipt


def notebook(work, owner, slug, datasets, config, hashes, commands, timeout):
    dev_session = all(command[0] == 'aie332.v2.development' for command in commands)
    cell = f'''from pathlib import Path
import hashlib, json, os, subprocess, sys, tempfile, time, zipfile

mount = Path('/kaggle/input')
def verified(name, expected):
    found = [p for p in mount.rglob(name) if p.is_file()
             and hashlib.sha256(p.read_bytes()).hexdigest() == expected]
    if len(found) != 1:
        raise ValueError('Expected one verified input: ' + name)
    return found[0]

train = verified('pilot-input.json', {config['train_manifest_sha256']!r})
commands = {commands!r}
source_home = verified(*{next(iter(hashes['approvals'].items()))!r}).parent
session_started = time.perf_counter()
timings = {{}}
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    files = {hashes['code']!r}
    bundle = source_home / 'task14-source.zip'
    if bundle.is_file():
        if hashlib.sha256(bundle.read_bytes()).hexdigest() != {hashes['source']!r}:
            raise ValueError('Source archive digest mismatch')
        with zipfile.ZipFile(bundle) as archive:
            contents = {{name: archive.read(name) for name in files}}
    else:
        contents = {{name: (source_home / 'task14-source' / name).read_bytes() for name in files}}
    for name, data in contents.items():
        if hashlib.sha256(data).hexdigest() != files[name]:
            raise ValueError('Source file digest mismatch: ' + name)
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    wheels = [str(verified(name, sha)) for name, sha in {hashes['wheels']!r}.items()]
    plugins = root / 'offline-packages'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                    '--disable-pip-version-check', '--target', str(plugins), *wheels], check=True, timeout=80)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root / 'src'), str(plugins)]),
               AIE332_SOURCE_SHA={config['source_sha']!r}, CUBLAS_WORKSPACE_CONFIG=':4096:8',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', BLIS_NUM_THREADS='1')
    for module, approval, approval_sha, flags, checkpoint in commands:
        command = [sys.executable, '-m', module, '--approval', str(verified(approval, approval_sha)),
                   '--approval-sha', approval_sha, '--bundle', str(train.parent), *flags]
        if checkpoint:
            command += ['--checkpoint', str(verified(*checkpoint))]
        started = time.perf_counter()
        subprocess.run(command, env=env, timeout={timeout}, check=True)
        timings[approval] = time.perf_counter() - started
if {dev_session!r}:
    Path('/kaggle/working/development/session.json').write_text(
        json.dumps(dict(standalone_process_seconds=timings, notebook_wall_seconds=time.perf_counter()-session_started)))
'''
    compile(cell, 'task14-notebook', 'exec')
    folder = work / slug
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'kernel-metadata.json', dict(id=f'{owner}/{slug}', title=slug.replace('-', ' '),
         code_file='run.ipynb', language='python', kernel_type='notebook', is_private=True,
         enable_gpu=True, enable_internet=False, dataset_sources=[f'{owner}/{name}/1' for name in datasets]))
    save(folder / 'run.ipynb', dict(nbformat=4, nbformat_minor=4, metadata={'kernelspec': {
         'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}},
         cells=[dict(cell_type='code', source=cell.splitlines(keepends=True), metadata={},
                     outputs=[], execution_count=None)]))


def stage_training(work, owner, config):
    hashes = stage_source(work, owner, config)
    for seed in SEEDS:
        approval = f'task14-train-{seed}.json'
        flags = ['--output', '/kaggle/working/train', '--seed', str(seed)]
        notebook(work, owner, f'aie332-t14-v2-train{seed}', [SOURCE_SLUG, WHEELS_SLUG, TRAIN_SLUG], config,
                 hashes, [('aie332.v2.full', approval, hashes['approvals'][approval], flags, None)],
                 TRAIN_SECONDS - 90)


def stage_development(work, owner, config):
    from verify_v2_full import verify_training

    hashes = json.loads((work / 'source-receipt.json').read_bytes())
    pilot = json.loads((PILOT_EVIDENCE / 'verified-evidence.json').read_bytes())['stages']['resume']
    v1 = json.loads(Path('paper/results/task06/summary.json').read_bytes())['runs']
    records = {seed: verify_training(work / f'out-{seed}' / 'train', config, seed,
                                     hashes['approvals'][f'task14-train-{seed}.json']) for seed in SEEDS}
    selected = work / 'selected'
    selected.mkdir(exist_ok=False)
    dataset_metadata(selected, owner, SELECTED_SLUG)
    commands = []
    for architecture in ARCHITECTURES:
        for seed in SEEDS:
            mobile = architecture == 'mobilenetv2-05'
            report = records[seed] if mobile else v1[str(seed)]
            checkpoint_sha = report['artifact_sha256']['best.ckpt']
            checkpoint = f'mobile-{seed}.ckpt' if mobile else 'best.ckpt'
            if mobile:
                shutil.copyfile(work / f'out-{seed}' / 'train' / 'best.ckpt', selected / checkpoint)
                if file_digest(selected / checkpoint) != checkpoint_sha:
                    raise ValueError('Copied checkpoint hash differs')
            name = f'{architecture}-{seed}'
            approval = f'task14-dev-{name}.json'
            save(selected / approval, config | dict(scope='v2-train-only-development', architecture=architecture,
                 seed=seed, checkpoint_sha256=checkpoint_sha, checkpoint_identity=report['identity'],
                 development_sha256=pilot['dev'][architecture]['split_sha256']))
            commands.append(('aie332.v2.development', approval, file_digest(selected / approval),
                             ['--output', f'/kaggle/working/development/{name}.json'],
                             (checkpoint, checkpoint_sha)))
    datasets = [SOURCE_SLUG, WHEELS_SLUG, TRAIN_SLUG, SELECTED_SLUG, *(f'aie332-t07-model{s}' for s in SEEDS)]
    notebook(work, owner, 'aie332-t14-v2-development', datasets, config, hashes, commands, DEVELOP_SECONDS - 90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('training', 'development'))
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--commit', required=True)
    args = parser.parse_args()
    config = cloud_settings(args.commit)
    stage = stage_training if args.stage == 'training' else stage_development
    stage(args.work, args.owner, config)


if __name__ == '__main__':
    main()
