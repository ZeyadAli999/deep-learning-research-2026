"""Build private, offline Kaggle pilot source and a single bounded stage notebook."""

import argparse
import hashlib
import io
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8', newline='\n')


def stage_source(args, config):
    files = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', args.commit, '--', 'src/aie332'], text=True).splitlines()
    bundle = io.BytesIO()
    with ZipFile(bundle, 'w') as archive:
        for name in files:
            if not name.endswith('.py'):
                continue
            contents = subprocess.check_output(['git', 'show', f'{args.commit}:{name}'])
            archive.writestr(ZipInfo(name, (2026, 12, 5, 0, 0, 0)), contents, compress_type=ZIP_DEFLATED)
    destination = args.work / 'source'
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'pilot-source.zip').write_bytes(bundle.getvalue())
    wheel_files = sorted((args.work / 'wheels').glob('*.whl'))
    if len(wheel_files) != 2 or not any(w.name.startswith('scipy-1.17.1-cp313-cp313-') for w in wheel_files) or not any(
            w.name == 'threadpoolctl-3.6.0-py3-none-any.whl' for w in wheel_files):
        raise ValueError('Provide exactly the two pinned offline wheels')
    for wheel in wheel_files:
        shutil.copyfile(wheel, destination / wheel.name)
    save(destination / 'task13-approval.json', config)
    save(destination / 'dataset-metadata.json', {'title': 'aie332 t13 v2 pilot private source',
         'id': f'{args.owner}/aie332-t13-v2-source', 'licenses': [{'name': 'other'}]})
    with ZipFile(bundle) as archive:
        code = {name: sha(archive.read(name)) for name in archive.namelist()}
    hashes = {'code': code, 'source': sha(bundle.getvalue()),
              'approval': sha((destination / 'task13-approval.json').read_bytes()),
              'wheels': {w.name: sha(w.read_bytes()) for w in wheel_files}}
    save(args.work / 'source-receipt.json', hashes)
    return hashes


def notebook_cell(args, config, hashes):
    return f'''from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile

mount = Path('/kaggle/input')
def verified(name, sha):
    matches = [path for path in mount.rglob(name) if path.is_file()
               and hashlib.sha256(path.read_bytes()).hexdigest() == sha]
    if len(matches) != 1:
        raise ValueError('Expected one hash-verified input: ' + name)
    return matches[0]

approval = verified('task13-approval.json', {hashes['approval']!r})
train = verified('pilot-input.json', {config['train_manifest_sha256']!r})
resnet = verified('best.ckpt', {config['resnet_checkpoint_sha256']!r})
output = Path('/kaggle/working/pilot')
output.mkdir(exist_ok=False)
mode = {args.mode!r}
runtime_sha = {args.runtime_sha!r}
resume_sha = {args.resume_sha!r}
if mode == 'resume':
    shutil.copyfile(verified('last.ckpt', resume_sha), output / 'last.ckpt')
    restored = hashlib.sha256((output / 'last.ckpt').read_bytes()).hexdigest()
    if restored != resume_sha:
        raise ValueError('Copied recovery state differs from its pinned hash')
    (output / 'recovery-input.json').write_text(json.dumps({{'restored_checkpoint_sha256': restored}}))
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    files = {hashes['code']!r}
    bundle = approval.parent / 'pilot-source.zip'
    if bundle.is_file():
        if hashlib.sha256(bundle.read_bytes()).hexdigest() != {hashes['source']!r}:
            raise ValueError('Bundle digest mismatch')
        with zipfile.ZipFile(bundle) as archive:
            data = {{name: archive.read(name) for name in files}}
    else:
        data = {{name: (approval.parent / 'pilot-source' / name).read_bytes() for name in files}}
    for name, content in data.items():
        if hashlib.sha256(content).hexdigest() != files[name]:
            raise ValueError('Source blob digest mismatch: ' + name)
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    wheels = [str(verified(name, sha)) for name, sha in {hashes['wheels']!r}.items()]
    plugins = root / 'offline-packages'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                    '--disable-pip-version-check', '--target', str(plugins), *wheels], check=True, timeout=80)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root / 'src'), str(plugins)]),
               AIE332_SOURCE_SHA={args.commit!r}, CUBLAS_WORKSPACE_CONFIG=':4096:8',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', BLIS_NUM_THREADS='1')
    command = [sys.executable, '-m', 'aie332.v2.pilot', '--mode', mode, '--approval', str(approval),
               '--approval-sha', {hashes['approval']!r}, '--bundle', str(train.parent),
               '--resnet-start', str(resnet), '--output', str(output), '--until', '1' if mode == 'start' else '2']
    if runtime_sha:
        command += ['--expected-runtime', runtime_sha]
    if resume_sha:
        command += ['--resume-sha', resume_sha]
    print('Running bounded, train-only stage', mode, flush=True)
    subprocess.run(command, env=env, timeout={args.timeout - 90}, check=True)
    print((output / 'v2-pilot.json').read_text(), flush=True)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--mode', choices=('start', 'resume', 'reference'), required=True)
    parser.add_argument('--timeout', required=True, type=int)
    parser.add_argument('--runtime-sha')
    parser.add_argument('--resume-sha')
    args = parser.parse_args()
    if args.timeout not in (480, 540, 840) or bool(args.runtime_sha) != (args.mode != 'start') or bool(args.resume_sha) != (args.mode == 'resume'):
        raise ValueError('Unexpected pilot timeout or stage digests')
    summary = json.loads(Path('paper/results/task06/summary.json').read_bytes())['runs']['17']
    config = dict(version='aie332-v2/1', scope='v2-kaggle-train-only-pilot', approval_reference='TASK 13',
                  source_sha=args.commit, max_epochs=2,
                  runtime_profile_sha256='514524e2341a661d35cb9ca299c8bd8049f781dbc9f4a41a124e6c91b4b6337f',
                  train_manifest_sha256='36118fb7fc80ae2a2a5ca7477c9bfbe2736d4287ab44214165357bf822cc4c36',
                  training_split_sha256=summary['identity']['split_sha256'],
                  resnet_checkpoint_sha256=summary['artifact_sha256']['best.ckpt'], resnet_identity=summary['identity'])
    hashes = stage_source(args, config) if args.mode == 'start' else json.loads((args.work / 'source-receipt.json').read_bytes())
    if sha((args.work / 'source/task13-approval.json').read_bytes()) != hashes['approval'] or json.loads(
            (args.work / 'source/task13-approval.json').read_bytes()) != config:
        raise ValueError('Follow-up stage must keep the original approved source and inputs')
    folder = args.work / f'notebook-{args.mode}'
    folder.mkdir(parents=True, exist_ok=True)
    sources = [f'{args.owner}/{name}/1' for name in ('aie332-t13-v2-source', 'aie332-t05-pilot-train', 'aie332-t07-model17')]
    if args.mode == 'resume':
        sources.append(f'{args.owner}/aie332-t13-v2-recovery/1')
    save(folder / 'kernel-metadata.json', dict(id=f'{args.owner}/aie332-t13-v2-{args.mode}',
         title=f'aie332 t13 v2 {args.mode}', code_file='pilot.ipynb', language='python', kernel_type='notebook',
         is_private=True, enable_gpu=True, enable_internet=False, dataset_sources=sources))
    save(folder / 'pilot.ipynb', dict(nbformat=4, nbformat_minor=4, metadata={'kernelspec': {
         'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}, cells=[dict(cell_type='code',
             source=notebook_cell(args, config, hashes).splitlines(keepends=True), metadata={}, outputs=[], execution_count=None)]))


if __name__ == '__main__':
    main()
