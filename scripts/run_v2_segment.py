"""Run the frozen condition worker with a deadline that preserves completed shards."""

import json
import os
import shutil
import sys
import time
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from aie332.provenance import digest
from aie332.study import write_json
from aie332.v2 import workflow
import torch


class SegmentDeadline(Exception):
    pass


started = time.monotonic()
output = Path(sys.argv[sys.argv.index('--output') + 1])
lock_sha = sys.argv[sys.argv.index('--lock-sha') + 1]
output.mkdir()
original = workflow.run_condition
attempted = {}
qualification = None
qualify = workflow.qualify_cuda


def measured_qualification(lock, directory):
    global qualification
    profile, fingerprint, replay = qualify(lock, directory)
    qualification = {'profile': profile, 'profile_sha256': fingerprint,
                     'synthetic_replay_sha256': replay['array_digest']}
    return profile, fingerprint, replay


def bounded(directory, spec, ids, image_path, model, *args, **kwargs):
    if time.monotonic() - started > int(os.environ['AIE332_SEGMENT_SECONDS']):
        raise SegmentDeadline
    name = spec.key.name
    attempted[name] = 0

    def count(_module, inputs):
        attempted[name] += len(inputs[0])

    hook = model.register_forward_pre_hook(count)
    try:
        result = original(directory, spec, ids, image_path, model, *args, **kwargs)
        if result[1] != attempted[name]:
            raise RuntimeError('Model forward count disagrees with the recorded condition')
        return result
    finally:
        hook.remove()


workflow.run_condition = bounded
workflow.qualify_cuda = measured_qualification
status = 'complete'
message = None
try:
    workflow.main()
except SegmentDeadline:
    status = 'deadline'
except Exception as error:
    status = 'failed'
    message = f'{type(error).__name__}: {error}'
    print(message, flush=True)

manifest = output / 'segment-seals.json'
sealed = json.loads(manifest.read_bytes())['seals'] if manifest.exists() else {}
evidence = {'status': status, 'message': message, 'lock_sha256': lock_sha, 'seals': sealed,
            'seals_sha256': digest(sealed), 'attempted_forwards': attempted,
            'actual_forwards': sum(attempted.values()), 'seconds': time.monotonic() - started,
            'runtime': qualification, 'peak_reserved_bytes': torch.cuda.max_memory_reserved() if qualification else None,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated() if qualification else None,
            'scratch_free_bytes': shutil.disk_usage(output).free}
write_json(output / 'segment.json', evidence)
with ZipFile('/kaggle/working/segment.zip', 'x', compression=ZIP_STORED) as archive:
    archive.write(output / 'segment.json', 'segment.json')
    for name in sealed:
        archive.write(output / name, name)
