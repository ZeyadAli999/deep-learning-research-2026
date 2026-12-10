"""Validate a retrieved Task 15 segment and preserve its sealed conditions."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from aie332.provenance import atomic_write, digest, file_digest
from aie332.study import write_json
from aie332.v2.policies import policy_keys
from aie332.v2.shards import checked_ids, header, official_specs


def collect(work, bundle, launch):
    lock_path = work / 'pixels' / 'task15-lock.json'
    lock_sha = file_digest(lock_path)
    specs, lock = official_specs(lock_path, lock_sha)
    expected = {key.name: spec for key, spec in specs.items()
                if (key.architecture, key.seed) == (launch['architecture'], launch['seed'])
                and key.condition in launch['conditions']}
    destination = work / 'verified-shards'
    receipt_dir = work / 'segment-receipts'
    receipt = receipt_dir / f"{launch['slug']}.json"
    destination.mkdir(exist_ok=True)
    receipt_dir.mkdir(exist_ok=True)
    bundle_sha = file_digest(bundle)
    if receipt.exists():
        retained = json.loads(receipt.read_bytes())
        if retained['bundle_sha256'] != bundle_sha or retained['launch'] != launch:
            raise ValueError('Existing segment receipt differs from this retrieval')
        return retained
    with ZipFile(bundle) as archive:
        files = archive.namelist()
        if len(files) != len(set(files)) or 'segment.json' not in files:
            raise ValueError('Malformed segment output')
        evidence = json.loads(archive.read('segment.json'))
        seals, attempts = evidence['seals'], evidence['attempted_forwards']
        runtime = evidence['runtime']
        if (evidence['lock_sha256'] != lock_sha or set(files) != {'segment.json', *seals}
                or not set(attempts) <= set(expected) or not set(seals) <= set(attempts)
                or evidence['seals_sha256'] != digest(seals)
                or evidence['actual_forwards'] != sum(attempts.values())
                or any(type(n) is not int or not 0 <= n <= 36_000 for n in attempts.values())
                or any(attempts[name] != 36_000 for name in seals)
                or evidence['status'] not in {'complete', 'deadline', 'failed'}
                or ((attempts or evidence['status'] != 'failed') and (not runtime
                    or runtime['profile_sha256'] != lock['runtime_profile_sha256']
                    or runtime['synthetic_replay_sha256'] != lock['replay_array_sha256']))
                or (evidence['status'] == 'complete' and set(seals) != set(expected))):
            raise ValueError('Segment is inconsistent with the frozen lock or accounting')
        for name, seal in seals.items():
            item = archive.getinfo(name)
            if not 0 < item.file_size < 3_000_000:
                raise ValueError('Unexpected shard size')
            content = archive.read(item)
            if hashlib.sha256(content).hexdigest() != seal:
                raise ValueError(f'Corrupt bundle member {name}')
            with np.load(io.BytesIO(content), allow_pickle=False) as row:
                ordered = checked_ids(expected[name], row['ids'])
                cache = row['cache']
                if (cache.shape != (7200, 5, 10) or cache.dtype != np.float32
                        or not np.isfinite(cache).all() or not np.array_equal(row['header'], header(expected[name], len(ordered)))):
                    raise ValueError(f'Foreign or malformed shard {name}')
                for policy in policy_keys():
                    passes = row[f'passes_{policy}']
                    if passes.shape != (60,) or not np.all(passes == int(policy[0]) * 120):
                        raise ValueError(f'Sealed budget mismatch in {name}')
            path = destination / name
            if path.exists():
                if file_digest(path) != seal:
                    raise ValueError(f'Refusing to replace an existing shard {name}')
            else:
                atomic_write(path, content)
    result = evidence | {'launch': launch, 'bundle_sha256': bundle_sha, 'bundle_bytes': os.path.getsize(bundle)}
    write_json(receipt, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'bundle', 'launch'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    args = parser.parse_args()
    launch = json.loads(args.launch.read_bytes())
    record = collect(args.work, args.bundle, launch)
    print(f"{record['launch']['slug']} {record['status']} {len(record['seals'])} shards {record['actual_forwards']} forwards")


if __name__ == '__main__':
    main()
