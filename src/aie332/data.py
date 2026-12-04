"""Training-only inputs and deterministic manifest construction."""

import csv
import hashlib
import hmac
import io
import pickle
import pickletools
import shutil
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

from .provenance import digest, file_digest


def id_hash(domain, image_id):
    return hashlib.sha256(f"AIE332-T01|{domain}|{int(image_id)}".encode()).digest()


def ordered_ids(ids, domain):
    return sorted(map(int, ids), key=lambda image_id: (id_hash(domain, image_id), image_id))


@dataclass(frozen=True)
class TrainingSplit:
    train: tuple[int, ...]
    validation: tuple[int, ...]

    @property
    def sha256(self):
        return digest({"train": self.train, "validation": self.validation})


def training_split(labels, validation_per_class=500):
    labels = np.asarray(labels)
    if (labels.ndim != 1 or labels.dtype.kind not in "iu" or not labels.size
            or np.any((labels < 0) | (labels >= 10)) or validation_per_class < 1):
        raise ValueError("Expected a vector of CIFAR class labels and a positive quota")
    validation = set()
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        if len(ids) <= validation_per_class:
            raise ValueError("Each class needs training examples beyond the validation quota")
        validation.update(ordered_ids(ids, "train-val")[:validation_per_class])
    return TrainingSplit(
        tuple(i for i in range(len(labels)) if i not in validation),
        tuple(sorted(validation)),
    )


SOURCE_CONDITIONS = (("gaussian", 2), ("gaussian", 4), ("shot", 2), ("shot", 4))


def source_assignments(validation_ids):
    ids = ordered_ids(validation_ids, "source")
    if not ids or len(ids) % 4 or len(set(ids)) != len(ids):
        raise ValueError("Source partition must have four equal nonempty groups of unique IDs")
    group_size = len(ids) // 4
    return {image_id: SOURCE_CONDITIONS[i // group_size] for i, image_id in enumerate(ids)}


def source_image(image, image_id, condition):
    if condition not in SOURCE_CONDITIONS or image.shape != (32, 32, 3) or image.dtype != np.uint8:
        raise ValueError("Invalid source image or noise condition")
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(id_hash("noise", image_id)[:8], "big")))
    values = image.astype(np.float64) / 255
    name, severity = condition
    if name == "gaussian":
        values += rng.normal(0, {2: 0.06, 4: 0.09}[severity], values.shape)
    else:
        rate = {2: 250, 4: 75}[severity]
        values = rng.poisson(values * rate) / rate
    return (np.clip(values, 0, 1) * 255).astype(np.uint8)


def channel_stats(images, split, batch_size=256):
    if (images.ndim != 4 or images.shape[1:] != (32, 32, 3) or images.dtype != np.uint8
            or not split.train or batch_size < 1):
        raise ValueError("Expected uint8 training images and a nonempty training partition")
    total = np.zeros(3, dtype=np.float64)
    square_total = np.zeros(3, dtype=np.float64)
    for start in range(0, len(split.train), batch_size):
        ids = list(split.train[start:start + batch_size])
        values = images[ids].astype(np.float64) / 255
        total += values.sum(axis=(0, 1, 2))
        square_total += np.square(values).sum(axis=(0, 1, 2))
    count = len(split.train) * 32 * 32
    mean = total / count
    std = np.sqrt(np.maximum(0, square_total / count - mean ** 2))
    if np.any(std <= 0):
        raise ValueError("Training channel standard deviation must be positive")
    return tuple(map(float, mean)), tuple(map(float, std))


def excluded_ids(csv_text, *, within_test, test_count=10000):
    reader = csv.DictReader(io.StringIO(csv_text))
    if reader.fieldnames != ["TestID", "TrainID", "Distance", "Judgment"]:
        raise ValueError("Unexpected duplicate metadata header")
    seen = set()
    for row in reader:
        columns = ("TestID", "TrainID") if within_test else ("TestID",)
        for column in columns:
            image_id = int(row[column])
            if not 0 <= image_id < test_count:
                raise ValueError("Duplicate metadata has an out-of-range test ID")
            seen.add(image_id)
    return seen


def read_duplicate_metadata(path, expected_blob):
    content = Path(path).read_bytes()
    prefix = f"blob {len(content)}\0".encode()
    if not hmac.compare_digest(hashlib.sha1(prefix + content).hexdigest(), expected_blob):
        raise ValueError("Duplicate metadata Git blob digest mismatch")
    return content.decode("utf-8")


def locked_test_ids(cross_split_csv, within_test_csv):
    """Build the official ID manifest from the two reviewed metadata files only."""
    cross_split = read_duplicate_metadata(cross_split_csv, "21a98d6c7f35171a232041d167d39e5e56c3230f")
    within_test = read_duplicate_metadata(within_test_csv, "995e6abd6ad555086d08f82d4a4e179725536e9e")
    return test_slice(excluded_ids(cross_split, within_test=False) | excluded_ids(within_test, within_test=True))


def test_slice(excluded, *, test_count=10000, subset=2400, chunk_size=120):
    if chunk_size < 1 or subset < 1 or subset % chunk_size:
        raise ValueError("Test slice must consist of complete nonempty chunks")
    if any(i < 0 or i >= test_count for i in excluded):
        raise ValueError("Excluded IDs must be original test IDs")
    ids = ordered_ids(set(range(test_count)) - set(excluded), "test")
    if len(ids) < subset:
        raise ValueError("Insufficient eligible test rows")
    return tuple(ids[:subset])


def corruption_rows(ids, severity, test_count=10000):
    ids = np.asarray(ids)
    if (severity not in range(1, 6) or ids.ndim != 1 or ids.dtype.kind not in "iu"
            or np.any((ids < 0) | (ids >= test_count))):
        raise ValueError("Invalid severity or original test IDs")
    return (severity - 1) * test_count + ids.astype(np.int64)


def check_label_alignment(released, original):
    original = np.asarray(original)
    released = np.asarray(released)
    if (original.ndim != 1 or released.ndim != 1 or not original.size
            or original.dtype.kind not in "iu" or released.dtype.kind not in "iu"
            or np.any((original < 0) | (original >= 10))
            or released.shape != (5 * len(original),)
            or not np.array_equal(released, np.tile(original, 5))):
        raise ValueError("Corruption labels do not align with original test order")


def read_corruption(path, *, test_count=10000):
    images = np.load(path, mmap_mode="r", allow_pickle=False)
    if images.shape != (5 * test_count, 32, 32, 3) or images.dtype != np.uint8:
        raise ValueError("Unexpected corruption image shape or dtype")
    return images


def extract_allowed(archive, destination, expected_members, *, sha256, skipped_members=None):
    """Validate the complete regular-file inventory and extract only selected members."""
    archive = Path(archive)
    destination = Path(destination)
    if not hmac.compare_digest(file_digest(archive), sha256):
        raise ValueError("Archive digest mismatch")
    if destination.exists():
        raise FileExistsError(destination)
    allowed = dict(expected_members)
    skipped = {} if skipped_members is None else dict(skipped_members)
    inventory = allowed | skipped
    if (not allowed or len(inventory) != len(allowed) + len(skipped)
            or len({name.casefold() for name in inventory}) != len(inventory)
            or any(limit <= 0 for limit in inventory.values())):
        raise ValueError("Selected and skipped inventories must be disjoint with positive limits")
    seen = set()
    regular = set()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "extracted"
        stage.mkdir()
        with tarfile.open(archive, "r:*") as bundle:
            for member in bundle:
                raw_name = member.name
                name = raw_name.rstrip("/") if member.isdir() else raw_name
                parts = PurePosixPath(name).parts
                if (not name or name != "/".join(parts) or "\\" in name or ":" in name
                        or name.startswith("/") or ".." in parts or name.casefold() in seen):
                    raise ValueError(f"Unsafe or duplicate tar member: {raw_name}")
                seen.add(name.casefold())
                if member.isdir() and any(path.startswith(name + "/") for path in inventory):
                    continue
                if (member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or name not in inventory
                        or not 0 < member.size <= inventory[name]):
                    raise ValueError(f"Unexpected tar member: {raw_name}")
                regular.add(name)
                if name in skipped:
                    continue
                target = stage.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                if target.stat().st_size != member.size:
                    raise ValueError("Truncated archive member")
        if regular != set(inventory):
            raise ValueError("Missing expected archive members")
        stage.rename(destination)


class _CifarUnpickler(pickle.Unpickler):
    _allowed = {
        ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
        ("numpy._core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
    }

    def find_class(self, module, name):
        if (module, name) not in self._allowed:
            raise pickle.UnpicklingError(f"Unexpected CIFAR pickle global: {module}.{name}")
        return self._allowed[module, name]


def read_verified_batch(path, *, sha256, count=10000):
    """Decode an explicitly trusted, pinned CIFAR Python batch."""
    if not hmac.compare_digest(file_digest(path), sha256):
        raise ValueError("CIFAR batch digest mismatch")
    content = Path(path).read_bytes()
    if not any(op.name == "STOP" and pos == len(content) - 1
               for op, _, pos in pickletools.genops(content)):
        raise ValueError("Incomplete pickle or unexpected trailing bytes")
    batch = _CifarUnpickler(io.BytesIO(content), encoding="bytes").load()
    data, labels = batch[b"data"], np.asarray(batch[b"labels"])
    if (not isinstance(data, np.ndarray) or data.shape != (count, 3072) or data.dtype != np.uint8
            or labels.shape != (count,) or labels.dtype.kind not in "iu"
            or np.any((labels < 0) | (labels >= 10))):
        raise ValueError("Unexpected CIFAR batch schema")
    return data.reshape(count, 3, 32, 32).transpose(0, 2, 3, 1), labels
