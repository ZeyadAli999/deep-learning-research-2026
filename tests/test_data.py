import hashlib
import io
import pickle
import tarfile

import numpy as np
import pytest

from aie332 import data
from aie332.provenance import file_digest


def test_disjoint_stratified_split_and_train_only_statistics():
    labels = np.repeat(np.arange(4), 5)
    images = np.random.default_rng(7).integers(0, 256, (20, 32, 32, 3), dtype=np.uint8)
    split = data.training_split(labels, 2)
    assert split == data.training_split(labels.copy(), 2)
    assert split.sha256 == data.training_split(labels.copy(), 2).sha256
    assert not set(split.train) & set(split.validation)
    assert sorted(split.train + split.validation) == list(range(20))
    assert np.bincount(labels[list(split.validation)]).tolist() == [2] * 4
    baseline = data.channel_stats(images, split)
    images[list(split.validation)] = 0
    assert data.channel_stats(images, split) == baseline


def test_balanced_source_assignment_and_noise():
    ids = tuple(range(12))
    assignments = data.source_assignments(ids)
    assert assignments == data.source_assignments(ids[::-1])
    assert all(list(assignments.values()).count(condition) == 3 for condition in data.SOURCE_CONDITIONS)
    image = np.full((32, 32, 3), 120, dtype=np.uint8)
    for condition in data.SOURCE_CONDITIONS:
        first = data.source_image(image, 123, condition)
        assert first.dtype == np.uint8 and first.shape == image.shape
        assert np.array_equal(first, data.source_image(image, 123, condition))
        assert not np.array_equal(first, data.source_image(image, 124, condition))
    assert np.all(image == 120)


def test_duplicate_metadata_test_ids_and_severity(tmp_path):
    csv_text = "TestID,TrainID,Distance,Judgment\n1,1000,0.2,2\n"
    path = tmp_path / "duplicates.csv"
    content = csv_text.encode()
    path.write_bytes(content)
    blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    assert data.read_duplicate_metadata(path, blob) == csv_text
    with pytest.raises(ValueError, match="blob digest"):
        data.read_duplicate_metadata(path, "0" * 40)
    excluded = data.excluded_ids(csv_text, within_test=False, test_count=12)
    excluded |= data.excluded_ids(csv_text.replace("1000", "5"), within_test=True, test_count=12)
    ids = data.test_slice(excluded, test_count=12, subset=8, chunk_size=4)
    assert len(set(ids)) == 8 and not {1, 5} & set(ids)
    np.testing.assert_array_equal(data.corruption_rows(ids, 1, 12), ids)
    np.testing.assert_array_equal(data.corruption_rows(ids, 5, 12), np.asarray(ids) + 48)
    with pytest.raises(ValueError, match="severity"):
        data.corruption_rows(ids, 6, 12)
    original = np.arange(3)
    aligned = np.tile(original, 5)
    data.check_label_alignment(aligned, original)
    with pytest.raises(ValueError, match="align"):
        data.check_label_alignment(np.roll(aligned, 1), original)


def write_archive(path, members):
    with tarfile.open(path, "w") as archive:
        for name, kind in members:
            entry = tarfile.TarInfo(name)
            entry.type = kind
            if kind == tarfile.REGTYPE:
                entry.size = 1
                archive.addfile(entry, io.BytesIO(b"x"))
            else:
                archive.addfile(entry)


def test_safe_extract_and_verify_digest(tmp_path):
    archive, output = tmp_path / "fixture.tar", tmp_path / "output"
    write_archive(archive, [("input/batch", tarfile.REGTYPE)])
    with pytest.raises(ValueError, match="digest"):
        data.extract_allowed(archive, output, {"input/batch": 1}, sha256="wrong")
    data.extract_allowed(archive, output, {"input/batch": 1}, sha256=file_digest(archive))
    assert (output / "input" / "batch").read_bytes() == b"x"
    with pytest.raises(FileExistsError):
        data.extract_allowed(archive, output, {"input/batch": 1}, sha256=file_digest(archive))


@pytest.mark.parametrize("members", [
    [("../outside", tarfile.REGTYPE)],
    [("/outside", tarfile.REGTYPE)],
    [("batch", tarfile.SYMTYPE)],
    [("batch", tarfile.LNKTYPE)],
    [("batch", tarfile.CHRTYPE)],
    [("batch", tarfile.REGTYPE), ("BATCH", tarfile.REGTYPE)],
])
def test_invalid_members_leave_no_destination(tmp_path, members):
    archive, output = tmp_path / "fixture.tar", tmp_path / "output"
    write_archive(archive, members)
    with pytest.raises(ValueError):
        data.extract_allowed(archive, output, {"batch": 1}, sha256=file_digest(archive))
    assert not output.exists()
    assert not (tmp_path / "outside").exists()


def test_pinned_cifar_batch_and_memory_mapped_corruptions(tmp_path):
    batch = tmp_path / "batch"
    array = np.arange(2 * 3072, dtype=np.uint8).reshape(2, 3072)
    batch.write_bytes(pickle.dumps({b"data": array, b"labels": [2, 3]}, protocol=4))
    images, labels = data.read_verified_batch(batch, sha256=file_digest(batch), count=2)
    np.testing.assert_array_equal(images[:, :, :, 1], array[:, 1024:2048].reshape(2, 32, 32))
    np.testing.assert_array_equal(labels, [2, 3])
    path = tmp_path / "corruptions.npy"
    np.save(path, np.repeat(images, 5, axis=0))
    assert data.read_corruption(path, test_count=2).shape == (10, 32, 32, 3)
    with pytest.raises(ValueError, match="shape"):
        data.read_corruption(path, test_count=3)
