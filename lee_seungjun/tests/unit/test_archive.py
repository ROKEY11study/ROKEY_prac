import pickle
from zipfile import ZipFile

import pytest

from data.zip_members import ZipMembers, open_archive


def test_archive_reads_preserve_manifest_index_and_name(tmp_path):
    path = tmp_path / "source.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("다른폴더/라벨.json", b"first")
        archive.writestr("다른폴더/영상.jpg", b"second")
    with open_archive(path) as archive:
        assert archive.namelist() == ["다른폴더/라벨.json", "다른폴더/영상.jpg"]

    reader = ZipMembers(tmp_path, capacity=1)
    try:
        assert reader.read(path.name, 1, "다른폴더/영상.jpg") == b"second"
        with pytest.raises(ValueError, match="ZIP index differs from manifest"):
            reader.read(path.name, 0, "다른폴더/영상.jpg")
        copy = pickle.loads(pickle.dumps(reader))
        try:
            assert not copy.handles
            assert copy.read(path.name, 0, "다른폴더/라벨.json") == b"first"
        finally:
            copy.close()
    finally:
        reader.close()


def test_zip_handle_limit_evicts_least_recent_archive(tmp_path):
    for name in ("first.zip", "second.zip"):
        with ZipFile(tmp_path / name, "w") as archive:
            archive.writestr("item", name)
    reader = ZipMembers(tmp_path, capacity=1)
    try:
        reader.read("first.zip", 0, "item")
        expired, _ = reader.handles["first.zip"]
        reader.read("second.zip", 0, "item")
        assert list(reader.handles) == ["second.zip"]
        assert expired.fp is None
    finally:
        reader.close()
