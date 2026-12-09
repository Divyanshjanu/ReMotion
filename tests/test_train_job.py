"""Unit tests for the cloud training job's storage helpers (no Azure needed: fake container client)."""
from datetime import datetime, timezone
from types import SimpleNamespace

from cloud.train_job import download, run_stamp, upload


class FakeContainer:
    def __init__(self, blobs=None):
        self.blobs = dict(blobs or {})

    def list_blobs(self, name_starts_with=""):
        return [SimpleNamespace(name=n) for n in self.blobs if n.startswith(name_starts_with)]

    def download_blob(self, name):
        return SimpleNamespace(readall=lambda: self.blobs[name])

    def upload_blob(self, name, data, overwrite=False):
        self.blobs[name] = data.read()


def test_download_keeps_structure_and_skips_other_prefixes(tmp_path):
    fake = FakeContainer({"raw/a.csv": b"1", "raw/sub/b.csv": b"2", "raw/": b"", "other/c.csv": b"3"})
    assert download(fake, "raw/", tmp_path) == 2
    assert (tmp_path / "a.csv").read_bytes() == b"1" and (tmp_path / "sub" / "b.csv").read_bytes() == b"2"
    assert not (tmp_path / "c.csv").exists()


def test_upload_only_existing_files(tmp_path):
    present = tmp_path / "model.tflite"
    present.write_bytes(b"x")
    fake = FakeContainer()
    names = upload(fake, "runs/1", [present, tmp_path / "missing.md"])
    assert names == ["runs/1/model.tflite"] and fake.blobs["runs/1/model.tflite"] == b"x"


def test_run_stamp_is_sortable_utc():
    assert run_stamp(datetime(2026, 12, 9, 2, 5, 7, tzinfo=timezone.utc)) == "20261209-020507"


def test_git_commit_from_env(monkeypatch):
    from model.tracking import git_commit
    monkeypatch.setenv("GIT_COMMIT", "fc5efeb87ccea121")
    assert git_commit() == "fc5efeb"
