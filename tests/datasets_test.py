"""Tests of the download of example recordings. Only the last one uses the network."""

import io
from http.client import IncompleteRead
from pathlib import Path

import pytest

from clampsuite import datasets, sample_data


class FakeGin:
    """Answers with the url as content, after ``failures`` errors."""

    def __init__(self, failures=0, error: Exception | None = None):
        self.failures = failures
        self.error = error or TimeoutError()
        self.urls = []

    def __call__(self, url, timeout):
        self.urls.append(url)
        if len(self.urls) <= self.failures:
            raise self.error
        return io.BytesIO(url.encode())


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(datasets.time, "sleep", lambda _: None)
    return tmp_path


def use(monkeypatch, gin):
    monkeypatch.setattr(datasets.request, "urlopen", gin)
    return gin


def test_downloads_every_file_once(home, monkeypatch):
    gin = use(monkeypatch, FakeGin())
    paths = sample_data("msn_mepsc")
    folder = home / ".clampsuite" / "msn_mepsc"
    assert paths == [folder / f"AD0_{i}.mat" for i in range(61, 71)]
    url = f"{datasets.GIN_URL}/ScanImage/msn_mepsc/AD0_61.mat"
    assert paths[0].read_text() == url
    assert sample_data("msn_mepsc") == paths
    assert len(gin.urls) == 10
    assert sorted(folder.iterdir()) == sorted(paths)


def test_other_files_come_last(home, monkeypatch):
    use(monkeypatch, FakeGin())
    suffixes = [path.suffix for path in sample_data("chirp")]
    assert suffixes == [".abf", ".abf", ".atf"]


@pytest.mark.parametrize("error", [TimeoutError(), IncompleteRead(b"")])
def test_retries(home, monkeypatch, error):
    use(monkeypatch, FakeGin(2, error))
    (path,) = datasets.download_files("ABF/chirp", ["a.abf"])
    assert path.exists()


def test_failed_download_leaves_no_file(home, monkeypatch):
    use(monkeypatch, FakeGin(3))
    with pytest.raises(RuntimeError, match=r"a\.abf after 3 attempts"):
        datasets.download_files("ABF/chirp", ["a.abf"])
    assert list((home / ".clampsuite" / "chirp").iterdir()) == []


def test_unknown_name(home):
    with pytest.raises(ValueError, match="No sample data 'mepsc', only .*msn_mepsc"):
        sample_data("mepsc")


def test_docstring_lists_every_set():
    assert sample_data.__doc__ is not None
    for name in datasets._DATASETS:
        assert f"``{name}``" in sample_data.__doc__


@pytest.mark.network
def test_real_download(home):
    (path,) = datasets.download_files("ScanImage/msn_mepsc", ["AD0_61.mat"])
    assert path.read_bytes().startswith(b"MATLAB")
