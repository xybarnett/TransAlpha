"""Exercise release downloads offline using only rows from the CSI 300 fixture."""

import hashlib
import io
import json
from importlib.resources import files

import pytest
from transalpha import download
from transalpha.cli import main
from transalpha.data import split_file


@pytest.mark.parametrize("market", ["csi300", "csi500"])
def test_release_scope(tmp_path, monkeypatch, market):
    def offline(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(download, "urlopen", offline)
    manifest = json.loads(files("transalpha").joinpath(market + ".json").read_text())
    assert manifest["execution"]["name"] == market + "-execution.h5"
    assert manifest["url"] == manifest["execution"]["url"]
    assert manifest["tag"] == "v0.8.0"
    assert manifest["url"].endswith("/" + manifest["tag"])
    assert len(manifest["files"]) == 3
    assert {name.split("_")[-1] for name in manifest["files"]} == {"train.h5", "val.h5", "test.h5"}
    for name, record in manifest["files"].items():
        assert name.startswith(market + "_")
        assert sum(p["size"] for p in record["parts"]) == record["size"]
        assert all(0 < p["size"] < 2**31 for p in record["parts"])
    with pytest.raises(SystemExit):
        main(["download", "--market", "csi1000", "--data", str(tmp_path)])
    with pytest.raises(SystemExit):
        main(["download", "--market", market, "--verify-only", "--data", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def describe(name, data):
    return {"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


@pytest.mark.parametrize("accept_range", [True, False])
def test_resume_real_split(market, tmp_path, monkeypatch, accept_range):
    source = split_file(market / "processed" / "csi300", "train")
    target = tmp_path / source.name
    raw = source.read_bytes()
    boundary = len(raw) // 2
    offset = len(raw) // 4
    record = describe(source.name, raw)
    record["parts"] = [describe("first", raw[:boundary]), describe("second", raw[boundary:])]
    partial = target.with_suffix(".h5.download")
    partial.write_bytes(raw[: boundary + offset])

    def respond(request, timeout):
        assert request.full_url.endswith("/second")
        assert request.get_header("Range") == f"bytes={offset}-"
        part = raw[boundary:]
        stream = io.BytesIO(part[offset:] if accept_range else part)
        stream.status = 206 if accept_range else 200
        stream.headers = {"Content-Range": f"bytes {offset}-{len(part) - 1}/{len(part)}"}
        return stream

    monkeypatch.setattr(download, "urlopen", respond)
    download.restore(target, "https://github.com/xybarnett/TransAlpha", record)
    assert not partial.exists()
    assert target.read_bytes() == raw


def test_reject_wrong_content(market, tmp_path):
    source = split_file(market / "processed" / "csi300", "test")
    raw = source.read_bytes()
    target = tmp_path / source.name
    partial = target.with_suffix(".h5.download")
    partial.write_bytes(raw)
    part = describe("test", raw)
    part["sha256"] = hashlib.sha256(raw[: len(raw) // 2]).hexdigest()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download.restore(target, "", {"parts": [part]})
    assert not target.exists() and partial.stat().st_size == 0


def test_execution_download_only(tmp_path, monkeypatch):
    from transalpha.config import data_root

    path = data_root() / "processed/csi300/execution.h5"
    if not path.is_file():
        pytest.skip("Requires the real CSI 300 execution grid")

    def serve(request, timeout):
        assert request.full_url.endswith("/v0.8.0/csi300-execution.h5")
        stream = path.open("rb")
        stream.status = 200
        return stream

    monkeypatch.setattr(download, "urlopen", serve)
    args = ["download", "--market", "csi300", "--data", str(tmp_path), "--split", "execution"]
    main(args)
    main([*args, "--verify-only"])
    assert list((tmp_path / "processed/csi300").iterdir()) == [
        tmp_path / "processed/csi300/execution.h5"
    ]
