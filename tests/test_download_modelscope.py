from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from training.download_modelscope import (
    DownloadError,
    RemoteFile,
    _safe_destination,
    _verify,
)


def test_remote_file_url_uses_file_revision() -> None:
    remote = RemoteFile(
        path="tokenizer/config file.json",
        size=3,
        sha256="a" * 64,
        revision="abc123",
    )
    assert remote.url == (
        "https://www.modelscope.cn/models/__REPO__/resolve/abc123/tokenizer/config%20file.json"
    )


def test_safe_destination_rejects_traversal(tmp_path: Path) -> None:
    assert _safe_destination(tmp_path, "weights/model.safetensors") == (
        tmp_path / "weights" / "model.safetensors"
    )
    with pytest.raises(DownloadError, match="unsafe"):
        _safe_destination(tmp_path, "../outside")
    with pytest.raises(DownloadError, match="unsafe"):
        _safe_destination(tmp_path, "/absolute")


def test_verify_checks_size_and_sha256(tmp_path: Path) -> None:
    payload = b"local-model-file"
    file_path = tmp_path / "model.bin"
    file_path.write_bytes(payload)
    remote = RemoteFile(
        path="model.bin",
        size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        revision="abc123",
    )

    assert _verify(file_path, remote)
    remote_wrong_size = RemoteFile(
        path="model.bin",
        size=len(payload) + 1,
        sha256=remote.sha256,
        revision="abc123",
    )
    assert not _verify(file_path, remote_wrong_size)
    remote_wrong_hash = RemoteFile(
        path="model.bin",
        size=len(payload),
        sha256="0" * 64,
        revision="abc123",
    )
    assert not _verify(file_path, remote_wrong_hash)
