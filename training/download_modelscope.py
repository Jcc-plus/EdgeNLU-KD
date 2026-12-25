"""Download a pinned ModelScope snapshot with resumable transfers and SHA-256 checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

MODELSCOPE_HOST = "https://www.modelscope.cn"


class DownloadError(RuntimeError):
    """Raised when metadata, transfer, size, or checksum verification fails."""


@dataclass(frozen=True, slots=True)
class RemoteFile:
    path: str
    size: int
    sha256: str
    revision: str

    @property
    def url(self) -> str:
        encoded_path = quote(self.path, safe="/")
        return (
            f"{MODELSCOPE_HOST}/models/__REPO__/resolve/"
            f"{quote(self.revision, safe='')}/{encoded_path}"
        )


def _run_curl_json(url: str, *, timeout: int = 60) -> dict[str, Any]:
    command = [
        "curl",
        "--location",
        "--fail",
        "--silent",
        "--show-error",
        "--retry",
        "8",
        "--retry-all-errors",
        "--retry-delay",
        "2",
        "--max-time",
        str(timeout),
        url,
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise DownloadError(f"metadata request failed: {completed.stderr.strip()}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise DownloadError(f"metadata response is not JSON: {exc}") from exc
    if not isinstance(payload, dict) or not payload.get("Success") or payload.get("Code") != 200:
        raise DownloadError(f"ModelScope returned an error: {payload}")
    return payload


def fetch_model_files(repo_id: str, revision: str = "master") -> list[RemoteFile]:
    api_url = (
        f"{MODELSCOPE_HOST}/api/v1/models/{repo_id}/repo/files"
        f"?Revision={quote(revision)}&Recursive=True"
    )
    payload = _run_curl_json(api_url)
    raw_files = payload.get("Data", {}).get("Files")
    if not isinstance(raw_files, list) or not raw_files:
        raise DownloadError("ModelScope response contains no files")

    files: list[RemoteFile] = []
    for raw in raw_files:
        if not isinstance(raw, dict):
            raise DownloadError("ModelScope file entry is not an object")
        path = raw.get("Path")
        size = raw.get("Size")
        sha256 = raw.get("Sha256")
        file_revision = raw.get("Revision")
        if (
            not isinstance(path, str)
            or not isinstance(size, int)
            or size < 0
            or not isinstance(sha256, str)
            or len(sha256) != 64
            or not isinstance(file_revision, str)
        ):
            raise DownloadError(f"invalid ModelScope file entry: {raw}")
        files.append(RemoteFile(path=path, size=size, sha256=sha256, revision=file_revision))
    return sorted(files, key=lambda item: item.path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _verify(path: Path, remote: RemoteFile) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == remote.size
        and _sha256_file(path) == remote.sha256.lower()
    )


def _safe_destination(output_dir: Path, remote_path: str) -> Path:
    pure_path = PurePosixPath(remote_path)
    if pure_path.is_absolute() or ".." in pure_path.parts or not pure_path.parts:
        raise DownloadError(f"unsafe remote path: {remote_path!r}")
    return output_dir.joinpath(*pure_path.parts)


def _download_file(
    repo_id: str,
    remote: RemoteFile,
    destination: Path,
    *,
    retries: int,
    connections: int,
    chunk_bytes: int,
) -> None:
    if _verify(destination, remote):
        print(f"SKIP verified {remote.path}", flush=True)
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size == remote.size:
        destination.unlink()
    url = remote.url.replace("__REPO__", repo_id)
    if connections > 1 and remote.size >= chunk_bytes * 2:
        _download_file_parallel(
            url,
            remote,
            destination,
            retries=retries,
            connections=connections,
            chunk_bytes=chunk_bytes,
        )
        return

    for attempt in range(1, retries + 1):
        command = [
            "curl",
            "--location",
            "--fail",
            "--show-error",
            "--connect-timeout",
            "30",
            "--speed-time",
            "120",
            "--speed-limit",
            "1024",
            "--continue-at",
            "-",
            "--output",
            str(destination),
            url,
        ]
        print(
            f"DOWNLOAD attempt={attempt}/{retries} {remote.path} size={remote.size}",
            flush=True,
        )
        completed = subprocess.run(command, check=False)
        if completed.returncode in {0, 33} and _verify(destination, remote):
            print(f"VERIFIED {remote.path}", flush=True)
            return
        actual_size = destination.stat().st_size if destination.exists() else None
        print(
            f"RETRY {remote.path} curl_exit={completed.returncode} actual_size={actual_size}",
            file=sys.stderr,
            flush=True,
        )
        if destination.is_file() and destination.stat().st_size > remote.size:
            destination.unlink()
        time.sleep(min(10, attempt * 2))

    if destination.is_file():
        actual_hash = _sha256_file(destination)
        actual_size = destination.stat().st_size
    else:
        actual_hash = None
        actual_size = None
    raise DownloadError(
        f"download verification failed for {remote.path}: "
        f"expected size={remote.size} sha256={remote.sha256}, "
        f"actual size={actual_size} sha256={actual_hash}"
    )


def _download_chunk(
    url: str,
    part_path: Path,
    *,
    start: int,
    end: int,
    retries: int,
    label: str,
) -> Path:
    expected_size = end - start + 1
    part_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        current_size = part_path.stat().st_size if part_path.exists() else 0
        if current_size == expected_size:
            return part_path
        if current_size > expected_size:
            part_path.unlink()
            current_size = 0
        request_start = start + current_size
        command = [
            "curl",
            "--location",
            "--fail",
            "--silent",
            "--show-error",
            "--connect-timeout",
            "30",
            "--speed-time",
            "120",
            "--speed-limit",
            "1024",
            "--range",
            f"{request_start}-{end}",
            url,
        ]
        mode = "ab" if current_size else "wb"
        with part_path.open(mode) as output:
            completed = subprocess.run(command, check=False, stdout=output, stderr=subprocess.PIPE)
        actual_size = part_path.stat().st_size if part_path.exists() else 0
        if completed.returncode == 0 and actual_size == expected_size:
            return part_path
        print(
            f"RETRY chunk {label} attempt={attempt}/{retries} "
            f"curl_exit={completed.returncode} bytes={actual_size}/{expected_size} "
            f"stderr={completed.stderr.decode(errors='replace').strip()}",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(min(10, attempt * 2))
    raise DownloadError(f"chunk download failed for {label}")


def _download_file_parallel(
    url: str,
    remote: RemoteFile,
    destination: Path,
    *,
    retries: int,
    connections: int,
    chunk_bytes: int,
) -> None:
    if destination.exists():
        destination.unlink()
    parts_dir = destination.parent / f".{destination.name}.parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    chunk_count = math.ceil(remote.size / chunk_bytes)
    ranges = [
        (index, index * chunk_bytes, min(remote.size - 1, (index + 1) * chunk_bytes - 1))
        for index in range(chunk_count)
    ]
    print(
        f"PARALLEL {remote.path} chunks={chunk_count} connections={connections} "
        f"chunk_bytes={chunk_bytes}",
        flush=True,
    )

    part_paths: dict[int, Path] = {}
    with ThreadPoolExecutor(max_workers=connections) as executor:
        future_map = {}
        for index, start, end in ranges:
            part_path = parts_dir / f"{index:05d}_{start}_{end}.part"
            part_paths[index] = part_path
            future = executor.submit(
                _download_chunk,
                url,
                part_path,
                start=start,
                end=end,
                retries=retries,
                label=f"{remote.path}[{start}-{end}]",
            )
            future_map[future] = (index, start, end)
        completed_count = 0
        for future in as_completed(future_map):
            index, start, end = future_map[future]
            future.result()
            completed_count += 1
            print(
                f"CHUNK {completed_count}/{chunk_count} {remote.path} [{start}-{end}]",
                flush=True,
            )

    assembling = destination.with_name(destination.name + ".assembling")
    with assembling.open("wb") as output:
        for index in range(chunk_count):
            with part_paths[index].open("rb") as source:
                while buffer := source.read(8 * 1024 * 1024):
                    output.write(buffer)
    if not _verify(assembling, remote):
        raise DownloadError(f"assembled file failed verification: {remote.path}")
    os.replace(assembling, destination)
    for part_path in part_paths.values():
        part_path.unlink(missing_ok=True)
    parts_dir.rmdir()
    print(f"VERIFIED {remote.path}", flush=True)


def download_snapshot(
    repo_id: str,
    output_dir: Path,
    *,
    revision: str = "master",
    retries: int = 8,
    connections: int = 8,
    chunk_mib: int = 128,
    verify_only: bool = False,
) -> dict[str, Any]:
    if retries < 1 or connections < 1 or chunk_mib < 1:
        raise DownloadError("retries, connections, and chunk-mib must all be positive")
    files = fetch_model_files(repo_id, revision=revision)
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "source": "modelscope",
        "host": MODELSCOPE_HOST,
        "repo_id": repo_id,
        "revision": revision,
        "metadata_fetched_at_utc": datetime.now(UTC).isoformat(),
        "total_bytes": sum(item.size for item in files),
        "files": [
            {
                "path": item.path,
                "size": item.size,
                "sha256": item.sha256,
                "file_revision": item.revision,
            }
            for item in files
        ],
    }
    (output_dir / "modelscope_snapshot.json").write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    for remote in files:
        destination = _safe_destination(output_dir, remote.path)
        if verify_only:
            if not _verify(destination, remote):
                raise DownloadError(f"verify-only failed for {remote.path}")
            print(f"SKIP verified {remote.path}", flush=True)
        else:
            _download_file(
                repo_id,
                remote,
                destination,
                retries=retries,
                connections=connections,
                chunk_bytes=chunk_mib * 1024 * 1024,
            )
    return snapshot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--revision", default="master")
    parser.add_argument("--retries", type=int, default=8)
    parser.add_argument("--connections", type=int, default=8)
    parser.add_argument("--chunk-mib", type=int, default=128)
    parser.add_argument("--verify-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        snapshot = download_snapshot(
            args.repo_id,
            args.output_dir,
            revision=args.revision,
            retries=args.retries,
            connections=args.connections,
            chunk_mib=args.chunk_mib,
            verify_only=args.verify_only,
        )
    except (DownloadError, OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(
        json.dumps(
            {
                "repo_id": snapshot["repo_id"],
                "revision": snapshot["revision"],
                "total_bytes": snapshot["total_bytes"],
                "files": len(snapshot["files"]),
                "output_dir": str(args.output_dir),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
