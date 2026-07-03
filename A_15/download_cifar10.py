import concurrent.futures
import hashlib
import math
import os
import tarfile
import time
import urllib.request
from pathlib import Path


URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
EXPECTED_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
EXPECTED_SIZE = 170_498_071

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / ".keras" / "datasets"
ARCHIVE = DATASET_DIR / "cifar-10-python.tar.gz"
PARTS_DIR = DATASET_DIR / "cifar10_parts"
EXTRACT_DIR = DATASET_DIR / "cifar-10-batches-py-target"

CHUNK_SIZE = 4 * 1024 * 1024
WORKERS = 8


def head_size():
    req = urllib.request.Request(URL, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers["Content-Length"])


def download_range(index, start, end):
    part_path = PARTS_DIR / f"part_{index:04d}.bin"
    expected = end - start + 1
    if part_path.exists() and part_path.stat().st_size == expected:
        return index, expected, "cached"

    headers = {"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"}
    last_error = None
    for attempt in range(1, 8):
        tmp_path = part_path.with_suffix(".tmp")
        try:
            req = urllib.request.Request(URL, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", resp.getcode())
                if status != 206:
                    raise RuntimeError(f"server returned HTTP {status}, expected 206")
                with open(tmp_path, "wb") as out:
                    while True:
                        block = resp.read(256 * 1024)
                        if not block:
                            break
                        out.write(block)

            size = tmp_path.stat().st_size
            if size != expected:
                raise RuntimeError(f"part size {size}, expected {expected}")
            os.replace(tmp_path, part_path)
            return index, expected, "downloaded"
        except Exception as exc:
            last_error = exc
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
            time.sleep(min(20, attempt * 2))

    raise RuntimeError(f"part {index} failed: {last_error}")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)

    size = head_size()
    if size != EXPECTED_SIZE:
        raise RuntimeError(f"unexpected remote size {size}, expected {EXPECTED_SIZE}")

    chunks = []
    for index in range(math.ceil(size / CHUNK_SIZE)):
        start = index * CHUNK_SIZE
        end = min(size - 1, start + CHUNK_SIZE - 1)
        chunks.append((index, start, end))

    print(f"Downloading CIFAR-10: {size / (1024 * 1024):.1f} MB in {len(chunks)} parts")

    completed = 0
    bytes_done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(download_range, *chunk) for chunk in chunks]
        for future in concurrent.futures.as_completed(futures):
            index, part_bytes, status = future.result()
            completed += 1
            bytes_done += part_bytes
            pct = bytes_done * 100 / size
            print(f"{completed:03d}/{len(chunks)} parts {pct:6.2f}% - part {index:04d} {status}", flush=True)

    tmp_archive = ARCHIVE.with_suffix(".tmp")
    with open(tmp_archive, "wb") as out:
        for index, _, _ in chunks:
            part_path = PARTS_DIR / f"part_{index:04d}.bin"
            with open(part_path, "rb") as part:
                while True:
                    block = part.read(1024 * 1024)
                    if not block:
                        break
                    out.write(block)

    actual_sha = sha256_file(tmp_archive)
    if actual_sha != EXPECTED_SHA256:
        raise RuntimeError(f"SHA-256 mismatch: {actual_sha}")

    os.replace(tmp_archive, ARCHIVE)
    print(f"Verified archive: {ARCHIVE}")

    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        tar.extractall(EXTRACT_DIR)
    print(f"Extracted dataset: {EXTRACT_DIR}")


if __name__ == "__main__":
    main()
