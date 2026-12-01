#!/usr/bin/env python3
"""
Download and SHA256-verify Medical Segmentation Decathlon (MSD) Task09_Spleen
with multi-threaded HTTP Range requests and resume support.

All sources serve byte-identical official MSD archives (CC-BY-SA 4.0):
  - s3        : https://msd-for-monai.s3-us-west-2.amazonaws.com/<file>
  - hf        : https://huggingface.co/datasets/Novel-BioMedAI/Medical_Segmentation_Decathlon/resolve/main/<file>
  - hf-mirror : https://hf-mirror.com/datasets/Novel-BioMedAI/Medical_Segmentation_Decathlon/resolve/main/<file>
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

FILES = {
    "Task09_Spleen.tar": (
        1610352640,
        "dfeba347daae4fb08c38f4d243ab606b28b91b206ffc445ec55c35489fa65e60",
    ),
    "Task04_Hippocampus.tar": (
        28425216,
        "282d808a3e84e5a52f090d9dd4c0b0057b94a6bd51ad41569aef5ff303287771",
    ),
    "Task02_Heart.tar": (
        455721472,
        "4277dc6dfe100142aa8060e895f6ff0f81c5b733703ea250bd294df8f820bcba",
    ),
}


def build_url(source: str, filename: str) -> tuple[str, list[str]]:
    repo = "Novel-BioMedAI/Medical_Segmentation_Decathlon"
    if source == "s3":
        return f"https://msd-for-monai.s3-us-west-2.amazonaws.com/{filename}", []
    if source == "hf":
        return f"https://huggingface.co/datasets/{repo}/resolve/main/{filename}", []
    if source == "hf-mirror":
        return (
            f"https://hf-mirror.com/datasets/{repo}/resolve/main/{filename}",
            ["--noproxy", "*"],
        )
    raise ValueError(f"Unknown source: {source}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def download_chunk(url: str, extra_curl: list[str], start: int, end: int, retries: int = 6) -> bytes:
    expected = end - start + 1
    for attempt in range(1, retries + 1):
        cmd = [
            "curl", "-fL", "-sS",
            "--connect-timeout", "15",
            "--max-time", "90",
            "-r", f"{start}-{end}",
            *extra_curl,
            url,
        ]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode == 0 and len(proc.stdout) == expected:
            return proc.stdout
        time.sleep(min(2 * attempt, 8))
    raise RuntimeError(f"Chunk {start}-{end} failed after {retries} attempts from {url}")


def fetch_one(
    out_dir: Path,
    filename: str,
    size: int,
    expected_sha: str,
    source: str,
    workers: int,
    chunk_mb: int,
) -> None:
    target = out_dir / filename
    state_path = out_dir / f".{filename}.chunks.json"

    if target.exists() and target.stat().st_size == size:
        actual = sha256_file(target)
        if actual == expected_sha:
            print(f"[SKIP] {filename}: already present and SHA256 verified ({actual[:16]}...)")
            return

    url, extra_curl = build_url(source, filename)
    chunk_size = chunk_mb * 1024 * 1024
    ranges = [(s, min(s + chunk_size - 1, size - 1)) for s in range(0, size, chunk_size)]

    done_chunks: set[int] = set()
    if state_path.exists() and target.exists() and target.stat().st_size == size:
        try:
            saved = json.loads(state_path.read_text())
            if saved.get("chunk_size") == chunk_size and saved.get("size") == size:
                done_chunks = set(saved.get("done", []))
        except Exception:
            done_chunks = set()

    fd = os.open(str(target), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        os.ftruncate(fd, size)
        todo = [idx for idx in range(len(ranges)) if idx not in done_chunks]
        print(
            f"[FETCH] {filename} ({size / 1024 / 1024:.1f} MB) via {source} "
            f"| workers={workers} | chunks={len(todo)}/{len(ranges)}",
            flush=True,
        )
        t0 = time.time()
        downloaded_now = 0

        with ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {
                ex.submit(download_chunk, url, extra_curl, ranges[idx][0], ranges[idx][1]): idx
                for idx in todo
            }
            completed_since_save = 0
            for fut in as_completed(fut_map):
                idx = fut_map[fut]
                data = fut.result()
                start, _ = ranges[idx]
                os.pwrite(fd, data, start)
                done_chunks.add(idx)
                downloaded_now += len(data)
                completed_since_save += 1
                if completed_since_save >= 4 or len(done_chunks) == len(ranges):
                    state_path.write_text(
                        json.dumps(
                            {
                                "file": filename,
                                "size": size,
                                "chunk_size": chunk_size,
                                "done": sorted(done_chunks),
                            }
                        )
                    )
                    completed_since_save = 0
                if len(done_chunks) % max(1, len(ranges) // 10) == 0 or len(done_chunks) == len(ranges):
                    elapsed = max(time.time() - t0, 1e-6)
                    spd = downloaded_now / elapsed / 1024 / 1024
                    pct = 100.0 * len(done_chunks) / len(ranges)
                    print(
                        f"  -> {filename}: {len(done_chunks)}/{len(ranges)} ({pct:.1f}%) "
                        f"| {spd:.2f} MB/s | {elapsed:.1f}s",
                        flush=True,
                    )
    finally:
        os.close(fd)

    actual = sha256_file(target)
    if actual != expected_sha:
        raise RuntimeError(f"SHA256 mismatch for {filename}: expected {expected_sha}, got {actual}")
    print(f"[OK] {filename}: SHA256 verified ({actual})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and verify MSD dataset archive(s).")
    parser.add_argument("--out-dir", default="./data/raw_tars", help="Output directory for tar archives")
    parser.add_argument("--source", choices=["s3", "hf", "hf-mirror"], default="s3")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--chunk-mb", type=int, default=2)
    parser.add_argument(
        "--files",
        nargs="+",
        default=["Task09_Spleen.tar"],
        choices=list(FILES.keys()),
        help="Archive(s) to download (default: Task09_Spleen.tar)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in args.files:
        size, sha = FILES[fn]
        fetch_one(out_dir, fn, size, sha, args.source, args.workers, args.chunk_mb)


if __name__ == "__main__":
    main()
