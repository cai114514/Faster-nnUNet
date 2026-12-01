#!/usr/bin/env python3
"""Reproduce the final check's `source_digest` from the judged commit.

The frozen judge (`bench/bench.py:tree_digest`) hashes the candidate tree as
sha256( for each file in sorted order: relative_path + sha256_hex(file) ),
skipping `.git`, `__pycache__`, `.pytest_cache`, `outputs`, `runs`, `figures` and `*.pyc`.
This script applies the same function to `git archive <commit>` and compares the
result with `results/final_check.json`.

Usage:
    python3 scripts/verify_source_digest.py [commit]      # default: tag rba-final-verified
"""
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TREE_SKIP = {".git", "__pycache__", ".pytest_cache", "outputs", "runs", "figures"}  # = bench/bench.py


def tree_digest_from_commit(commit: str) -> str:
    raw = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", commit],
                         check=True, capture_output=True).stdout
    files = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        for m in tar.getmembers():
            if not m.isfile():
                continue
            rel = Path(m.name)
            if any(part in TREE_SKIP for part in rel.parts) or rel.name.endswith(".pyc"):
                continue
            files[rel] = hashlib.sha256(tar.extractfile(m).read()).hexdigest()
    h = hashlib.sha256()
    for rel in sorted(files):  # same order as sorted(Path.rglob("*"))
        h.update(str(rel).encode())
        h.update(files[rel].encode())
    return h.hexdigest()


def main() -> int:
    commit = sys.argv[1] if len(sys.argv) > 1 else "rba-final-verified"
    recorded = json.loads((REPO / "results" / "final_check.json").read_text())["source_digest"]
    got = tree_digest_from_commit(commit)
    print(f"commit     {commit}")
    print(f"recomputed {got}")
    print(f"recorded   {recorded}  (results/final_check.json)")
    print("MATCH" if got == recorded else "MISMATCH")
    return 0 if got == recorded else 1


if __name__ == "__main__":
    sys.exit(main())
