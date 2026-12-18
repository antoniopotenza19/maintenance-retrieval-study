"""Write PUBLIC_RELEASE.json: the list of published files with SHA-256 and size.

    python scripts/release_manifest.py            # write the manifest
    python scripts/release_manifest.py --check    # verify the files against it

The list is what Git would publish (tracked files plus untracked files that
``.gitignore`` does not exclude), minus the manifest itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "PUBLIC_RELEASE.json"


def files() -> list:
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                         capture_output=True, text=True, check=True).stdout
    return sorted(p for p in out.split("\0") if p and p != MANIFEST.name)


def entry(rel: str) -> dict:
    data = (ROOT / rel).read_bytes()
    return {"path": rel, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    current = [entry(f) for f in files()]
    if args.check:
        stored = json.loads(MANIFEST.read_text())["files"]
        if stored != current:
            a = {e["path"]: e for e in stored}
            b = {e["path"]: e for e in current}
            for p in sorted(set(a) | set(b)):
                if a.get(p) != b.get(p):
                    print(f"differs: {p}")
            return 1
        print(f"{len(current)} files match {MANIFEST.name}")
        return 0
    manifest = {
        "format": "public_release_v2",
        "name": "maintenance-retrieval-study",
        "version": "1.0.0",
        "git_history_included": False,
        "industrial_data_included": False,
        "external_datasets_included": False,
        "files": current,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {MANIFEST.name}: {len(current)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
