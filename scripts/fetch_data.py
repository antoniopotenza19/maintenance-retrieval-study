"""Download the public datasets used in the study and verify them.

The files are fetched from the official repositories at a pinned commit and
checked against SHA-256 digests. They are written to ``data/external/``,
which is not versioned: this repository does not redistribute them. Read and
respect the licence of each dataset before use.

    python scripts/fetch_data.py            # download and verify
    python scripts/fetch_data.py --check    # verify an existing copy only
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCES = {
    "clinc150": {
        "repository": "https://github.com/clinc/oos-eval",
        "commit": "828f8093932c8fe6ca7936c3d2e52903b1c523de",
        "licence": "CC BY 3.0",
        "files": {
            "data/data_full.json": "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
            "LICENSE": "e6bc9e9c474700b708f568bac9e5a8a9bcb2b1dad53442f5ba449fcb848b8e76",
        },
    },
    "maintie": {
        "repository": "https://github.com/nlp-tlp/maintie",
        "commit": "825e7710e4129598da997276a38b3cb40b200bc2",
        "licence": "MIT",
        "files": {
            "data/gold_release.json": "ef811cf4ffd0c90e6a13b1369e24e9d1d08f9a294d873ab4fb1a580096d7d6e0",
            "SCHEME.md": "5fe24b49a2dc14309db17f9314883f5481c76ebed8785b9bd5fe15e93d97cf73",
            "LICENSE.md": "a406579cd136771c705c521db86ca7d60a6f3de7c9b5460e6193a2df27861bde",
        },
    },
}


def raw_url(repository: str, commit: str, path: str) -> str:
    owner_repo = repository.removeprefix("https://github.com/") if hasattr(str, "removeprefix") else repository[len("https://github.com/"):]
    return f"https://raw.githubusercontent.com/{owner_repo}/{commit}/{path}"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fetch and verify the public datasets.")
    ap.add_argument("--dest", default=str(ROOT / "data" / "external"))
    ap.add_argument("--check", action="store_true", help="only verify the files already present")
    args = ap.parse_args(argv)
    dest = Path(args.dest)
    failures = 0
    for name, src in SOURCES.items():
        print(f"{name}: {src['repository']} @ {src['commit'][:12]} ({src['licence']})")
        for rel, expected in src["files"].items():
            target = dest / name / rel
            if not args.check:
                target.parent.mkdir(parents=True, exist_ok=True)
                url = raw_url(src["repository"], src["commit"], rel)
                with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 - fixed https URL
                    target.write_bytes(resp.read())
            ok = target.exists() and digest(target) == expected
            failures += not ok
            print(f"  {'ok  ' if ok else 'FAIL'} {rel}")
    if failures:
        print(f"{failures} file(s) missing or with an unexpected digest", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
