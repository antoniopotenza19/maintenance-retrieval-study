"""Check that the repository contains only what is meant to be public.

    python scripts/check_public.py
    python scripts/check_public.py --terms /path/outside/the/repo/terms.txt
    python scripts/check_public.py --also paper/build/main.pdf

The scan covers every file Git would publish (tracked files, plus untracked
files that ``.gitignore`` does not exclude) and the Git metadata: authors,
committers, messages, branch and tag names. It reports

* paths outside the allowlist, assistant or editor configuration files;
* binary, archive, database, office and model files, and files over 1 MB;
* secrets (private keys, access tokens, passwords in assignments);
* absolute local paths and e-mail addresses other than allowed ones;
* any term of an optional private list (``--terms``), one term per line,
  matched as a whole word or phrase, case-insensitively. Keep that list outside the repository: it names
  what must not be published.

``--also`` adds files that are published outside Git, such as the compiled
report attached to a release. PDF metadata and text are read with
``pdfinfo``/``pdftotext`` when they are installed.

The exit status is 1 if anything is found. A clean run is necessary, not
sufficient: the files must still be reviewed by a person.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]

ALLOWED_TOP = {
    ".gitignore", "LICENSE", "LICENSE-docs", "README.md", "REPRODUCIBILITY.md", "CONTRIBUTING.md",
    "CITATION.cff", "PUBLIC_RELEASE.json", "pyproject.toml",
    "src", "tests", "experiments", "examples", "scripts", "docs", "paper",
}
ALLOWED_EMAIL = re.compile(r"@users\.noreply\.github\.com$|@example\.(com|org)$", re.I)
PUBLIC_IDENTITY = re.compile(r"^\d+\+[A-Za-z0-9-]+@users\.noreply\.github\.com$")

FORBIDDEN_NAMES = re.compile(
    r"(^|/)(AGENTS\.md|CLAUDE\.md|GEMINI\.md|\.claude|\.codex|\.cursor\w*|\.aider\w*|\.copilot\w*|\.continue|"
    r"\.env(\..*)?|\.venv|venv|node_modules|\.ipynb_checkpoints|\.DS_Store|Thumbs\.db|__pycache__)(/|$)",
    re.I,
)
FORBIDDEN_SUFFIX = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp", ".heic", ".ico",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".xlsm", ".ppt", ".pptx", ".odt", ".ods",
    ".zip", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".tar",
    ".db", ".sqlite", ".sqlite3", ".duckdb", ".parquet", ".feather", ".arrow", ".h5", ".hdf5",
    ".pkl", ".pickle", ".joblib", ".npy", ".npz", ".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".bin",
    ".enc", ".gpg", ".age", ".pem", ".key", ".p12", ".pfx", ".jks", ".log", ".bak", ".tmp", ".swp",
}
MAX_BYTES = 1_000_000

SECRETS: Sequence[Tuple[str, re.Pattern]] = (
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("GitHub token", re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b")),
    ("API key", re.compile(r"\b(sk-[A-Za-z0-9_-]{20,}|sk-ant-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{35})\b")),
    ("AWS key", re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("credential assignment", re.compile(
        r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key)\b\s*[:=]\s*['\"][^'\"\s]{6,}['\"]")),
    ("URL with credentials", re.compile(r"\b[a-z][a-z0-9+.-]*://[^/\s:@]+:[^/\s@]+@")),
)
LOCAL_PATH = re.compile(
    r"(/Users/[A-Za-z0-9._-]+|/home/[a-z_][a-z0-9_-]*/|[A-Za-z]:\\\\?Users\\\\?|/private/(tmp|var)/|/var/fold[e]rs/|"
    r"\bfile:/{3}|~/(Documents|Desktop|Downloads|Library)\b)"
)
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

Finding = Tuple[str, str, str]  # (where, kind, detail)


# ---------------------------------------------------------------------------- inputs
def git(*args: str) -> str:
    out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else ""


def publishable_files() -> List[str]:
    listed = git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
    return sorted(p for p in listed.split("\0") if p)


def load_terms(path: str) -> List[str]:
    terms = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            terms.append(line)
    return terms


# ---------------------------------------------------------------------------- checks
def check_path(rel: str) -> List[Finding]:
    out: List[Finding] = []
    top = rel.split("/", 1)[0]
    if top not in ALLOWED_TOP:
        out.append((rel, "path", "outside the allowlist"))
    if FORBIDDEN_NAMES.search(rel):
        out.append((rel, "path", "assistant, editor, environment or cache file"))
    if Path(rel).suffix.lower() in FORBIDDEN_SUFFIX:
        out.append((rel, "file type", Path(rel).suffix.lower()))
    return out


def check_text(where: str, text: str, terms: Sequence[str] = ()) -> List[Finding]:
    out: List[Finding] = []
    for name, rx in SECRETS:
        for m in rx.finditer(text):
            out.append((where, "secret", f"{name}: {m.group(0)[:12]}…"))
    for m in LOCAL_PATH.finditer(text):
        out.append((where, "local path", m.group(0)))
    for m in EMAIL.finditer(text):
        if not ALLOWED_EMAIL.search(m.group(0)):
            out.append((where, "e-mail", m.group(0)))
    for i, t in enumerate(terms):
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", text, re.I):
            out.append((where, "private term", f"term #{i + 1} of the private list"))
    return out


def check_file(rel: str, terms: Sequence[str]) -> List[Finding]:
    path = ROOT / rel
    out = check_path(rel)
    out.extend(check_text(rel + " (file name)", rel, terms))
    if not path.is_file():
        return out
    data = path.read_bytes()
    if len(data) > MAX_BYTES:
        out.append((rel, "size", f"{len(data)} bytes"))
    if b"\0" in data[:8192]:
        out.append((rel, "file type", "binary content"))
        return out
    out.extend(check_text(rel, data.decode("utf-8", errors="replace"), terms))
    return out


def check_extra(path: Path, terms: Sequence[str]) -> List[Finding]:
    """Files published outside Git (release assets)."""
    where = str(path.name)
    out: List[Finding] = []
    if path.suffix.lower() == ".pdf":
        texts = []
        for tool, args in (("pdfinfo", [str(path)]), ("pdftotext", [str(path), "-"])):
            if shutil.which(tool):
                texts.append(subprocess.run([tool, *args], capture_output=True, text=True).stdout)
            else:
                out.append((where, "not checked", f"{tool} is not installed"))
        texts.append(path.read_bytes().decode("latin-1"))  # raw metadata streams
        info = texts[0] if texts else ""
        for line in info.splitlines():
            key, _, value = line.partition(":")
            if key.strip() in {"Author", "Creator", "Subject", "Keywords"} and value.strip():
                out.append((where, "PDF metadata", f"{key.strip()}: {value.strip()} (review)"))
        for t in texts:
            out.extend(check_text(where, t, terms))
    else:
        out.extend(check_text(where, path.read_bytes().decode("utf-8", errors="replace"), terms))
    return sorted(set(out))


def check_git(terms: Sequence[str]) -> List[Finding]:
    out: List[Finding] = []
    log = git("log", "--all", "--format=%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%B%x1e")
    for record in filter(str.strip, log.split("\x1e")):
        sha, an, ae, cn, ce, body = (record.strip("\n").split("\x1f") + [""] * 6)[:6]
        where = f"commit {sha[:10]}"
        for who, email in ((an, ae), (cn, ce)):
            if not PUBLIC_IDENTITY.match(email):
                out.append((where, "git identity", f"{who} <{email}>"))
        out.extend(check_text(where + " message", body, terms))
        for m in re.finditer(r"(?im)^co-authored-by:.*", body):
            out.append((where, "git identity", f"co-author trailer: {m.group(0)[16:].strip()}"))
    refs = git("for-each-ref", "--format=%(refname)")
    for ref in refs.split():
        out.extend(check_text(f"ref {ref}", ref, terms))
    for key in ("user.email", "user.name"):
        value = git("config", "--get", key).strip()
        if key == "user.email" and value and not PUBLIC_IDENTITY.match(value):
            out.append(("git config", "git identity", f"{key} is not a GitHub no-reply address"))
    remotes = git("remote", "-v")
    out.extend(check_text("git remotes", remotes, terms))
    return out


def scan(files: Iterable[str], terms: Sequence[str] = (), extra: Iterable[Path] = (), with_git: bool = True) -> List[Finding]:
    findings: List[Finding] = []
    for rel in files:
        findings.extend(check_file(rel, terms))
    for p in extra:
        findings.extend(check_extra(p, terms))
    if with_git:
        findings.extend(check_git(terms))
    return findings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Confidentiality scan of the publishable files.")
    ap.add_argument("--terms", help="private list of terms that must not appear (kept outside the repository)")
    ap.add_argument("--also", nargs="*", default=[], help="extra files published outside Git, e.g. the report PDF")
    ap.add_argument("--no-git", action="store_true", help="skip the Git metadata")
    args = ap.parse_args(argv)

    if args.terms and ROOT.resolve() in Path(args.terms).resolve().parents:
        print("the private term list must live outside the repository", file=sys.stderr)
        return 2
    terms = load_terms(args.terms) if args.terms else []
    files = publishable_files()
    if not files:
        print("no publishable files found: is this a Git repository?", file=sys.stderr)
        return 2
    findings = scan(files, terms, [Path(p) for p in args.also], with_git=not args.no_git)
    for where, kind, detail in findings:
        print(f"{kind:14s} {where}: {detail}")
    print(f"\n{len(files)} files, {len(terms)} private terms, {len(args.also)} extra files: "
          f"{len(findings)} finding(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
