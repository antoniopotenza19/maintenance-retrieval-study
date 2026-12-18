"""The confidentiality scanner flags what it should and nothing in clean text."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_public", ROOT / "scripts" / "check_public.py")
check_public = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_public)


def kinds(text, terms=()):
    return {kind for _where, kind, _detail in check_public.check_text("x", text, terms)}


def test_clean_text_passes():
    assert kinds("replaced bearing on P-101, see docs/methodology.md") == set()


def test_secrets_are_flagged():
    # built at run time so that this file does not itself contain a token
    assert "secret" in kinds("token: " + "gh" + "p_" + "a1" * 20)
    assert "secret" in kinds("-----BEGIN " + "RSA PRIVATE KEY-----")
    assert "secret" in kinds("api_key = '" + "x" * 12 + "'")


def test_local_paths_and_emails_are_flagged():
    assert "local path" in kinds("/" + "Users/someone/project")
    assert "e-mail" in kinds("write to someone" + "@" + "company.com")
    assert kinds("1+bot" + "@" + "users.noreply.github.com") == set()


def test_private_terms_match_case_insensitively():
    assert "private term" in kinds("Report from ACME plant", ["acme"])
    assert kinds("Report from a plant", ["acme"]) == set()


def test_paths_outside_the_allowlist_and_binaries():
    assert check_public.check_path("data/external/x.json")
    assert check_public.check_path("docs/images/screen.png")
    assert check_public.check_path("src/.claude/settings.json")
    assert check_public.check_path("src/catalogue_retrieval/text.py") == []
