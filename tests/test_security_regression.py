"""Security, secret-hygiene, SSRF loopback, and media-guardrail regression tests."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

import advanced_rag_utils

REPO_ROOT = Path(__file__).resolve().parents[1]

MAX_MEDIA_BYTES = 2 * 1024 * 1024  # 2 MB

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
    "generated-diagrams",
}

BINARY_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".mp4",
    ".mov",
    ".zip",
    ".gz",
    ".whl",
    ".pyc",
}

AWS_ACCESS_KEY_PATTERN = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
PEM_PRIVATE_KEY_PATTERN = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")
KB_ID_FILE_READ_PATTERN = re.compile(r"""open\s*\(\s*['"][^'"]*kb_id\.txt['"]""")

REQUIRED_ENV_EXAMPLE_VARS = (
    "STRANDS_MODEL_PRESET",
    "OLLAMA_HOST",
    "OLLAMA_MODEL",
    "MLX_BASE_URL",
    "MLX_MODEL",
    "BEDROCK_KB_ID",
    "KNOWLEDGE_BASE_ID",
    "AWS_DEFAULT_REGION",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "LANGFUSE_HOST",
)

SENSITIVE_ENV_KEY_TOKENS = (
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "API_KEY",
    "PRIVATE_KEY",
    "ACCESS_KEY",
    "PUBLIC_KEY",
    "ACCOUNT_ID",
    "KB_ID",
    "KNOWLEDGE_BASE_ID",
)

ALLOWED_PLACEHOLDER_PREFIXES = (
    "your-",
    "your_",
    "<",
    "replace-",
    "placeholder",
    "changeme",
    "example",
)


def _iter_repo_files(*, include_untracked: bool = True) -> list[Path]:
    """Return existing repository files using git ls-files with a safe walk fallback."""
    cmd = ["git", "ls-files", "--cached"]
    if include_untracked:
        cmd.extend(["--others", "--exclude-standard"])

    result = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        files: list[Path] = []
        for rel in result.stdout.splitlines():
            rel = rel.strip()
            if not rel:
                continue
            path = REPO_ROOT / rel
            if path.is_file():
                files.append(path)
        return files

    walked: list[Path] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(part in EXCLUDED_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        walked.append(path)
    return walked


def _is_under_tests(path: Path) -> bool:
    rel_parts = path.relative_to(REPO_ROOT).parts
    return bool(rel_parts) and rel_parts[0] == "tests"


# ---------------------------------------------------------------------------
# 1. kb_id.txt removal & .gitignore coverage
# ---------------------------------------------------------------------------


def test_kb_id_txt_absent_and_gitignored() -> None:
    """kb_id.txt must not exist at repo root and must be ignored by git."""
    assert not (REPO_ROOT / "kb_id.txt").exists(), "kb_id.txt must remain removed from repo root"

    gitignore_path = REPO_ROOT / ".gitignore"
    assert gitignore_path.exists(), ".gitignore must exist at repo root"
    entries = {
        line.strip()
        for line in gitignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert "kb_id.txt" in entries, "kb_id.txt must be listed in .gitignore"
    assert ".env" in entries, ".env must be listed in .gitignore"


# ---------------------------------------------------------------------------
# 2. .env.example completeness & zero real secrets
# ---------------------------------------------------------------------------


def test_env_example_documents_required_vars_without_real_secrets() -> None:
    """Verify .env.example exists, lists key env vars, and contains no real secrets."""
    env_example = REPO_ROOT / ".env.example"
    assert env_example.exists(), ".env.example must exist at repo root"

    content = env_example.read_text(encoding="utf-8")
    assert not AWS_ACCESS_KEY_PATTERN.search(content), ".env.example contains an AWS access key"
    assert not PEM_PRIVATE_KEY_PATTERN.search(content), ".env.example contains a PEM private key"

    parsed: dict[str, str] = {}
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        parsed[key.strip()] = value.strip().strip('"').strip("'")

    missing = [var for var in REQUIRED_ENV_EXAMPLE_VARS if var not in parsed]
    assert not missing, f".env.example is missing required env vars: {missing}"

    for key, value in parsed.items():
        if any(token in key for token in SENSITIVE_ENV_KEY_TOKENS):
            if value:
                lower_val = value.lower()
                is_placeholder = lower_val.startswith(ALLOWED_PLACEHOLDER_PREFIXES) or (
                    lower_val.endswith(">") and lower_val.startswith("<")
                )
                assert is_placeholder, (
                    f"Sensitive key {key!r} in .env.example must be blank or a clear placeholder, "
                    f"got {value!r}"
                )


# ---------------------------------------------------------------------------
# 3. Repository-wide secret & legacy kb_id.txt read regression scan
# ---------------------------------------------------------------------------


def test_repo_contains_zero_aws_keys_or_pem_private_keys() -> None:
    """Scan repository files for accidental AWS access keys or PEM private keys."""
    aws_hits: list[str] = []
    pem_hits: list[str] = []

    for path in _iter_repo_files():
        if _is_under_tests(path) or path.suffix.lower() in BINARY_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = str(path.relative_to(REPO_ROOT))
        if AWS_ACCESS_KEY_PATTERN.search(text):
            aws_hits.append(rel)
        if PEM_PRIVATE_KEY_PATTERN.search(text):
            pem_hits.append(rel)

    assert not aws_hits, f"Found AWS Access Key ID pattern in: {aws_hits}"
    assert not pem_hits, f"Found PEM private key header in: {pem_hits}"


def test_repo_contains_zero_hardcoded_kb_id_txt_reads() -> None:
    """Ensure no non-test source file or notebook opens kb_id.txt directly."""
    offenders: list[str] = []

    for path in _iter_repo_files():
        if _is_under_tests(path) or path.suffix.lower() in BINARY_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if KB_ID_FILE_READ_PATTERN.search(text):
            offenders.append(str(path.relative_to(REPO_ROOT)))

    assert not offenders, f"Found hardcoded open('kb_id.txt') read in: {offenders}"


# ---------------------------------------------------------------------------
# 4. advanced_rag_utils env fallback & get_knowledge_base_id
# ---------------------------------------------------------------------------


def test_load_variables_env_fallback_when_file_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load_variables falls back to environment variables when variables.json is absent."""
    missing = tmp_path / "missing_variables.json"
    monkeypatch.setenv("BEDROCK_KB_ID", "KB-ENV-12345")
    monkeypatch.delenv("KNOWLEDGE_BASE_ID", raising=False)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ap-northeast-2")
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.setenv("AWS_ACCOUNT_ID", "123456789012")

    loaded = advanced_rag_utils.load_variables(str(missing))
    assert loaded["kbSemanticChunk"] == "KB-ENV-12345"
    assert loaded["region"] == "ap-northeast-2"
    assert loaded["account_number"] == "123456789012"


def test_load_variables_env_fallback_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load_variables uses KNOWLEDGE_BASE_ID and defaults region to us-west-2."""
    missing = tmp_path / "missing_variables.json"
    monkeypatch.delenv("BEDROCK_KB_ID", raising=False)
    monkeypatch.setenv("KNOWLEDGE_BASE_ID", "KB-FALLBACK-99")
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_ACCOUNT_ID", raising=False)

    loaded = advanced_rag_utils.load_variables(str(missing))
    assert loaded["kbSemanticChunk"] == "KB-FALLBACK-99"
    assert loaded["region"] == "us-west-2"
    assert loaded["account_number"] == ""


def test_load_variables_raises_when_fallback_disabled(tmp_path: Path) -> None:
    """load_variables preserves FileNotFoundError when env_fallback=False."""
    missing = tmp_path / "missing_variables.json"
    with pytest.raises(FileNotFoundError):
        advanced_rag_utils.load_variables(str(missing), env_fallback=False)


def test_load_variables_existing_json_overlays_missing_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing variables.json values win while unset keys fall back to env vars."""
    var_file = tmp_path / "variables.json"
    var_file.write_text(
        json.dumps({"kbSemanticChunk": "KB-FROM-JSON", "customFlag": True}),
        encoding="utf-8",
    )
    monkeypatch.setenv("BEDROCK_KB_ID", "KB-FROM-ENV")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")
    monkeypatch.setenv("AWS_ACCOUNT_ID", "999888777666")

    loaded = advanced_rag_utils.load_variables(str(var_file))
    assert loaded["kbSemanticChunk"] == "KB-FROM-JSON"
    assert loaded["customFlag"] is True
    assert loaded["region"] == "eu-west-1"
    assert loaded["account_number"] == "999888777666"


def test_get_knowledge_base_id_resolution_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_knowledge_base_id checks env vars, then variables dict, and errors cleanly."""
    monkeypatch.setenv("BEDROCK_KB_ID", "KB-PRIMARY")
    monkeypatch.setenv("KNOWLEDGE_BASE_ID", "KB-SECONDARY")
    assert advanced_rag_utils.get_knowledge_base_id({"kbSemanticChunk": "KB-DICT"}) == "KB-PRIMARY"

    monkeypatch.delenv("BEDROCK_KB_ID", raising=False)
    assert advanced_rag_utils.get_knowledge_base_id({"kbSemanticChunk": "KB-DICT"}) == "KB-SECONDARY"

    monkeypatch.delenv("KNOWLEDGE_BASE_ID", raising=False)
    assert advanced_rag_utils.get_knowledge_base_id({"kbSemanticChunk": "KB-DICT"}) == "KB-DICT"
    assert advanced_rag_utils.get_knowledge_base_id(required=False) == ""

    with pytest.raises(ValueError) as exc_info:
        advanced_rag_utils.get_knowledge_base_id()

    message = str(exc_info.value)
    assert ".env.example" in message
    assert "kb_id.txt" not in message


# ---------------------------------------------------------------------------
# 5. Strict loopback guard (SSRF protection matrix)
# ---------------------------------------------------------------------------

ALLOWED_LOOPBACK_URLS = [
    "http://127.0.0.1:11434",
    "http://localhost:11434",
    "http://[::1]:8080/v1",
    "https://127.0.0.1:8443/v1",
    "http://127.0.0.2:11434",
]

REJECTED_SSRF_URLS = [
    "http://169.254.169.254/latest/meta-data/",
    "http://0.0.0.0:11434",
    "http://10.0.0.5:11434",
    "http://192.168.1.10:8080/v1",
    "http://172.16.0.1:11434",
    "http://example.com:11434",
    "http://localhost.evil.com:11434",
    "file:///etc/passwd",
    "ftp://127.0.0.1:11434",
    "http://user:pass@127.0.0.1:11434",
    "http://[fe80::1]:8080/v1",
    "",
    "not-a-url",
]


@pytest.mark.parametrize("url", ALLOWED_LOOPBACK_URLS)
def test_presets_loopback_allows_loopback_urls(url: str) -> None:
    """Strict loopback guard accepts genuine localhost / 127.0.0.0/8 / ::1 HTTP(S) URLs."""
    from cookbook.presets import validate_loopback_url

    validated = validate_loopback_url(url)
    assert validated is None or (
        isinstance(validated, str) and validated.startswith(("http://", "https://"))
    )


@pytest.mark.parametrize("url", REJECTED_SSRF_URLS)
def test_presets_loopback_rejects_ssrf_and_non_loopback_urls(url: str) -> None:
    """Strict loopback guard rejects cloud metadata, RFC1918, remote, credentialed, and bad URLs."""
    from cookbook.presets import validate_loopback_url

    with pytest.raises(ValueError):
        validate_loopback_url(url)


# ---------------------------------------------------------------------------
# 6. Media guardrails
# ---------------------------------------------------------------------------


def test_media_guardrails() -> None:
    """Enforce zero .mp4 files, <= 2 MB .gif limit, and <= 2 MB strands.png presence."""
    tracked = _iter_repo_files(include_untracked=False)
    all_repo_files = _iter_repo_files(include_untracked=True)
    unique_files = sorted(set(tracked) | set(all_repo_files))

    mp4_files = [
        str(p.relative_to(REPO_ROOT)) for p in unique_files if p.suffix.lower() == ".mp4"
    ]
    assert not mp4_files, f".mp4 files are disallowed in the repository: {mp4_files}"

    oversized_gifs = [
        f"{p.relative_to(REPO_ROOT)} ({p.stat().st_size} bytes)"
        for p in unique_files
        if p.suffix.lower() == ".gif" and p.stat().st_size > MAX_MEDIA_BYTES
    ]
    assert not oversized_gifs, f".gif files exceed 2 MB limit: {oversized_gifs}"

    strands_png = REPO_ROOT / "strands.png"
    assert strands_png.exists(), "strands.png must exist at repo root"
    assert strands_png.stat().st_size <= MAX_MEDIA_BYTES, (
        f"strands.png exceeds 2 MB limit ({strands_png.stat().st_size} bytes)"
    )
