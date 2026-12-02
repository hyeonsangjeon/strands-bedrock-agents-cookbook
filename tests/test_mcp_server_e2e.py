"""End-to-end subprocess, stdlib-only, security, and SKILL.md tests for the MCP server."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MCP_SERVER_PATH = REPO_ROOT / "mcp_server" / "cookbook_mcp_server.py"
MCP_INIT_PATH = REPO_ROOT / "mcp_server" / "__init__.py"
SKILL_MD_PATH = REPO_ROOT / "SKILL.md"
ENV_EXAMPLE_PATH = REPO_ROOT / ".env.example"

EXPECTED_TOOLS = {
    "list_cookbook_recipes",
    "get_model_preset_config",
    "estimate_finops_cost",
    "generate_telemetry_config",
    "check_cookbook_env_security",
}

EXPECTED_RESOURCES = {
    "cookbook://recipes/catalog",
    "cookbook://pricing/assumptions",
}

EXPECTED_USE_CASE_IDS = [
    "uc01_web_scraping",
    "uc02_stock_analysis",
    "uc03_insurance_claims",
    "uc04_kb_internet_search",
    "uc05_llm_cost_calculator",
    "uc06_dataframe_manipulation",
    "uc07_pyspark_etl",
    "uc08_ml_churn_pipeline",
    "uc09_multi_agent_finance",
    "uc10_mcp_integration",
]


def _find_non_venv_python3() -> str | None:
    """Locate a stock system python3 outside the active virtualenv, if available."""
    resolved_cur = Path(sys.executable).resolve()
    venv_prefix = Path(sys.prefix).resolve()
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if not directory:
            continue
        candidate = Path(directory) / "python3"
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            continue
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue
        if resolved != resolved_cur and not candidate.resolve().is_relative_to(venv_prefix):
            return str(resolved)
    return None


def _interpreter_commands() -> list[tuple[str, list[str]]]:
    """Return available Python invocations to test (venv, isolated -I, and stock system python3)."""
    cmds: list[tuple[str, list[str]]] = [
        ("uv-python", [sys.executable, str(MCP_SERVER_PATH)]),
        ("isolated-stdlib", [sys.executable, "-I", str(MCP_SERVER_PATH)]),
    ]
    sys_py3 = _find_non_venv_python3()
    if sys_py3:
        cmds.append(("system-python3-isolated", [sys_py3, "-I", str(MCP_SERVER_PATH)]))
    return cmds


def _run_mcp_session(
    cmd: list[str],
    frames: list[dict[str, Any] | str],
    timeout: float = 15.0,
) -> tuple[subprocess.CompletedProcess[str], list[dict[str, Any]]]:
    """Spawn the real MCP server subprocess, send newline-delimited frames, and parse all stdout."""
    raw_lines: list[str] = []
    for frame in frames:
        if isinstance(frame, str):
            raw_lines.append(frame)
        else:
            raw_lines.append(json.dumps(frame, separators=(",", ":")))
    stdin_payload = "\n".join(raw_lines) + "\n"

    proc = subprocess.run(
        cmd,
        input=stdin_payload,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    assert proc.returncode == 0, f"Server exited {proc.returncode}; stderr={proc.stderr!r}"

    # Verify ZERO non-JSON bytes on stdout
    stdout_lines = [line for line in proc.stdout.splitlines() if line != ""]
    parsed: list[dict[str, Any]] = []
    for line in stdout_lines:
        obj = json.loads(line)
        assert isinstance(obj, dict), f"Expected JSON object line on stdout, got: {line!r}"
        parsed.append(obj)
    return proc, parsed


def _tool_result_payload(response: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Extract parsed JSON payload and isError flag from a tools/call response."""
    assert "result" in response, f"Expected result, got: {response}"
    result = response["result"]
    content = result["content"]
    assert isinstance(content, list) and len(content) == 1
    assert content[0]["type"] == "text"
    return json.loads(content[0]["text"]), bool(result["isError"])


# ---------------------------------------------------------------------------
# 1. Static AST Stdlib-Only Import Verification
# ---------------------------------------------------------------------------


def test_mcp_server_imports_only_python_stdlib() -> None:
    """mcp_server/cookbook_mcp_server.py must import ONLY sys.stdlib_module_names."""
    source = MCP_SERVER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MCP_SERVER_PATH))

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, (
                "cookbook_mcp_server.py must not use relative imports so stock "
                "`python3 -I mcp_server/cookbook_mcp_server.py` runs standalone."
            )
            assert node.module is not None
            imported_roots.add(node.module.split(".")[0])

    non_stdlib = sorted(mod for mod in imported_roots if mod not in sys.stdlib_module_names)
    assert non_stdlib == [], f"Forbidden non-stdlib imports in MCP server: {non_stdlib}"


def test_mcp_package_init_imports_only_stdlib_or_relative() -> None:
    """mcp_server/__init__.py must also stay free of third-party dependencies."""
    source = MCP_INIT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MCP_INIT_PATH))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in sys.stdlib_module_names, f"Non-stdlib import: {root}"
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                root = node.module.split(".")[0]
                assert root in sys.stdlib_module_names, f"Non-stdlib import: {root}"


# ---------------------------------------------------------------------------
# 2. Full MCP Lifecycle Subprocess E2E Tests (uv + isolated -I + system python3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "cmd"),
    _interpreter_commands(),
    ids=[item[0] for item in _interpreter_commands()],
)
def test_full_mcp_lifecycle_subprocess_e2e(label: str, cmd: list[str], tmp_path: Path) -> None:
    """Verify full stdio lifecycle across initialize, notification, ping, 5 tools, 2 resources, EOF."""
    clean_env = ENV_EXAMPLE_PATH.read_text(encoding="utf-8")
    frames: list[dict[str, Any]] = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": f"pytest-{label}", "version": "1.0.0"},
            },
        },
        # Notification MUST NOT emit any response!
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "list_cookbook_recipes", "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "get_model_preset_config",
                "arguments": {"preset": "bedrock-claude-4", "extended_thinking": True},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "estimate_finops_cost",
                "arguments": {
                    "input_tokens": 2000,
                    "output_tokens": 1000,
                    "bedrock_model_id": "us.anthropic.claude-sonnet-4-20250514-v1:0",
                    "local_preset": "ollama-qwen3",
                    "monthly_runs": 1000,
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "generate_telemetry_config",
                "arguments": {"target": "langfuse", "service_name": "cookbook-e2e"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "check_cookbook_env_security",
                "arguments": {"env_text": clean_env},
            },
        },
        {"jsonrpc": "2.0", "id": 9, "method": "resources/list"},
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "resources/read",
            "params": {"uri": "cookbook://recipes/catalog"},
        },
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "resources/read",
            "params": {"uri": "cookbook://pricing/assumptions"},
        },
    ]

    _proc, responses = _run_mcp_session(cmd, frames)

    # Exactly 11 responses for 11 requests (notifications/initialized emitted 0 responses!)
    assert [r["id"] for r in responses] == list(range(1, 12))
    by_id = {r["id"]: r for r in responses}

    # 1. initialize
    init_res = by_id[1]["result"]
    assert init_res["protocolVersion"] == "2024-11-05"
    assert "tools" in init_res["capabilities"]
    assert "resources" in init_res["capabilities"]
    assert init_res["serverInfo"] == {
        "name": "strands-bedrock-cookbook-mcp",
        "version": "0.2.0",
    }

    # 2. ping
    assert by_id[2]["result"] == {}

    # 3. tools/list
    listed_tools = by_id[3]["result"]["tools"]
    assert {t["name"] for t in listed_tools} == EXPECTED_TOOLS
    for tool_def in listed_tools:
        assert tool_def["inputSchema"]["type"] == "object"

    # 4. list_cookbook_recipes
    recipes_payload, is_err = _tool_result_payload(by_id[4])
    assert is_err is False
    assert [uc["id"] for uc in recipes_payload["use_cases"]] == EXPECTED_USE_CASE_IDS
    assert recipes_payload["total_basic_scripts"] == 5

    # 5. get_model_preset_config
    preset_payload, is_err = _tool_result_payload(by_id[5])
    assert is_err is False
    assert preset_payload["preset"] == "bedrock-claude-4"
    assert preset_payload["extended_thinking_enabled"] is True
    assert "interleaved-thinking-2025-05-14" in preset_payload["python_snippet"]

    # 6. estimate_finops_cost
    finops_payload, is_err = _tool_result_payload(by_id[6])
    assert is_err is False
    assert finops_payload["pricing_basis"] == "published_list_price_assumption"
    assert finops_payload["local"]["projected_monthly_api_token_cost_usd"] == 0.0
    # 2000 in @ $3/1M = $0.006; 1000 out @ $15/1M = $0.015; total = $0.021/run -> $21.00/1000 runs
    assert finops_payload["bedrock"]["total_cost_per_run_usd"] == pytest.approx(0.021)
    assert finops_payload["bedrock"]["projected_monthly_cost_usd"] == pytest.approx(21.0)
    assert finops_payload["comparison"]["projected_monthly_api_savings_usd"] == pytest.approx(21.0)
    assert "latency" in finops_payload["disclaimer"].lower()
    assert "latency_ms" not in json.dumps(finops_payload)

    # 7. generate_telemetry_config (langfuse)
    tel_payload, is_err = _tool_result_payload(by_id[7])
    assert is_err is False
    assert tel_payload["target"] == "langfuse"
    assert "StrandsTelemetry" in tel_payload["python_snippet"]
    assert "sk-lf-" not in json.dumps(tel_payload)
    assert tel_payload["env_vars"]["LANGFUSE_SECRET_KEY"] == "<YOUR_LANGFUSE_SECRET_KEY>"

    # 8. check_cookbook_env_security (.env.example clean)
    sec_payload, is_err = _tool_result_payload(by_id[8])
    assert is_err is False
    assert sec_payload["passed"] is True
    assert sec_payload["findings"] == []

    # 9. resources/list
    listed_resources = by_id[9]["result"]["resources"]
    assert {r["uri"] for r in listed_resources} == EXPECTED_RESOURCES

    # 10 & 11. resources/read
    for req_id, expected_uri in [
        (10, "cookbook://recipes/catalog"),
        (11, "cookbook://pricing/assumptions"),
    ]:
        contents = by_id[req_id]["result"]["contents"]
        assert len(contents) == 1
        assert contents[0]["uri"] == expected_uri
        assert contents[0]["mimeType"] == "application/json"
        data = json.loads(contents[0]["text"])
        if expected_uri.endswith("catalog"):
            assert len(data["use_cases"]) == 10
        else:
            assert data["pricing_basis"] == "published_list_price_assumption"
            assert "disclaimer" in data


# ---------------------------------------------------------------------------
# 3. Loopback Security Enforcement E2E
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("preset", "bad_endpoint"),
    [
        ("ollama", "http://169.254.169.254:11434"),
        ("ollama-qwen3", "http://0.0.0.0:11434"),
        ("mlx", "http://evil.example.com:8080/v1"),
        ("mlx-qwen2.5", "file:///etc/passwd"),
        ("ollama", "http://user:pass@127.0.0.1:11434"),
        ("mlx", "http://192.168.1.50:8080/v1"),
        ("ollama", "http://[::]:11434"),
        ("ollama", "http://localhost.evil.com:11434"),
    ],
)
def test_loopback_guard_rejects_unsafe_endpoints_e2e(preset: str, bad_endpoint: str) -> None:
    """Local Ollama/MLX presets must reject non-loopback, metadata, wildcard, and non-HTTP URLs."""
    frames = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "get_model_preset_config",
                "arguments": {"preset": preset, "endpoint": bad_endpoint},
            },
        }
    ]
    _proc, responses = _run_mcp_session([sys.executable, "-I", str(MCP_SERVER_PATH)], frames)
    payload, is_err = _tool_result_payload(responses[0])
    assert is_err is True
    assert "loopback" in payload["error"].lower()
    assert payload["loopback_validation"]["valid"] is False


@pytest.mark.parametrize(
    ("preset", "good_endpoint"),
    [
        ("ollama", "http://localhost:11434"),
        ("ollama-deepseek-r1", "http://127.0.0.1:11434"),
        ("mlx", "http://[::1]:8080/v1"),
        ("mlx-deepseek-r1", "https://127.0.0.1:8443/v1"),
    ],
)
def test_loopback_guard_accepts_valid_loopback_endpoints_e2e(
    preset: str, good_endpoint: str
) -> None:
    """Strict loopback endpoints (localhost, 127.0.0.0/8, ::1) must succeed."""
    frames = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "get_model_preset_config",
                "arguments": {"preset": preset, "endpoint": good_endpoint},
            },
        }
    ]
    _proc, responses = _run_mcp_session([sys.executable, "-I", str(MCP_SERVER_PATH)], frames)
    payload, is_err = _tool_result_payload(responses[0])
    assert is_err is False
    assert payload["loopback_validation"]["valid"] is True
    assert payload["endpoint"] == good_endpoint


# ---------------------------------------------------------------------------
# 4. Security Scanner E2E (env_text + bounded workspace + symlink protection)
# ---------------------------------------------------------------------------


def test_security_scanner_flags_secrets_and_non_loopback_e2e(tmp_path: Path) -> None:
    """check_cookbook_env_security flags AWS keys, Langfuse secrets, PEM headers, kb_id, non-loopback."""
    synthetic_aws = "AKIA" + "0123456789ABCDEF"
    synthetic_lf = "sk-lf-" + "syntheticTestToken99"
    synthetic_pem = "-----BEGIN " + "RSA PRIVATE KEY-----"
    dirty_env = "\n".join(
        [
            f"AWS_ACCESS_KEY_ID={synthetic_aws}",
            f"LANGFUSE_SECRET_KEY={synthetic_lf}",
            synthetic_pem,
            "OLLAMA_HOST=http://10.0.0.99:11434",
            "MLX_BASE_URL=http://0.0.0.0:8080/v1",
            "KB_FILE=kb_id.txt",
        ]
    )

    # Create a workspace with forbidden kb_id.txt AND an outside symlink that must NOT be traversed
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_secret_file = outside_dir / ".env"
    outside_secret_file.write_text(
        f"AWS_ACCESS_KEY_ID={'ASIA' + 'FEDCBA9876543210'}\n", encoding="utf-8"
    )

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "kb_id.txt").write_text("KB123456\n", encoding="utf-8")
    (workspace / ".env.local").write_text("OLLAMA_HOST=http://127.0.0.1:11434\n", encoding="utf-8")
    os.symlink(outside_secret_file, workspace / "escape.env")

    clean_env_text = ENV_EXAMPLE_PATH.read_text(encoding="utf-8")

    frames = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "check_cookbook_env_security",
                "arguments": {"env_text": dirty_env},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "check_cookbook_env_security",
                "arguments": {"env_text": clean_env_text},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "check_cookbook_env_security",
                "arguments": {"workspace_path": str(workspace)},
            },
        },
    ]

    _proc, responses = _run_mcp_session([sys.executable, "-I", str(MCP_SERVER_PATH)], frames)

    dirty_res, dirty_err = _tool_result_payload(responses[0])
    assert dirty_err is False
    assert dirty_res["passed"] is False
    rules = {f["rule"] for f in dirty_res["findings"]}
    assert "hardcoded_aws_access_key" in rules
    assert "hardcoded_langfuse_secret" in rules
    assert "private_key_material" in rules
    assert "non_loopback_local_endpoint" in rules
    assert "forbidden_kb_id_reference" in rules
    # Ensure secrets are redacted in findings output
    assert synthetic_aws not in json.dumps(dirty_res)
    assert synthetic_lf not in json.dumps(dirty_res)

    clean_res, clean_err = _tool_result_payload(responses[1])
    assert clean_err is False
    assert clean_res["passed"] is True
    assert clean_res["findings"] == []

    ws_res, ws_err = _tool_result_payload(responses[2])
    assert ws_err is False
    assert ws_res["passed"] is False
    ws_rules = {f["rule"] for f in ws_res["findings"]}
    assert "forbidden_kb_id_file" in ws_rules
    # Outside symlink must NOT have been traversed
    assert "hardcoded_aws_access_key" not in ws_rules


# ---------------------------------------------------------------------------
# 5. JSON-RPC 2.0 Protocol Error Handling E2E
# ---------------------------------------------------------------------------


def test_protocol_error_codes_e2e() -> None:
    """Verify -32700 parse error, -32600 invalid request, -32601 method, -32602 tool/resource."""
    frames: list[dict[str, Any] | str] = [
        "{malformed json",
        {"jsonrpc": "1.0", "id": 10, "method": "ping"},
        {"jsonrpc": "2.0", "id": 11, "method": "unknown/method"},
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {"name": "nonexistent_tool", "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "resources/read",
            "params": {"uri": "cookbook://unknown/resource"},
        },
    ]

    _proc, responses = _run_mcp_session([sys.executable, "-I", str(MCP_SERVER_PATH)], frames)
    assert len(responses) == 5

    assert responses[0]["error"]["code"] == -32700
    assert responses[1]["id"] == 10 and responses[1]["error"]["code"] == -32600
    assert responses[2]["id"] == 11 and responses[2]["error"]["code"] == -32601
    assert responses[3]["id"] == 12 and responses[3]["error"]["code"] == -32602
    assert responses[4]["id"] == 13 and responses[4]["error"]["code"] == -32602


def test_telemetry_otlp_rejects_plaintext_non_loopback_e2e() -> None:
    """Plaintext http:// OTLP collector endpoints must satisfy loopback guard."""
    frames = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "generate_telemetry_config",
                "arguments": {
                    "target": "otlp",
                    "endpoint": "http://169.254.169.254:4318",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "generate_telemetry_config",
                "arguments": {
                    "target": "otlp",
                    "endpoint": "http://127.0.0.1:4318",
                },
            },
        },
    ]
    _proc, responses = _run_mcp_session([sys.executable, "-I", str(MCP_SERVER_PATH)], frames)
    bad_payload, bad_err = _tool_result_payload(responses[0])
    assert bad_err is True
    assert bad_payload["loopback_validation"]["valid"] is False

    good_payload, good_err = _tool_result_payload(responses[1])
    assert good_err is False
    assert good_payload["loopback_validation"]["is_loopback"] is True


def test_all_15_presets_and_recipe_filters_and_workspace_cap_e2e(tmp_path: Path) -> None:
    """Verify all 15 presets, recipe filters, console telemetry, and bounded 50-file workspace scan."""
    all_presets = [
        "mock",
        "ollama",
        "ollama-qwen3",
        "ollama-llama3.2",
        "ollama-deepseek-r1",
        "mlx",
        "mlx-qwen2.5",
        "mlx-deepseek-r1",
        "bedrock",
        "bedrock-claude-4",
        "bedrock-claude-3.7",
        "bedrock-claude-haiku",
        "bedrock-nova-pro",
        "bedrock-nova-lite",
        "bedrock-nova-micro",
    ]
    frames: list[dict[str, Any]] = [
        {
            "jsonrpc": "2.0",
            "id": idx + 1,
            "method": "tools/call",
            "params": {"name": "get_model_preset_config", "arguments": {"preset": preset}},
        }
        for idx, preset in enumerate(all_presets)
    ]

    # Create 60 tiny JSON files to verify the 50-file scan bound
    capped_dir = tmp_path / "many_configs"
    capped_dir.mkdir()
    for i in range(60):
        (capped_dir / f"cfg_{i:02d}.json").write_text('{"ok": true}\n', encoding="utf-8")

    frames.extend(
        [
            {
                "jsonrpc": "2.0",
                "id": 100,
                "method": "tools/call",
                "params": {
                    "name": "list_cookbook_recipes",
                    "arguments": {"category": "rag", "offline_only": True},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 101,
                "method": "tools/call",
                "params": {
                    "name": "generate_telemetry_config",
                    "arguments": {"target": "console"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 102,
                "method": "tools/call",
                "params": {
                    "name": "check_cookbook_env_security",
                    "arguments": {"workspace_path": str(capped_dir)},
                },
            },
        ]
    )

    _proc, responses = _run_mcp_session([sys.executable, "-I", str(MCP_SERVER_PATH)], frames)
    by_id = {r["id"]: r for r in responses}

    for idx, preset in enumerate(all_presets):
        payload, is_err = _tool_result_payload(by_id[idx + 1])
        assert is_err is False, f"Preset {preset} failed: {payload}"
        assert payload["preset"] == preset
        assert payload["python_snippet"]

    rag_payload, rag_err = _tool_result_payload(by_id[100])
    assert rag_err is False
    assert [uc["id"] for uc in rag_payload["use_cases"]] == ["uc04_kb_internet_search"]
    assert rag_payload["basic_agent_scripts"] == []

    console_payload, console_err = _tool_result_payload(by_id[101])
    assert console_err is False
    assert console_payload["target"] == "console"
    assert "setup_console_exporter" in console_payload["python_snippet"]

    cap_payload, cap_err = _tool_result_payload(by_id[102])
    assert cap_err is False
    assert cap_payload["passed"] is True
    assert cap_payload["scan_summary"]["files_scanned"] == 50
    assert cap_payload["scan_summary"]["truncated"] is True


# ---------------------------------------------------------------------------
# 6. Portable SKILL.md Validation Tests
# ---------------------------------------------------------------------------


def _extract_fenced_blocks(markdown_text: str, lang: str) -> list[str]:
    pattern = re.compile(rf"```{re.escape(lang)}\n(.*?)```", re.DOTALL)
    return [m.group(1).strip() for m in pattern.finditer(markdown_text)]


def test_skill_md_frontmatter_and_config_snippets() -> None:
    """Validate SKILL.md YAML frontmatter, 3-line CLI snippets, and all JSON/TOML code blocks."""
    assert SKILL_MD_PATH.is_file(), "Root SKILL.md must exist."
    content = SKILL_MD_PATH.read_text(encoding="utf-8")

    # Parse YAML frontmatter strictly without extra deps (simple key: value verification)
    fm_match = re.match(r"^---\n(.*?)\n---\n", content, re.DOTALL)
    assert fm_match is not None, "SKILL.md must begin with valid --- YAML frontmatter ---."
    frontmatter: dict[str, str] = {}
    for line in fm_match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            frontmatter[key.strip()] = value.strip()

    assert frontmatter.get("name") == "strands-bedrock-cookbook"
    desc = frontmatter.get("description", "")
    assert "Strands Agents SDK 1.x" in desc
    assert "Ollama" in desc and "MLX" in desc and "MCP" in desc

    # Confirm all 3 CLI targets are documented
    assert "Claude Code" in content and ".mcp.json" in content and "claude mcp add" in content
    assert "Codex CLI" in content and "~/.codex/config.toml" in content
    assert "Copilot CLI" in content and "~/.copilot/mcp-config.json" in content

    # Parse EVERY json code block cleanly
    json_blocks = _extract_fenced_blocks(content, "json")
    assert len(json_blocks) >= 2, "Expected JSON config blocks for Claude Code and Copilot CLI."
    for raw_json in json_blocks:
        parsed_json = json.loads(raw_json)
        server_entry = parsed_json["mcpServers"]["strands-cookbook"]
        assert len(server_entry) == 3, f"Expected 3-line server entry, got: {server_entry}"
        assert server_entry["type"] == "stdio"
        assert server_entry["command"] == "python3"
        assert any("cookbook_mcp_server.py" in arg for arg in server_entry["args"])

    # Parse EVERY toml code block cleanly using stdlib tomllib
    toml_blocks = _extract_fenced_blocks(content, "toml")
    assert len(toml_blocks) >= 1, "Expected TOML config block for Codex CLI."
    for raw_toml in toml_blocks:
        parsed_toml = tomllib.loads(raw_toml)
        server_entry = parsed_toml["mcp_servers"]["strands-cookbook"]
        assert len(server_entry) == 3, f"Expected 3 lines under [mcp_servers.strands-cookbook]: {server_entry}"
        assert server_entry["command"] == "python3"
        assert server_entry["args"] == ["mcp_server/cookbook_mcp_server.py"]
        assert "cwd" in server_entry

    # Ensure every MCP tool and resource is documented
    for tool_name in EXPECTED_TOOLS:
        assert tool_name in content, f"Tool '{tool_name}' missing from SKILL.md"
    for uri in EXPECTED_RESOURCES:
        assert uri in content, f"Resource '{uri}' missing from SKILL.md"
