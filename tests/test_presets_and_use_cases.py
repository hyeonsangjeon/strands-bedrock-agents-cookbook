"""Tests for cookbook model presets, loopback guard, all 10 use cases, CLI, basic agents, and notebooks."""

from __future__ import annotations

import csv
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from strands.models.bedrock import BedrockModel
from strands.models.ollama import OllamaModel
from strands.models.openai import OpenAIModel

from cookbook import (
    PRESET_REGISTRY,
    USE_CASE_CATALOG,
    DeterministicMockModel,
    create_model,
    probe_local_runtime,
    resolve_preset,
    run_all_use_cases,
    run_use_case,
    validate_loopback_url,
)
from cookbook import runner as cookbook_runner

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Loopback SSRF guard tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "valid_url",
    [
        "http://localhost:11434",
        "http://LOCALHOST:8080/v1",
        "https://localhost:8443/v1",
        "http://127.0.0.1:11434",
        "http://127.0.0.42:8080/v1",
        "http://[::1]:11434",
        "https://[::1]:8080/v1",
    ],
)
def test_validate_loopback_url_accepts_loopback(valid_url: str) -> None:
    assert validate_loopback_url(valid_url) == valid_url


@pytest.mark.parametrize(
    "invalid_url",
    [
        "",
        "   ",
        "http://",
        "http://0.0.0.0:11434",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5:11434",
        "http://192.168.1.10:11434",
        "http://172.16.0.10:11434",
        "http://localhost.evil.com:11434",
        "http://example.com:11434",
        "http://user:pass@127.0.0.1:11434",
        "http://user@localhost:11434",
        "http://@localhost:11434",
        "file:///etc/passwd",
        "ftp://127.0.0.1:21",
        "http://[::ffff:169.254.169.254]:80",
        "http://[::1%25en0]:11434",
        "http://127.0.0.1:99999",
        "http://127.0.0.1:11434 /bad",
    ],
)
def test_validate_loopback_url_rejects_non_loopback_and_malformed(invalid_url: str) -> None:
    with pytest.raises(ValueError):
        validate_loopback_url(invalid_url)


# ---------------------------------------------------------------------------
# 2. Preset resolution & model creation tests
# ---------------------------------------------------------------------------


def test_preset_registry_contains_expected_presets() -> None:
    expected = {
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
    }
    assert expected.issubset(PRESET_REGISTRY.keys())


def test_resolve_preset_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRANDS_MODEL_PRESET", "mock")
    preset = resolve_preset()
    assert preset.name == "mock"
    assert preset.execution_mode == "mock_offline"
    assert preset.requires_aws is False

    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11435")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:14b")
    ollama_preset = resolve_preset("ollama")
    assert ollama_preset.default_endpoint == "http://localhost:11435"
    assert ollama_preset.model_id == "qwen3:14b"
    assert ollama_preset.execution_mode == "live_ollama"

    monkeypatch.setenv("MLX_BASE_URL", "http://127.0.0.1:8081/v1")
    monkeypatch.setenv("MLX_MODEL", "mlx-community/Qwen2.5-14B-Instruct-4bit")
    mlx_preset = resolve_preset("mlx")
    assert mlx_preset.default_endpoint == "http://127.0.0.1:8081/v1"
    assert mlx_preset.model_id == "mlx-community/Qwen2.5-14B-Instruct-4bit"
    assert mlx_preset.execution_mode == "live_mlx"


def test_resolve_preset_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown model preset"):
        resolve_preset("nonexistent-provider-preset")


def test_create_model_mock_ollama_mlx_bedrock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("MLX_BASE_URL", raising=False)
    monkeypatch.delenv("MLX_MODEL", raising=False)

    mock_model = create_model("mock")
    assert isinstance(mock_model, DeterministicMockModel)
    assert mock_model.get_config()["model_id"] == "mock/deterministic-cookbook-v1"

    ollama_model = create_model("ollama-qwen3")
    assert isinstance(ollama_model, OllamaModel)
    assert ollama_model.host == "http://127.0.0.1:11434"
    assert ollama_model.get_config()["model_id"] == "qwen3:8b"

    mlx_model = create_model("mlx-qwen2.5", temperature=0.3)
    assert isinstance(mlx_model, OpenAIModel)
    assert mlx_model.client_args["base_url"] == "http://127.0.0.1:8080/v1"
    assert mlx_model.get_config()["model_id"] == "mlx-community/Qwen2.5-7B-Instruct-4bit"
    assert mlx_model.get_config()["params"]["temperature"] == 0.3

    bedrock_c4 = create_model("bedrock-claude-4", extended_thinking=True, thinking_budget=6000)
    assert isinstance(bedrock_c4, BedrockModel)
    c4_cfg = bedrock_c4.get_config()
    assert c4_cfg["model_id"] == "us.anthropic.claude-sonnet-4-20250514-v1:0"
    assert c4_cfg["additional_request_fields"]["thinking"] == {
        "type": "enabled",
        "budget_tokens": 6000,
    }
    assert c4_cfg["additional_request_fields"]["anthropic_beta"] == [
        "interleaved-thinking-2025-05-14"
    ]

    bedrock_c37 = create_model("bedrock-claude-3.7", extended_thinking=True, thinking_budget=4000)
    assert isinstance(bedrock_c37, BedrockModel)
    c37_cfg = bedrock_c37.get_config()
    assert c37_cfg["additional_request_fields"]["thinking"] == {
        "type": "enabled",
        "budget_tokens": 4000,
    }
    assert "anthropic_beta" not in c37_cfg["additional_request_fields"]


def test_create_model_rejects_remote_endpoints_for_local_presets() -> None:
    with pytest.raises(ValueError):
        create_model("ollama", endpoint="http://169.254.169.254:11434")
    with pytest.raises(ValueError):
        create_model("mlx", endpoint="https://evil.example.com/v1")


# ---------------------------------------------------------------------------
# 3. Local runtime probe tests
# ---------------------------------------------------------------------------


def test_probe_local_runtime_structure_and_loopback_detection() -> None:
    expected_keys = {"backend", "endpoint", "binary_found", "server_reachable", "available", "note"}

    for backend in ("ollama", "mlx"):
        status = probe_local_runtime(backend, timeout=0.1)
        assert expected_keys.issubset(status.keys())
        assert status["backend"] == backend
        assert isinstance(status["binary_found"], bool)
        assert isinstance(status["server_reachable"], bool)
        assert isinstance(status["available"], bool)
        assert isinstance(status["note"], str) and status["note"]

    with pytest.raises(ValueError):
        probe_local_runtime("ollama", endpoint="http://10.0.0.1:11434")

    # Verify live loopback TCP reachability detection using an ephemeral localhost socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        reachable = probe_local_runtime("mlx", endpoint=f"http://127.0.0.1:{port}/v1", timeout=0.5)
        assert reachable["server_reachable"] is True
        assert reachable["available"] is True


# ---------------------------------------------------------------------------
# 4. All 10 cookbook use cases end-to-end tests
# ---------------------------------------------------------------------------


def test_all_10_use_cases_run_end_to_end_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BEDROCK_KB_ID", "kb-test-env-0001")
    results = run_all_use_cases(preset="mock", output_dir=tmp_path)

    assert len(results) == 10
    assert [r["use_case_id"] for r in results] == list(USE_CASE_CATALOG.keys())

    by_id = {r["use_case_id"]: r for r in results}

    for item in results:
        assert item["status"] == "ok", f"{item['use_case_id']} failed: {item}"
        assert item["execution_mode"] == "mock_offline"
        assert item["preset"] == "mock"
        assert len(item["tools_invoked"]) >= 1, f"{item['use_case_id']} invoked no tools"
        assert item["cycles"] >= 2
        assert item["tokens"]["total_tokens"] > 0
        assert item["measured_wall_ms"] >= 0.0
        assert item["response_preview"]
        assert len(item["artifacts"]) >= 1
        for artifact in item["artifacts"]:
            art_path = Path(artifact)
            assert art_path.exists(), f"Missing artifact: {artifact}"
            assert tmp_path in art_path.resolve().parents

    # Semantic spot-checks on key use cases
    uc01_csv = Path(by_id["uc01_web_scraping"]["artifacts"][0])
    with uc01_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 5
    assert set(rows[0].keys()) == {"rank", "title", "url"}

    uc02_report = json.loads(Path(by_id["uc02_stock_analysis"]["artifacts"][0]).read_text("utf-8"))
    assert uc02_report["ticker"] == "AMZN"
    assert uc02_report["annualized_volatility"] > 0

    uc03_store = json.loads(Path(by_id["uc03_insurance_claims"]["artifacts"][0]).read_text("utf-8"))
    assert uc03_store["table_name"] == "WeatherInspection"
    assert uc03_store["items"][0]["storm_verified"] is True

    assert by_id["uc04_kb_internet_search"]["details"]["kb_id"] == "kb-test-env-0001"
    assert by_id["uc04_kb_internet_search"]["details"]["kb_id_source"] == "env"

    uc09_details = by_id["uc09_multi_agent_finance"]["details"]
    assert uc09_details["distinct_model_objects"] == 3
    assert set(uc09_details["sub_agents_invoked"]) == {
        "investment_research_assistant",
        "budget_optimizer_assistant",
        "financial_planner_assistant",
    }


def test_run_use_case_short_alias_and_cli_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    single = run_use_case("uc02", preset="mock", output_dir=tmp_path)
    assert single["use_case_id"] == "uc02_stock_analysis"
    assert single["status"] == "ok"

    rc = cookbook_runner.main(
        ["--preset", "mock", "--use-case", "uc06", "--json", "--output-dir", str(tmp_path)]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["use_case_id"] == "uc06_dataframe_manipulation"
    assert payload["status"] == "ok"


# ---------------------------------------------------------------------------
# 5. 1-Basic-agent scripts execution & consent guard tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "script_name",
    [
        "0_main.py",
        "1_main_streaming.py",
        "2_main_python_repl.py",
        "3_main_calculator.py",
        "4_main_python_repl_calculator.py",
    ],
)
def test_basic_agent_scripts_run_with_mock_preset(script_name: str) -> None:
    script_path = REPO_ROOT / "1-Basic-agent" / script_name
    content = script_path.read_text(encoding="utf-8")
    assert 'os.environ["BYPASS_TOOL_CONSENT"] = "true"' not in content

    proc = subprocess.run(
        [sys.executable, str(script_path), "--preset", "mock"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"{script_name} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "[mock_offline]" in proc.stdout


# ---------------------------------------------------------------------------
# 6. Notebook integrity & regression tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "nb_relpath",
    [
        "Strands.ipynb",
        "research_agent_kb_internet.ipynb",
        "Reasoning_Model_Claude/Reasoning_Model_Bedrock.ipynb",
    ],
)
def test_notebooks_are_valid_json_and_clean(nb_relpath: str) -> None:
    nb_path = REPO_ROOT / nb_relpath
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) > 0

    full_source = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "extended_thinking=False" not in full_source
    assert "kb_id.txt" not in full_source


def test_notebook_specific_modernizations() -> None:
    strands_nb = json.loads((REPO_ROOT / "Strands.ipynb").read_text(encoding="utf-8"))
    strands_text = "\n".join("".join(c.get("source", [])) for c in strands_nb["cells"])
    assert "from cookbook.presets import create_model" in strands_text
    assert "nova_pro_model" in strands_text
    assert "nova_lite_model" in strands_text
    assert "nova_micro_model" in strands_text
    assert "investment_research_assistant" in strands_text
    assert "budget_optimizer_assistant" in strands_text
    assert "financial_planner_assistant" in strands_text
    assert "BEDROCK_KB_ID" in strands_text

    kb_nb = json.loads((REPO_ROOT / "research_agent_kb_internet.ipynb").read_text(encoding="utf-8"))
    kb_text = "\n".join("".join(c.get("source", [])) for c in kb_nb["cells"])
    assert "BEDROCK_KB_ID" in kb_text
    assert "KNOWLEDGE_BASE_ID" in kb_text
    assert "create_model" in kb_text

    reason_nb = json.loads(
        (REPO_ROOT / "Reasoning_Model_Claude/Reasoning_Model_Bedrock.ipynb").read_text(
            encoding="utf-8"
        )
    )
    reason_text = "\n".join("".join(c.get("source", [])) for c in reason_nb["cells"])
    assert "ollama-deepseek-r1" in reason_text
    assert "mlx-deepseek-r1" in reason_text
