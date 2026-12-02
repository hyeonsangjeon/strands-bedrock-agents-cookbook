---
name: strands-bedrock-cookbook
description: Build, run, and benchmark Strands Agents SDK 1.x workflows across Amazon Bedrock, local Ollama, Apple Silicon MLX, or offline mock presets with FinOps cost estimation, OpenTelemetry/Langfuse tracing, and zero-dependency stdio MCP tools.
---

# Strands Bedrock Agents Cookbook Skill

## When to Use This Skill

Use this skill when working with `strands-bedrock-agents-cookbook` or building Strands Agents SDK 1.x agents to:

- Discover and run the 10 cookbook use cases (`uc01_web_scraping` through `uc10_mcp_integration`) or `1-Basic-agent` scripts.
- Switch cleanly between offline `mock`, local `ollama`, Apple Silicon `mlx`, and cloud Amazon `bedrock` model presets.
- Estimate Amazon Bedrock vs. local (`$0.00` API token billing) FinOps costs from published list-price assumptions without fabricated latency claims.
- Wire OpenTelemetry (`console` / `otlp`) or Langfuse trace export via `StrandsTelemetry`.
- Audit `.env` files and workspace configs for leaked credentials, forbidden `kb_id.txt` files, or non-loopback local endpoints.

## Zero-Account Local Quickstart (`uv` + Python 3.12)

No AWS account or API keys are required to run offline or locally.

```bash
# 1. Sync Python 3.12 environment and copy env template
uv sync --extra dev
cp .env.example .env

# 2. Run completely offline with the mock preset (zero network calls)
STRANDS_MODEL_PRESET=mock uv run strands-cookbook --list
STRANDS_MODEL_PRESET=mock uv run strands-cookbook --all

# 3. Run locally with Ollama (bind to loopback 127.0.0.1:11434)
uv sync --extra ollama
ollama pull qwen3:8b
STRANDS_MODEL_PRESET=ollama-qwen3 OLLAMA_HOST=http://127.0.0.1:11434 uv run strands-cookbook --use-case uc05_llm_cost_calculator

# 4. Run locally on Apple Silicon with MLX (OpenAI-compatible mlx_lm.server on loopback)
uv sync --extra mlx
python -m mlx_lm.server --model mlx-community/Qwen2.5-7B-Instruct-4bit --port 8080
STRANDS_MODEL_PRESET=mlx-qwen2.5 MLX_BASE_URL=http://127.0.0.1:8080/v1 uv run strands-cookbook --use-case uc05_llm_cost_calculator
```

## Security Guardrails

- **Strict Loopback for Local Models**: `OLLAMA_HOST` and `MLX_BASE_URL` MUST use `http://` or `https://` with no embedded credentials (`user:pass@`) and host restricted to `localhost`, `127.0.0.0/8`, or `[::1]`. Cloud metadata (`169.254.169.254`), wildcard (`0.0.0.0`), LAN IPs, and external domains are rejected.
- **Environment Configuration**: Copy `.env.example` to `.env` (gitignored). Prefer AWS CLI profiles or IAM roles over static `AKIA...`/`ASIA...` keys, and never commit real Langfuse secrets (`sk-lf-...`) or private key headers.
- **No `kb_id.txt`**: Legacy `kb_id.txt` files and file reads are forbidden. Always pass Knowledge Base IDs through `BEDROCK_KB_ID` or `KNOWLEDGE_BASE_ID`.
- **Opt-In Tool Consent**: Keep `BYPASS_TOOL_CONSENT=false` by default for interactive safety; enable only in controlled non-interactive runs.

## MCP Server Setup (Zero-Dependency Python Stdlib)

`mcp_server/cookbook_mcp_server.py` uses **only the Python standard library** (Python 3.10–3.15) and runs over stdio with zero `pip install` or `.venv` required.

### 1. Claude Code (`.mcp.json` / `claude mcp add`)

Add to `.mcp.json` in the repository root:

```json
{
  "mcpServers": {
    "strands-cookbook": {
      "type": "stdio",
      "command": "python3",
      "args": ["mcp_server/cookbook_mcp_server.py"]
    }
  }
}
```

Or register directly from the CLI:

```bash
claude mcp add strands-cookbook -- python3 mcp_server/cookbook_mcp_server.py
```

### 2. Codex CLI (`~/.codex/config.toml`)

Add 3 lines under `[mcp_servers.strands-cookbook]`:

```toml
[mcp_servers.strands-cookbook]
command = "python3"
args = ["mcp_server/cookbook_mcp_server.py"]
cwd = "/path/to/strands-bedrock-agents-cookbook"
```

### 3. Copilot CLI (`~/.copilot/mcp-config.json`)

Add 3 lines inside `"strands-cookbook"`:

```json
{
  "mcpServers": {
    "strands-cookbook": {
      "type": "stdio",
      "command": "python3",
      "args": ["/path/to/strands-bedrock-agents-cookbook/mcp_server/cookbook_mcp_server.py"]
    }
  }
}
```

## Available MCP Tools & Resources

### Tools

| Tool | Arguments | Purpose |
| --- | --- | --- |
| `list_cookbook_recipes` | `category?`, `offline_only?` | Returns all 10 cookbook use cases (`uc01_web_scraping`..`uc10_mcp_integration`) and 5 `1-Basic-agent` scripts with required tools, env vars, and local preset support. |
| `get_model_preset_config` | `preset`, `endpoint?`, `model_id?`, `extended_thinking?` | Resolves `mock`, `ollama*`, `mlx*`, and `bedrock*` presets into env vars and Strands 1.x Python snippets with strict loopback validation for local endpoints. |
| `estimate_finops_cost` | `input_tokens`, `output_tokens`, `bedrock_model_id?`, `local_preset?`, `monthly_runs?` | Calculates Amazon Bedrock vs. local (`$0.00` API token billing) cost and monthly savings using clearly labeled published list-price assumptions. |
| `generate_telemetry_config` | `target` (`console` \| `otlp` \| `langfuse`), `service_name?`, `endpoint?` | Generates Strands 1.x `StrandsTelemetry` snippets and placeholder-only env checklists with loopback validation for plaintext local endpoints. |
| `check_cookbook_env_security` | `env_text?`, `workspace_path?` | Runs a read-only bounded static audit (max 50 small config files, no external symlink traversal) for `kb_id.txt`, AWS keys, private keys, Langfuse secrets, and non-loopback local endpoints. |

### Read-Only Resources

| URI | MIME Type | Contents |
| --- | --- | --- |
| `cookbook://recipes/catalog` | `application/json` | Full JSON catalog of all 10 cookbook use cases, 5 `1-Basic-agent` scripts, and supported presets. |
| `cookbook://pricing/assumptions` | `application/json` | Published AWS Bedrock on-demand list-price assumptions (USD per 1M tokens) vs. local `$0.00` API token cost and FinOps disclaimer. |
