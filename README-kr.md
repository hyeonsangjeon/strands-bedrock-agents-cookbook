# Strands Bedrock Agents Cookbook

> [English Documentation (README.md)](README.md) | [포터블 에이전트 스킬 (SKILL.md)](SKILL.md)

![Strands](strands.png)

**Strands Agents SDK 1.x** 기반의 실전 AI 에이전트 **10종 쿡북**입니다. **Amazon Bedrock**, **로컬 Ollama**, **Apple Silicon MLX**, 그리고 **AWS 자격 증명 없이 즉시 검증 가능한 오프라인 결정론적 Mock 프리셋**을 모두 지원하며, Bedrock vs. 로컬 **FinOps 비용·지연 리포터**, **OpenTelemetry / Langfuse 트레이스 연동**, **외부 의존성 없는 Python 표준 라이브러리 stdio MCP 서버**를 함께 제공합니다.

---

## AWS 계정 없이 바로 시작하기 (`uv` + Python 3.12)

AWS 계정이나 API 키 없이도 10개 에이전트 예제를 로컬에서 즉시 실행하고 검증할 수 있습니다.

### 1. 오프라인 결정론적 검증 (자격 증명 0, 모델 다운로드 0)

```bash
# Python 3.12 고정 환경 동기화 (uv 필요)
uv sync --python 3.12 --extra dev --extra otel
cp .env.example .env

# 실제 Strands Agent + @tool 루프로 10개 에이전트 예제 오프라인 실행
uv run strands-cookbook --preset mock

# 로컬 Ollama / MLX 루프백 런타임 가용성 점검
uv run strands-cookbook --probe-local

# 1-Basic-agent 기본 예제 오프라인 실행
uv run python 1-Basic-agent/0_main.py --preset mock
uv run python 1-Basic-agent/4_main_python_repl_calculator.py --preset mock
```

### 2. 로컬 Ollama 실행 (엄격 루프백 `127.0.0.1:11434`)

```bash
uv sync --python 3.12 --extra ollama
ollama pull qwen3:8b
STRANDS_MODEL_PRESET=ollama-qwen3 OLLAMA_HOST=http://127.0.0.1:11434 \
  uv run strands-cookbook --use-case uc05_llm_cost_calculator
```

### 3. 로컬 Apple Silicon MLX 실행 (엄격 루프백 `127.0.0.1:8080/v1`)

```bash
uv sync --python 3.12 --extra mlx
# OpenAI 호환 MLX 로컬 서버 실행:
python -m mlx_lm.server --model mlx-community/Qwen2.5-7B-Instruct-4bit --port 8080

STRANDS_MODEL_PRESET=mlx-qwen2.5 MLX_BASE_URL=http://127.0.0.1:8080/v1 \
  uv run strands-cookbook --use-case uc05_llm_cost_calculator
```

> **보안 가드:** `OLLAMA_HOST`와 `MLX_BASE_URL`은 `http`/`https` 프로토콜과 루프백 호스트(`localhost`, `127.0.0.0/8`, `[::1]`)만 허용하며 URL 내 자격 증명(`user:pass@`)을 차단합니다. 클라우드 메타데이터 IP(`169.254.169.254`), `0.0.0.0`, 사설 LAN IP, 외부 도메인은 모두 거부됩니다.

---

## Amazon Bedrock vs. 로컬 모델 FinOps 비용·지연 비교

`uv run strands-cookbook-finops --input-tokens 2000 --output-tokens 500 --format markdown` (`llm_cost_utils.py`)로 생성된 표입니다.

### 공개 단가 가정치 (`published_list_price_assumption`) — 예시 워크플로우 (입력 2,000 / 출력 500 토큰)

| 모델 ID | 제공자 | 입력 ($/1M) | 출력 ($/1M) | 1회 예상 API 비용 | 월 1,000회 추정 비용 | 실측 라이브 지연 시간 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `us.anthropic.claude-sonnet-4-20250514-v1:0` | Bedrock | $3.000 | $15.000 | $0.0135 | $13.50 | 미측정 (AWS 자격 증명으로 직접 실행) |
| `us.anthropic.claude-3-5-haiku-20241022-v1:0` | Bedrock | $0.800 | $4.000 | $0.0036 | $3.60 | 미측정 (AWS 자격 증명으로 직접 실행) |
| `us.amazon.nova-pro-v1:0` | Bedrock | $0.800 | $3.200 | $0.0032 | $3.20 | 미측정 (AWS 자격 증명으로 직접 실행) |
| `us.amazon.nova-lite-v1:0` | Bedrock | $0.060 | $0.240 | $0.00024 | $0.24 | 미측정 (AWS 자격 증명으로 직접 실행) |
| `us.amazon.nova-micro-v1:0` | Bedrock | $0.035 | $0.140 | $0.00014 | $0.14 | 미측정 (AWS 자격 증명으로 직접 실행) |
| `ollama/qwen3:8b` | 로컬 Ollama | $0.000 | $0.000 | $0.00 | $0.00 | 미측정 (로컬 Ollama에서 직접 실행) |
| `mlx/mlx-community/Qwen2.5-7B-Instruct-4bit` | 로컬 MLX | $0.000 | $0.000 | $0.00 | $0.00 | 미측정 (Apple Silicon에서 직접 실행) |

> **정직한 측정 기준 안내:**
> - **공개 단가 가정치 vs. 실제 청구서:** Amazon Bedrock 토큰 단가는 추정을 위한 공개 온디맨드 리스트 단가 가정치(`published_list_price_assumption`)이며 실제 AWS 청구서와 리전·티어·프롬프트 캐싱에 따라 달라질 수 있습니다. 로컬 Ollama·MLX의 API 토큰 비용은 `$0.00`이나 사용자 하드웨어 감가상각 및 전력 비용은 별도입니다.
> - **실측 지연 분리:** CI 환경의 `execution_mode="mock_offline"` 측정치(인프로세스 1.6~7.4ms, stdio MCP 왕복 약 206ms)는 순수 Strands 하네스/도구 루프 오버헤드일 뿐 라이브 LLM 추론 시간이 아닙니다. 실제 모델 지연 시간은 로컬/클라우드 환경에서 `uv run strands-cookbook --preset <ollama|mlx|bedrock>`으로 직접 측정하세요.

---

## OpenTelemetry & Langfuse 트레이스 내보내기

`cookbook/observability.py`는 Strands Agents 1.x의 `StrandsTelemetry`를 감싸 오프라인 메모리 스팬 검증, 콘솔 출력, 일반 OTLP 수집기, Langfuse OTLP 연동을 지원하며 비밀 키·인증 헤더를 자동 마스킹합니다.

```bash
# 외부 네트워크 없이 실제 Strands OpenTelemetry 스팬 오프라인 수집 확인
uv run python examples/telemetry_export_example.py --mode memory

# 네트워크 호출 없이 Langfuse OTLP 엔드포인트 및 마스킹된 Basic Auth 설정 검증
uv run python examples/telemetry_export_example.py --mode langfuse-dryrun
```

```python
from cookbook.observability import configure_strands_telemetry

# 모드: "memory" | "console" | "otlp" | "langfuse"
telemetry, config, exporter = configure_strands_telemetry(
    mode="langfuse",  # LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST 사용
    service_name="strands-bedrock-agents-cookbook",
)
```

---

## 무의존성 MCP 서버 & 포터블 `SKILL.md` (3줄 설정)

`mcp_server/cookbook_mcp_server.py`는 **Python 표준 라이브러리만** 사용합니다(Python 3.10–3.15, 별도 `pip install` 불필요). 5개의 쿡북 도구(`list_cookbook_recipes`, `get_model_preset_config`, `estimate_finops_cost`, `generate_telemetry_config`, `check_cookbook_env_security`)와 2개의 읽기 전용 `cookbook://` 리소스를 제공합니다.

### Claude Code (`.mcp.json` 또는 CLI)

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

### Codex CLI (`~/.codex/config.toml`)

```toml
[mcp_servers.strands-cookbook]
command = "python3"
args = ["mcp_server/cookbook_mcp_server.py"]
cwd = "/path/to/strands-bedrock-agents-cookbook"
```

### Copilot CLI (`~/.copilot/mcp-config.json`)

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

크로스 에이전트 워크플로우 가이드는 루트의 [`SKILL.md`](SKILL.md)를 `~/.claude/skills/`, `~/.codex/skills/`, 또는 `~/.copilot/skills/`에 복사하거나 심볼릭 링크하여 바로 사용할 수 있습니다.

---

## 10가지 실전 에이전트 사용 사례

`Strands.ipynb`의 10가지 예제를 `uv run strands-cookbook --use-case <id> --preset <preset>` CLI로 실행할 수 있으며 오프라인 CI(`mock_offline`)에서 모두 검증됩니다.

| # | Use Case ID | 설명 | 오프라인 CI | 로컬 (`ollama`/`mlx`) |
| --- | --- | --- | :---: | :---: |
| 01 | `uc01_web_scraping` | Hacker News 기사 제목/링크 추출 및 CSV 저장 | 검증됨 | 지원 |
| 02 | `uc02_stock_analysis` | 20일 이동평균, 일별 수익률, 연율화 변동성 분석 | 검증됨 | 지원 |
| 03 | `uc03_insurance_claims` | 기상 이변 보험 청구 검증 및 DynamoDB 형식 저장 | 검증됨 | 지원 |
| 04 | `uc04_kb_internet_search` | 환경변수 기반 Bedrock KB(`BEDROCK_KB_ID`) + 뉴스 요약 | 검증됨 | 지원 |
| 05 | `uc05_llm_cost_calculator` | 커스텀 `@tool` FinOps 비용 계산기 (`llm_cost_utils.py`) | 검증됨 | 지원 |
| 06 | `uc06_dataframe_manipulation` | 급여 10% 보너스 계산, 30세 초과 필터링, 연령대 집계 | 검증됨 | 지원 |
| 07 | `uc07_pyspark_etl` | CSV 필터·라벨링·도시별 평균 집계 (PySpark + stdlib 폴백) | 검증됨 | 지원 |
| 08 | `uc08_ml_churn_pipeline` | 고객 이탈 합성 데이터 전처리, 80/20 분할, F1 평가 | 검증됨 | 지원 |
| 09 | `uc09_multi_agent_finance` | 3개 전문 금융 서브 에이전트 오케스트레이터 | 검증됨 | 지원 |
| 10 | `uc10_mcp_integration` | Strands `MCPClient`로 stdio `cookbook_mcp_server.py` 호출 | 검증됨 | 지원 |

---

## 모델 프리셋 & Extended Thinking (추론 모델)

`cookbook.presets.create_model` 한 줄로 오프라인 Mock, 로컬 Ollama/MLX, Amazon Bedrock 모델을 전환합니다.

```python
from strands import Agent
from cookbook.presets import create_model

# 오프라인 mock, 로컬 Ollama, Apple Silicon MLX, Amazon Bedrock 전환
model = create_model("ollama-qwen3")  # 또는 "mock", "mlx-qwen2.5", "bedrock-claude-4"
agent = Agent(model=model)

# Amazon Bedrock Claude 4 Sonnet + Extended/Interleaved Thinking
reasoning_model = create_model(
    "bedrock-claude-4",
    extended_thinking=True,
    thinking_budget=8000,
)
# AWS 없이 로컬 추론 모델 프리셋 사용:
# reasoning_model = create_model("ollama-deepseek-r1")
# reasoning_model = create_model("mlx-deepseek-r1")
```

---

## 설정 및 보안 가드레일

- **환경변수 관리 (`.env.example`):** `.env.example`을 `.env`(gitignore 처리)로 복사해 사용하세요. 루트 `kb_id.txt`는 제거 및 gitignore 처리되었으며, Knowledge Base ID는 `BEDROCK_KB_ID` 또는 `KNOWLEDGE_BASE_ID` 환경변수로 전달합니다.
- **`advanced_rag_utils.py` 환경변수 폴백:** `variables.json` 파일이 없어도 `load_variables()`가 `BEDROCK_KB_ID`, `AWS_DEFAULT_REGION`, `AWS_ACCOUNT_ID` 환경변수로 자동 폴백합니다.
- **안전한 도구 동의 기본값:** 모든 스크립트는 명시적 설정이 없는 한 `BYPASS_TOOL_CONSENT=false`를 유지합니다.
- **보안 회귀 테스트:** `tests/test_security_regression.py`에서 `kb_id.txt` 부재, 추적 파일 시크릿 스캔, 루프백 SSRF 차단, 미디어 용량 제한을 자동 검증합니다.

---

## 테스트 및 검증

```bash
# 전체 테스트 스위트 실행 (프리셋, 10개 예제, FinOps, OTel/Langfuse, MCP E2E, 보안)
uv run --python 3.12 pytest

# 린트 검사
uv run --python 3.12 ruff check cookbook mcp_server llm_cost_utils.py examples 1-Basic-agent tests

# 외부 의존성 없이 기본 python3으로 stdio MCP 서버 실행 검증
python3 -I -c "import json, subprocess; p = subprocess.Popen(['python3', '-I', 'mcp_server/cookbook_mcp_server.py'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True); out, _ = p.communicate(json.dumps({'jsonrpc':'2.0','id':1,'method':'ping'}) + '\n'); print(out.strip()); assert p.returncode == 0"
```

---

## 파일 구조

```text
.
├── .env.example                       # 환경변수 템플릿 (kb_id.txt 대체)
├── .python-version                    # uv용 Python 3.12 고정
├── pyproject.toml                     # uv 패키징, extras (tools/ollama/mlx/otel/dev), CLI
├── SKILL.md                           # 포터블 크로스 에이전트 스킬 및 3줄 MCP 설정
├── cookbook/
│   ├── presets.py                     # mock / ollama / mlx / bedrock 프리셋 + 루프백 가드
│   ├── use_cases.py                   # 10개 사용 사례 실행 구현
│   ├── runner.py                      # `strands-cookbook` CLI 러너 및 로컬 프로브
│   └── observability.py               # StrandsTelemetry OpenTelemetry & Langfuse 헬퍼
├── mcp_server/
│   └── cookbook_mcp_server.py         # 무의존성 Python 표준 라이브러리 stdio MCP 서버
├── examples/
│   └── telemetry_export_example.py    # 오프라인 OTel / Langfuse + FinOps 데모 스크립트
├── 1-Basic-agent/                     # 단계별 기본 에이전트 스크립트 5종 (--preset 지원)
├── Reasoning_Model_Claude/            # Claude 3.7/4.0 및 로컬 추론 모델 가이드·노트북
├── tests/                             # 단위·10개 예제·FinOps·MCP E2E·보안 회귀 테스트
├── llm_cost_utils.py                  # FinOps 비용/지연 리포터 및 CloudWatch @tool
├── advanced_rag_utils.py              # 환경변수 폴백을 지원하는 Bedrock RAG 유틸리티
├── Strands.ipynb                      # 10개 사용 사례 인터랙티브 노트북 (Strands 1.x)
├── research_agent_kb_internet.ipynb   # 리서치 에이전트 노트북 (환경변수 기반 KB ID)
├── README.md                          # 영문 문서
└── README-kr.md                       # 한글 문서
```

## 참고 자료

- [Strands Agents 공식 문서](https://strandsagents.com/)
- [Amazon Bedrock 문서](https://docs.aws.amazon.com/bedrock/)
- [Langfuse OpenTelemetry 연동 가이드](https://langfuse.com/docs/integrations/opentelemetry)
- [Model Context Protocol (MCP) 명세](https://modelcontextprotocol.io/)

## 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다. 자세한 내용은 [LICENSE](LICENSE) 파일을 참조하세요.

