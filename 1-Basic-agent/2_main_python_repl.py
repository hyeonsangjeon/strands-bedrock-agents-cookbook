import argparse
import ast
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from strands import Agent, tool

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _path in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from prompt_utils import apply_prompt_template  # noqa: E402

from cookbook.presets import create_model  # noqa: E402

try:
    from strands_tools import python_repl  # type: ignore[import-not-found]
except ImportError:

    @tool
    def python_repl(code: str) -> str:
        """Safe AST-only fallback when optional strands-agents-tools is not installed."""
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return json.dumps({"status": "syntax_error", "error": str(exc)})
        return json.dumps(
            {
                "status": "dry_run_fallback",
                "note": "Install optional extra 'uv sync --extra tools' for live strands_tools.python_repl.",
                "statement_count": len(tree.body),
                "code_preview": code[:200],
            }
        )


os.environ.setdefault("BYPASS_TOOL_CONSENT", "false")

AGENT_NAME = "basic_agent"
DEFAULT_PROMPT = (
    "Hello world를 출력하고 1부터 10까지의 합을 계산하는 파이썬 코드를 작성하고 검증해줘."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strands Agent with python_repl tool.")
    parser.add_argument(
        "--preset",
        default=None,
        help="Model preset (mock, ollama, mlx, bedrock, ...). Defaults to STRANDS_MODEL_PRESET or mock.",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt to send to the agent.")
    return parser.parse_args(argv)


async def run_streaming(preset: str | None, prompt: str) -> None:
    system_prompt = apply_prompt_template(
        prompt_name=AGENT_NAME,
        prompt_context={"AGENT_NAME": AGENT_NAME},
    )
    print("=== 시스템 프롬프트 ===")
    print(system_prompt)
    print("=====================")

    model = create_model(preset, streaming=True)
    agent = Agent(
        system_prompt=system_prompt,
        model=model,
        tools=[python_repl],
    )

    print("=== 스트리밍 응답 ===")
    result = await asyncio.to_thread(agent, prompt)
    print(result.message)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    asyncio.run(run_streaming(args.preset, args.prompt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
