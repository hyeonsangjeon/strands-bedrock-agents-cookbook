import argparse
import ast
import asyncio
import json
import operator
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from strands import Agent, tool

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _path in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from prompt_utils import apply_prompt_template  # noqa: E402

from cookbook.presets import create_model  # noqa: E402

_SAFE_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_arithmetic(expression: str) -> float:
    node = ast.parse(expression, mode="eval").body

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_UNARY_OPS:
            return float(_SAFE_UNARY_OPS[type(n.op)](_eval(n.operand)))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_BIN_OPS:
            return float(_SAFE_BIN_OPS[type(n.op)](_eval(n.left), _eval(n.right)))
        raise ValueError(f"Unsupported expression syntax: {expression!r}")

    return _eval(node)


try:
    from strands_tools import calculator, python_repl  # type: ignore[import-not-found]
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

    @tool
    def calculator(expression: str) -> str:
        """Safe AST arithmetic fallback when optional strands-agents-tools is not installed."""
        try:
            value = _safe_eval_arithmetic(expression)
        except Exception as exc:
            return json.dumps({"expression": expression, "error": str(exc)})
        return json.dumps({"expression": expression, "result": round(value, 6), "engine": "ast_fallback"})


os.environ.setdefault("BYPASS_TOOL_CONSENT", "false")

AGENT_NAME = "basic_agent"
DEFAULT_PROMPT = """
우리 회사는 3개 프로젝트에 투자했어:
- 프로젝트 A: 투자 50만원, 수익 75만원
- 프로젝트 B: 투자 80만원, 수익 100만원
- 프로젝트 C: 투자 120만원, 수익 180만원

각 프로젝트의 ROI를 계산하고, Python으로 평균 ROI와 표준편차를 구해서
어떤 프로젝트가 가장 효율적이고 안정적인지 분석해줘.
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strands Agent combining python_repl and calculator tools."
    )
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
    model = create_model(preset, streaming=True)
    agent = Agent(
        system_prompt=system_prompt,
        model=model,
        tools=[python_repl, calculator],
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

