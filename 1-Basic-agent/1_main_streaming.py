import argparse
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from strands import Agent

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _path in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from prompt_utils import apply_prompt_template  # noqa: E402

from cookbook.presets import create_model  # noqa: E402

os.environ.setdefault("BYPASS_TOOL_CONSENT", "false")

AGENT_NAME = "basic_agent"
DEFAULT_PROMPT = (
    "Hi, nice to meet you. I'm currently implementing the Strands Agents SDK. "
    "Can you provide me with a response listing 10 categories of animals?"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Basic streaming Strands Agent example.")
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
    agent = Agent(system_prompt=system_prompt, model=model)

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
