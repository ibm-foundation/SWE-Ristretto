"""Smoke test: Stirrup -> LiteLLM gateway (no Anthropic key, no web tools).

Checks, in order:
  1. the gateway answers a plain chat completion for --model
  2. a Stirrup Agent can call tools (code_exec) and the finish tool
  3. (--docker) the Docker code-exec backend works

Uses the same env vars as the rest of this repo's tooling:
  LITELLM_API_BASE, LITELLM_API_KEY

Run with the Stirrup venv (Python >= 3.12):
  /Users/andrewjda/LLMs/scarfbench/Stirrup/.venv/bin/python stirrup_smoke_test.py \
      --model aws/claude-sonnet-4-6
"""

import argparse
import asyncio
import os
import sys
import tempfile

from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.tools.code_backends.local import LocalCodeExecToolProvider


def make_client(model: str, max_tokens: int, context_window: int) -> ChatCompletionsClient:
    base = os.environ.get("LITELLM_API_BASE")
    key = os.environ.get("LITELLM_API_KEY")
    if not base or not key:
        sys.exit("Set LITELLM_API_BASE and LITELLM_API_KEY first.")
    base = base.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return ChatCompletionsClient(
        model=model,
        max_tokens=max_tokens,
        context_window_tokens=context_window,
        base_url=base,
        api_key=key,
        timeout=300,
    )


async def check_ping(client: ChatCompletionsClient) -> None:
    resp = await client._client.chat.completions.create(
        model=client.model_slug,
        messages=[{"role": "user", "content": "Reply with the single word: pong"}],
        max_tokens=20,
    )
    print(f"[1/2] gateway ok -> {resp.choices[0].message.content!r}")


async def check_agent(client: ChatCompletionsClient, use_docker: bool) -> None:
    if use_docker:
        from stirrup.tools.code_backends.docker import DockerCodeExecToolProvider

        provider = DockerCodeExecToolProvider.from_image("python:3.12-slim")
    else:
        provider = LocalCodeExecToolProvider()

    # Only the code-exec tool: no web search/fetch, like the SWE-Ristretto prompt requires.
    agent = Agent(client=client, name="smoke", tools=[provider], max_turns=8)
    out = tempfile.mkdtemp(prefix="stirrup_smoke_")
    async with agent.session(output_dir=out) as session:
        finish_params, _history, metadata = await session.run(
            "Using the shell, write the text 'hello from stirrup' to a file named hello.txt "
            "in the working directory, then `cat` it to verify, then finish "
            "(list hello.txt in the finish paths)."
        )
    saved = os.path.join(out, "hello.txt")
    ok = os.path.exists(saved) and "hello from stirrup" in open(saved).read()
    print(f"[2/2] agent finished: reason={getattr(finish_params, 'reason', finish_params)!r}")
    print(f"      output file saved={ok} ({saved})")
    print(f"      metadata={metadata}")
    if not ok:
        sys.exit(1)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="aws/claude-sonnet-4-6", help="model id as listed by the gateway's /v1/models")
    ap.add_argument("--max-tokens", type=int, default=8_192)
    ap.add_argument("--context-window", type=int, default=200_000)
    ap.add_argument("--docker", action="store_true", help="use DockerCodeExecToolProvider instead of local exec")
    args = ap.parse_args()

    client = make_client(args.model, args.max_tokens, args.context_window)
    await check_ping(client)
    await check_agent(client, args.docker)
    print("OK")


if __name__ == "__main__":
    asyncio.run(main())
