#!/usr/bin/env python3
"""
Run a Stirrup agent (https://github.com/ArtificialAnalysis/Stirrup) on SWE-Ristretto
instances, producing a predictions.jsonl that ../eval/evaluate.py can score.

Sibling of run_claude.py / run_codex.py / run_gemini.py / run_mini.py: same dataset
loading, --env-file, --prompt-template, sharding, resume and failure-file semantics.

Difference in architecture: those runners install an agent CLI *inside* the instance
container. Stirrup's agent loop runs on the HOST; only its `code_exec` tool runs inside
the instance's own pre-built image (`ghcr_image_url`: repo at base_commit, right JDK +
build tool, warm dependency cache). So this runner always uses that image and needs no
build step. After the agent finishes, the patch is `git diff HEAD` taken inside the same
container (test-file edits excluded - the harness owns the tests).

Run it with the Stirrup venv (Python >= 3.12, `stirrup[docker]` installed):

    /path/to/Stirrup/.venv/bin/python run_stirrup.py \\
        --dataset ../example/data/instances_example.jsonl \\
        --instance-ids hub4j__github-api-2180 \\
        --model aws/claude-sonnet-4-6

Model access goes through an OpenAI-compatible endpoint (e.g. a LiteLLM gateway):
LITELLM_API_BASE (or LITELLM_BASE_URL / OPENAI_BASE_URL) + LITELLM_API_KEY (or
OPENAI_API_KEY), or --base-url. `--model` is passed to the endpoint verbatim.

Output: predictions_stirrup.jsonl ({instance_id, model_patch, model_name_or_path}),
agent_logs/[<run-tag>/]<id>.log (summary) and <id>.stirrup.json (full message trace).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import tempfile
import time
from pathlib import Path

try:
    from pydantic import BaseModel, Field
    from stirrup import Agent, Tool, ToolResult, ToolUseCountMetadata
    from stirrup.clients.chat_completions_client import ChatCompletionsClient
    from stirrup.utils.logging import AgentLogger
except ImportError as e:  # pragma: no cover
    sys.exit(f"Stirrup is not importable ({e}). Run this script with the Stirrup venv "
             "(Python >= 3.12, `uv pip install -e '<Stirrup>[docker]'`).")

from image_builder import GRADLE_INIT_GRADLE, MVN_SETTINGS_XML
from run_mini import (DATASET, DEFAULT_PROMPT_TEMPLATE, HERE, _ensure_xdg_runtime_dir,
                      _load_env_file, _merged_year, load, load_prompt_template, sh)
from stirrup_provider import RepoDockerCodeExecToolProvider

WORKDIR = "/workspace/repo"

SYSTEM_PROMPT = (
    "You are working in a Linux container. The code_exec tool runs each command in a fresh "
    "bash whose current directory is the root of the repository you must fix, so use relative "
    "paths; shell state (cd, exported variables) does not persist between calls. Edit files "
    "with shell commands (sed, python, cat <<'EOF' > file, ...). When you are done, call the "
    "finish tool."
)


class FinishParams(BaseModel):
    """Signal that the fix is complete."""

    reason: str = Field(description="Brief summary of the change you made, or why you could not fix the issue.")


FINISH_TOOL = Tool[FinishParams, ToolUseCountMetadata](
    name="finish",
    description="Call when you are done editing. Your uncommitted changes in the working tree are your submission.",
    parameters=FinishParams,
    executor=lambda p: ToolResult(content=p.reason, metadata=ToolUseCountMetadata()),
)

# Same container preparation run_mini.py applies with --base-from-image (see the long
# comments there for why): mirror config for the agent's own builds, `./mvnw` -> system
# mvn (it would otherwise download Maven from repo.maven.apache.org), and removal of
# stale build output left in the pushed layer (never descends into src/ or .git/).
SETUP_FILES = {
    "/root/.m2/settings.xml": MVN_SETTINGS_XML.encode(),
    "/root/.gradle/init.d/mirrors.gradle": GRADLE_INIT_GRADLE.encode(),
}
SETUP_CMDS = [
    f"find {WORKDIR} \\( -name src -o -name .git \\) -type d -prune "
    "-o -type d \\( -name target -o -name build \\) -exec rm -rf {} +",
    "{ [ -f mvnw ] && printf '#!/bin/sh\\nexec mvn \"$@\"\\n' > mvnw && chmod +x mvnw || true; }",
]

# Runs in the container after the agent stops. `git diff HEAD` (not the index) so a
# self-staging agent is still captured; `add -N` so brand-new source files are included.
# Test-file edits are excluded by pathspec (the harness applies its own tests), as is
# mvnw, which SETUP_CMDS rewrote. Crash dumps (core / qemu_*.core / hs_err_pid*.log, e.g.
# from an amd64 image running under emulation on an arm64 host) are deleted and excluded:
# they are binary, not part of any fix, and would make the patch unappliable.
PATCH_CMD = r"""cd {wd}
find . -name '.flattened-pom.xml' -delete 2>/dev/null || true
find . \( -name 'qemu_*.core' -o -name 'core.[0-9]*' -o -name 'hs_err_pid*.log' \) -type f -not -path './.git/*' -delete 2>/dev/null || true
git add -N . 2>/dev/null || true
git diff HEAD -- . ':(exclude,glob)**/src/test/**' ':(exclude,glob)src/test/**' ':(exclude)mvnw' \
    ':(exclude,glob)**/*.core' ':(exclude,glob)**/hs_err_pid*.log'
""".format(wd=WORKDIR)


def _ensure_docker_host(engine: str) -> None:
    """The Docker SDK talks to a socket; point it at podman's when engine=podman."""
    if os.environ.get("DOCKER_HOST") or engine != "podman":
        return
    sock = ""
    try:
        if sys.platform == "darwin":
            r = sh(["podman", "machine", "list", "--format", "{{.Name}}|{{.Default}}"])
            name = next((ln.split("|")[0].rstrip("*") for ln in r.stdout.splitlines()
                         if ln.split("|")[-1].strip() == "true"), "")
            if name:
                sock = sh(["podman", "machine", "inspect", name, "--format",
                           "{{.ConnectionInfo.PodmanSocket.Path}}"]).stdout.strip()
        else:
            sock = sh(["podman", "info", "--format", "{{.Host.RemoteSocket.Path}}"]).stdout.strip()
    except FileNotFoundError:
        sys.exit("--engine podman, but `podman` is not installed")
    if sock and os.path.exists(sock):
        os.environ["DOCKER_HOST"] = f"unix://{sock}"
        print(f"[docker-host] DOCKER_HOST={os.environ['DOCKER_HOST']}")
    else:
        print("[docker-host] could not locate the podman API socket; set DOCKER_HOST yourself "
              "if container start-up fails")


def make_client(a: argparse.Namespace) -> ChatCompletionsClient:
    base = (a.base_url or os.environ.get("LITELLM_API_BASE") or os.environ.get("LITELLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL"))
    key = os.environ.get("LITELLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not base or not key:
        sys.exit("Model endpoint not configured: set LITELLM_API_BASE + LITELLM_API_KEY "
                 "(or OPENAI_BASE_URL + OPENAI_API_KEY) in your shell / --env-file, or pass --base-url.")
    base = base.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return ChatCompletionsClient(
        model=a.model, max_tokens=a.max_tokens, context_window_tokens=a.context_window,
        base_url=base, api_key=key, reasoning_effort=a.reasoning_effort, timeout=600,
    )


def classify(patch: str, stop: str, err: str) -> str:
    """Status string; vocabulary matches the sibling runners."""
    if patch:
        return "ok"
    low = err.lower()
    if err:
        if any(s in low for s in ("failed to pull", "imagenotfound", "docker daemon", "podman", "apierror")):
            return f"image_error ({err[:160]})"
        if "authenticationerror" in low or "401" in low or "invalid_api_key" in low:
            return "auth_error (credentials not accepted; check --env-file / API key)"
        if "team_model_access_denied" in low or "not allowed to access model" in low or "permissiondenied" in low:
            return "model_access_denied (model id not in your team's allowlist)"
        if "notfounderror" in low or "model_not_found" in low or "404" in low:
            return "model_not_found (model id wrong for this endpoint)"
        if "ratelimit" in low or "429" in low:
            return "rate_limited (gateway / provider throttled this run)"
        return f"agent_error ({err[:160]})"
    if stop == "timeout":
        return "timeout (instance exceeded --timeout; no source edits made)"
    if stop == "max_turns":
        return "max_turns (agent hit --max-turns without making source edits)"
    return "empty_patch (agent made no source edits)"


async def extract_patch(provider: RepoDockerCodeExecToolProvider) -> str:
    res = await provider.run_command(PATCH_CMD, timeout=300)
    if res.error_kind or res.exit_code != 0:
        raise RuntimeError(f"patch extraction failed (rc={res.exit_code}, {res.error_kind}): {res.stderr[-300:]}")
    patch = res.stdout
    return patch if not patch or patch.endswith("\n") else patch + "\n"


def _usage(metadata: dict) -> dict:
    tu = metadata.get("token_usage") or []
    return {"turns": len(tu),
            "input": sum(t.input for t in tu), "answer": sum(t.answer for t in tu),
            "reasoning": sum(t.reasoning for t in tu),
            "code_exec_calls": sum(m.num_uses for m in metadata.get("code_exec") or [])}


async def solve_instance(inst: dict, a: argparse.Namespace, client: ChatCompletionsClient,
                         template, logdir: Path) -> dict:
    iid = inst["instance_id"]
    image = inst.get("ghcr_image_url")
    if not image:
        return {"instance_id": iid, "model_patch": "", "status": "image_error (no ghcr_image_url in dataset row)"}

    prompt = template.render(problem_statement=inst["problem_statement"])
    provider = RepoDockerCodeExecToolProvider(
        image, working_dir=WORKDIR, setup_files=SETUP_FILES, setup_cmds=SETUP_CMDS,
        shell_timeout=a.shell_timeout)
    agent = Agent(
        client=client, name="stirrup", max_turns=a.max_turns, system_prompt=SYSTEM_PROMPT,
        tools=[provider],  # code_exec only: no web tools (the prompt forbids internet use)
        finish_tool=FINISH_TOOL,
        logger=AgentLogger(show_spinner=False, level=logging.WARNING if a.quiet else logging.INFO))

    t0 = time.monotonic()
    stop, err, patch, history, metadata = "finished", "", "", [], {}
    try:
        with tempfile.TemporaryDirectory() as out_dir:
            async with agent.session(output_dir=out_dir, cache_on_interrupt=False) as session:
                try:
                    finish, history, metadata = await asyncio.wait_for(session.run(prompt), timeout=a.timeout)
                    stop = "finished" if finish is not None else "max_turns"
                except asyncio.TimeoutError:
                    stop = "timeout"
                except Exception as e:  # noqa: BLE001 - LLM/endpoint failures
                    stop, err = "error", f"{type(e).__name__}: {e}"
                patch = await extract_patch(provider)
    except Exception as e:  # noqa: BLE001 - image pull / container start / patch extraction
        err = err or f"{type(e).__name__}: {e}"
        stop = "error"

    status = classify(patch, stop, err)
    usage = _usage(metadata)
    summary = {"instance_id": iid, "model": a.model, "status": status, "stop_reason": stop, "error": err,
               "duration_s": round(time.monotonic() - t0, 1), "patch_bytes": len(patch), **usage}
    logdir.mkdir(parents=True, exist_ok=True)
    (logdir / f"{iid}.log").write_text("\n".join(f"{k}: {v}" for k, v in summary.items()) + "\n")
    try:
        trace = [[m.model_dump() for m in turn] for turn in history]
    except Exception as e:  # noqa: BLE001
        trace = f"<history not serializable: {e}>"
    (logdir / f"{iid}.stirrup.json").write_text(json.dumps({**summary, "history": trace}, default=str, indent=1))
    return {"instance_id": iid, "model_patch": patch, "status": status}


async def run_all(a: argparse.Namespace, dataset: dict, todo: list[str], template,
                  out_path: Path, failures_path: Path) -> tuple[int, int]:
    slug = re.sub(r"[^a-z0-9_.-]+", "-", a.run_tag.lower()).strip("-") if a.run_tag else ""
    logdir = HERE / "agent_logs" / slug if slug else HERE / "agent_logs"
    client = make_client(a)
    n_new = n_fail = 0
    with open(out_path, "a") as f, open(failures_path, "a") as ff:
        for iid in todo:
            print(f"[stirrup] {iid} ...", flush=True)
            res = await solve_instance(dataset[iid], a, client, template, logdir)
            print(f"         -> {res['status']} ({len(res['model_patch'])} byte patch)", flush=True)
            record = {"instance_id": iid, "model_patch": res["model_patch"],
                      "model_name_or_path": f"stirrup/{a.model}"}
            if res["status"] == "ok" or a.record_failures:
                f.write(json.dumps(record) + "\n"); f.flush(); n_new += 1
            else:
                ff.write(json.dumps({**record, "status": res["status"]}) + "\n"); ff.flush(); n_fail += 1
    return n_new, n_fail


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a Stirrup agent on SWE-Ristretto instances.")
    ap.add_argument("--dataset", default=str(DATASET),
                    help=f"local path to an instances.jsonl file. Default: {DATASET}")
    ap.add_argument("--instance-ids", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0, help="process at most N instances after resume-skip; 0 = all")
    ap.add_argument("--model", required=True, help="model id exactly as the endpoint lists it (GET /v1/models)")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint; default from LITELLM_API_BASE etc.")
    ap.add_argument("--engine", default="podman", choices=["podman", "docker"],
                    help="only used to locate the container API socket (sets DOCKER_HOST for podman)")
    ap.add_argument("--max-turns", type=int, default=100, help="Stirrup's own default is 30, too low for build/test loops")
    ap.add_argument("--shell-timeout", type=int, default=900, help="per code_exec command timeout, seconds")
    ap.add_argument("--timeout", type=float, default=1800, help="wall-clock budget per instance for the agent loop, seconds")
    ap.add_argument("--max-tokens", type=int, default=16_384, help="max completion tokens per model call")
    ap.add_argument("--context-window", type=int, default=128_000,
                    help="model context size; Stirrup summarises history at 70%% of this")
    ap.add_argument("--reasoning-effort", default=None, help="forwarded as reasoning_effort (low/medium/high ...)")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing --out file and start over")
    ap.add_argument("--shard", default=None, help="i/n: process only shard i of n (exclusive with --start/--end)")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--also-done", nargs="*", default=[], help="extra predictions files whose ids count as done")
    ap.add_argument("-q", "--quiet", action="store_true", help="less console output from the agent")
    ap.add_argument("--out", default=str(HERE / "predictions_stirrup.jsonl"))
    ap.add_argument("--record-failures", action="store_true",
                    help="write non-ok results into --out too (default: <out>.failures.jsonl, retried next run)")
    ap.add_argument("--env-file", default=None, help="KEY=VALUE file loaded into the environment (never overrides)")
    ap.add_argument("--prompt-template", default=str(DEFAULT_PROMPT_TEMPLATE))
    ap.add_argument("--year", type=int, choices=[2024, 2025, 2026], default=None)
    ap.add_argument("--run-tag", default="", help="namespaces agent_logs/ so concurrent runs don't collide")
    a = ap.parse_args()
    print(f"[args] {vars(a)}")

    template = load_prompt_template(Path(a.prompt_template))
    if a.env_file:
        _load_env_file(Path(a.env_file))
    if a.engine == "podman":
        _ensure_xdg_runtime_dir()
    _ensure_docker_host(a.engine)

    dataset = load(a.dataset)
    ids = a.instance_ids or sorted(dataset)
    if a.year is not None:
        before = len(ids)
        ids = [i for i in ids if _merged_year(dataset.get(i, {}).get("merged_at")) == a.year]
        print(f"[year] {before} -> {len(ids)} instances matched merged_at.year == {a.year}")

    out_path = Path(a.out)
    done: set[str] = set()

    def _load_done(p: Path) -> None:
        if not p.exists():
            return
        for line in p.read_text().splitlines():
            try:
                done.add(json.loads(line)["instance_id"])
            except (json.JSONDecodeError, KeyError):
                pass

    if out_path.exists() and not a.fresh:
        _load_done(out_path)
    elif a.fresh and out_path.exists():
        out_path.unlink()
    for extra in a.also_done:
        _load_done(Path(extra))
    if done:
        print(f"[resume] {len(done)} instances already done (incl --also-done); will skip.")

    if a.start is not None or a.end is not None:
        if a.shard:
            sys.exit("--start/--end is mutually exclusive with --shard")
        s = a.start or 0
        e = a.end if a.end is not None else len(ids)
        ids = ids[s:e]
        print(f"[range] [{s}:{e}) -> {len(ids)} instances assigned to this worker.")
    elif a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        ids = [x for idx, x in enumerate(ids) if idx % n == i]
        print(f"[shard] {i}/{n}: {len(ids)} instances assigned to this worker.")

    todo = [i for i in ids if i in dataset and i not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"[plan] processing {len(todo)} instance(s) (of {len(ids)} requested, {len(done)} already done)")

    failures_path = out_path.with_suffix(out_path.suffix + ".failures.jsonl")
    n_new, n_fail = asyncio.run(run_all(a, dataset, todo, template, out_path, failures_path))

    print(f"\nWrote {n_new} new predictions ({len(done) + n_new} total) -> {out_path}")
    if n_fail:
        print(f"Recorded {n_fail} failure(s) -> {failures_path} "
              f"(eligible for retry on next run; use --record-failures to disable)")
    print(f"Now score them:\n  python ../eval/evaluate.py --predictions {out_path}")


if __name__ == "__main__":
    main()
