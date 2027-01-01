#!/usr/bin/env python3
"""
Run Anthropic Claude Code CLI as the solving agent on SWE-Rebench-EJ instances,
producing a predictions.jsonl that evaluate.py can score.

Sibling of ../codex_runner/run_codex.py and ../gemini_runner/run_gemini.py.
CLI surface, file layout, sharding, resume semantics, env-file handling,
JDK_REGISTRY override, XDG_RUNTIME_DIR self-heal, `--record-failures` behavior,
and the predictions / failures JSONL schema all match its siblings — a user
who knows one knows this one.

Safety model (two layers of isolation):
  1. The agent runs INSIDE the instance's container (repo at base_commit, the
     right JDK + build tool, NO test_patch, NO gold patch). It can only
     see/modify that repo checkout.
  2. Claude Code CLI is invoked with `--dangerously-skip-permissions` so it
     auto-approves file edits and shell commands without prompting. Because
     the whole thing is already in a throwaway container, an escape only
     touches the container, not your host.

The agent is given ONLY the `problem_statement` (never the gold `patch` or
`test_patch`). After it finishes, we take `git diff` of the repo (with
`git add -N .` first, so brand-new files are included) as the candidate
`model_patch`.

Usage:
    # Default: runs the native Claude Code CLI with direct-to-Anthropic auth.
    # Supply credentials either as real env vars, or via --env-file (recommended
    # for cluster nodes / CI, since it never overrides already-set process env):
    #   echo 'ANTHROPIC_API_KEY=sk-ant-...' > claude.env
    #   python run_claude.py --env-file claude.env
    # A LiteLLM / enterprise proxy speaking Anthropic wire on /v1/messages is
    # opt-in only, via the same file:
    #   ANTHROPIC_API_KEY=<gateway-key>
    #   ANTHROPIC_BASE_URL=https://your-litellm.example.com

    python run_claude.py                            # local JSONL, default path
    python run_claude.py --dataset path/to/instances.jsonl
    python run_claude.py --instance-ids google__jimfs-435
    python run_claude.py --model claude-opus-4-8 --engine podman
    python run_claude.py --dataset path/to/instances.jsonl --shard 0/2 \\
        --out preds_p1.jsonl --env-file claude.env --record-failures

Output: predictions.jsonl ({instance_id, model_patch, model_name_or_path}) +
per-instance agent logs under agent_logs/.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import jinja2

from image_builder import (
    MVN_SETTINGS_XML,
    GRADLE_INIT_GRADLE,
    checkout_block,
    jdk_image_live,
    tool_version_install_block,
    java_version_check_block,
)

HERE = Path(__file__).resolve().parent
DATASET = HERE.parent / "huggingface_release" / "data" / "instances.jsonl"
DEFAULT_PROMPT_TEMPLATE = HERE / "prompt_template.jinja"


def load_prompt_template(path: Path) -> jinja2.Template:
    """Compile the Jinja2 prompt template. Must reference `{{ problem_statement }}`
    — rendered host-side, once per instance, before the fully-rendered text is
    shipped into the container."""
    if not path.exists():
        sys.exit(f"--prompt-template not found: {path}")
    text = path.read_text()
    if "problem_statement" not in text:
        sys.exit(f"--prompt-template {path} never references problem_statement")
    return jinja2.Environment(
        undefined=jinja2.StrictUndefined, keep_trailing_newline=True
    ).from_string(text)

# Installed from the official nodejs.org binary tarball rather than nodesource's
# apt-repo setup script: the setup script depends on deb.nodesource.com staying
# reachable through our egress path, and it started 403'ing under sustained
# concurrent build load (a CDN/WAF rate-limit, not an apt/OS issue) — silently
# leaving nodejs installed without npm on the previous nodesource-based recipe.
NODE_VERSION = "20.18.1"
# The tarball arch is derived from the image (dpkg: amd64 -> x64, arm64 -> arm64)
# so builds also work on arm64 hosts (e.g. Apple Silicon podman), not just x86-64.
NODE_VERSION_INSTALL = f"""RUN NODE_ARCH=$(dpkg --print-architecture | sed 's/amd64/x64/') \\
    && curl -fsSL https://nodejs.org/dist/v{NODE_VERSION}/node-v{NODE_VERSION}-linux-$NODE_ARCH.tar.gz -o /tmp/node.tar.gz \\
    && tar -xzf /tmp/node.tar.gz -C /opt && rm /tmp/node.tar.gz \\
    && ln -sfn /opt/node-v{NODE_VERSION}-linux-$NODE_ARCH /opt/node \\
    && ln -sf /opt/node/bin/node /usr/local/bin/node \\
    && ln -sf /opt/node/bin/npm /usr/local/bin/npm \\
    && ln -sf /opt/node/bin/npx /usr/local/bin/npx \\
    && npm --version
ENV PATH="/opt/node/bin:${{PATH}}\""""

def _load_env_file(path: Path) -> None:
    """Load a simple KEY=VALUE file into os.environ. Dependency-free (no dotenv).

    Honors:
      - blank lines and `# ...` comments
      - optional `export ` prefix
      - surrounding single or double quotes around the value
    Does NOT override variables already set in os.environ — the live shell
    stays authoritative, so a cluster node can override individual values via
    `--export=KEY=VAL` (SLURM) or a wrapper script."""
    if not path.exists():
        sys.exit(f"--env-file not found: {path}")
    n_loaded = n_skipped = 0
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if (val.startswith('"') and val.endswith('"')) or \
           (val.startswith("'") and val.endswith("'")):
            val = val[1:-1]
        if key in os.environ:
            n_skipped += 1
        else:
            os.environ[key] = val
            n_loaded += 1
    print(f"[env-file] {path.name}: loaded {n_loaded} vars, skipped "
          f"{n_skipped} already in environ")


def _ensure_xdg_runtime_dir() -> None:
    """podman's rootless mode reads $XDG_RUNTIME_DIR; on batch schedulers this
    is often unset or points at a directory the job can't write to. If unset
    or unwritable, mint one under $TMPDIR (or /tmp) and register cleanup."""
    import atexit, uuid
    cur = os.environ.get("XDG_RUNTIME_DIR")
    ok = False
    if cur and Path(cur).is_dir():
        try:
            probe = Path(cur) / f".probe-{os.getpid()}"
            probe.touch(); probe.unlink()
            ok = True
        except OSError:
            ok = False
    if ok:
        return
    root = os.environ.get("TMPDIR", "/tmp")
    target = Path(root) / f"podman-runtime-{os.getuid()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    target.mkdir(mode=0o700, exist_ok=True)
    os.environ["XDG_RUNTIME_DIR"] = str(target)
    atexit.register(lambda p=target: shutil.rmtree(p, ignore_errors=True))
    print(f"[xdg] set XDG_RUNTIME_DIR={target} (was {cur or 'unset'} - missing or "
          f"unwritable; common on LSF/SLURM batch nodes)")


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def sh_stream(cmd, log_path: Path, prefix: str = "", append: bool = False,
              echo: bool = True, timeout: float | None = None) -> tuple:
    """Run `cmd`, writing combined stdout+stderr line-by-line to `log_path` in
    real time. When `echo` is True, each line is also printed to the console
    live; when False, output goes to the log file only. If `timeout` is set
    (seconds), the process is killed after that many seconds of wall-clock —
    useful for large bulk runs where one stuck instance shouldn't hang the
    whole batch.
    Returns (full_output_str, returncode) where returncode = -9 on timeout-kill."""
    import time
    log_path.parent.mkdir(parents=True, exist_ok=True)
    chunks = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    deadline = (time.monotonic() + timeout) if timeout else None
    timed_out = False
    with open(log_path, "a" if append else "w", buffering=1) as logf:
        for line in proc.stdout:
            chunks.append(line)
            logf.write(line)
            logf.flush()
            if echo:
                sys.stdout.write(f"{prefix}{line}")
                sys.stdout.flush()
            if deadline and time.monotonic() > deadline:
                timed_out = True
                msg = f"\n[timeout] killing process after {timeout}s\n"
                # Append to both the persistent log AND the in-memory `chunks`
                # so the caller's `out` string carries the marker. Without this
                # append the runner classifies timeouts as `empty_patch`
                # because the classifier scans `out` for "[timeout] killing".
                chunks.append(msg)
                logf.write(msg)
                if echo:
                    sys.stdout.write(prefix + msg)
                proc.kill()
                break
        proc.wait()
    return "".join(chunks), (-9 if timed_out else proc.returncode)


def load(source: str) -> dict:
    """Load a dataset from a local JSONL path."""
    p = Path(source)
    if not p.exists():
        sys.exit(f"Dataset file not found: {source}")
    return {json.loads(l)["instance_id"]: json.loads(l)
            for l in p.read_text().splitlines() if l.strip()}


def _merged_year(m) -> int | None:
    """merged_at is normally a plain ISO-8601 string, but handle a datetime
    too in case a future local format parses it already."""
    if m is None:
        return None
    y = getattr(m, "year", None)
    if y is not None:
        return y
    try:
        return datetime.fromisoformat(str(m)).year
    except ValueError:
        return None


def agent_dockerfile(inst: dict, base_from_image: bool = False) -> str:
    """Instance image (repo @ base_commit, correct JDK/build tool) + Node & the
    Claude Code CLI. NOTE: the test_patch and gold patch are deliberately NOT
    present here.

    When base_from_image is True, start FROM the instance's own pushed, pre-built
    image (`inst["ghcr_image_url"]` — repo already at base_commit, correct JDK, warm
    build cache) and only layer Node + the Claude Code CLI on top — skipping the
    eclipse-temurin base, the runtime git clone/checkout, and the build-tool install
    (all baked into the pushed image). Note the pushed tag varies per instance (`:v1`
    or `:v2` in the current dataset) — always read it from `ghcr_image_url` rather
    than assuming one tag for every instance.

    Build context must also carry settings.xml/init.gradle (image_builder's
    MVN_SETTINGS_XML/GRADLE_INIT_GRADLE) — see run_instance()."""
    java = inst["java_version"] or 17
    ic = inst["install_config"]
    # We pin the CLI version so behavior stays reproducible across sessions.
    # Bump this when you want to pick up new features; make sure to smoke-test
    # first.
    claude_cli_version = os.environ.get("CLAUDE_CLI_VERSION", "2.1.199")
    # Node (for Claude Code CLI) + the CLI itself — shared by both bases: the pushed
    # image has JDK + build tool + warm cache but NOT Node/npm.
    node_install = f"""RUN apt-get update && apt-get install -y git curl unzip ca-certificates \\
    && rm -rf /var/lib/apt/lists/*
{NODE_VERSION_INSTALL}
RUN npm install -g @anthropic-ai/claude-code@{claude_cli_version}"""
    if base_from_image:
        # pushed image = repo @ base_commit + JDK + build tool + warm cache; only add
        # Node/CLI. docker_harness's pushed images bake in NO Maven/Gradle mirror
        # config, so the agent's own live build/test iteration would otherwise hit
        # repo.maven.apache.org 429s / unreachable plugins.gradle.org directly — same
        # fix as the live-clone path below.
        return f"""FROM {inst['ghcr_image_url']}
COPY settings.xml /root/.m2/settings.xml
COPY init.gradle /root/.gradle/init.d/mirrors.gradle
{node_install}
WORKDIR /workspace/repo
"""
    image = jdk_image_live(java)
    # Fetch just the target commit as a shallow object (a few MB) rather than
    # a full-history clone (many hundreds of MB for repos like BaseXdb/basex).
    # We retry both the init/fetch and checkout — GitHub occasionally kills
    # HTTP/2 sideband midway ("RPC failed; Error in the HTTP2 framing layer")
    # under load, especially when N shards fetch the same big repo in parallel.
    # Retry loop: 3 attempts with 15s backoff. If all 3 fail, the build errors
    # out just like before — the failure surfaces to the failures sidecar and
    # the instance becomes eligible for a later retry pass.
    # tool_version_install_block() / java_version_check_block() both read the
    # repo's own files, so they must run after the checkout below — not
    # before, like the old apt-install did.
    return f"""FROM {image}
{node_install}
COPY settings.xml /root/.m2/settings.xml
COPY init.gradle /root/.gradle/init.d/mirrors.gradle
WORKDIR /workspace
{checkout_block(inst['repo'], inst['base_commit'])}
{tool_version_install_block(ic)}
{java_version_check_block(java)}
WORKDIR /workspace/repo
"""


# Runs inside the container. Feeds the issue to Claude Code, then prints the
# diff between two unmistakable markers so the host can extract just the
# patch. The full agent stream (JSONL) is captured between the AGENT markers.
#
# Why `claude --print`: `--print` is the headless subcommand that runs Claude
# Code non-interactively, streams its answer, and exits — the equivalent of
# codex's `codex exec` and gemini's `gemini -p`.
#
# Why `--dangerously-skip-permissions`: without this the CLI prompts on every
# file edit / shell command; in a non-TTY container that hangs forever. We're
# already in a throwaway container, so blanket-allow is safe.
#
# Why `--output-format stream-json --verbose`: emits one JSON event per line
# (message chunks, tool calls, tool results, ...) instead of ANSI-formatted
# terminal output, so the captured log stays clean and parseable.
#
# LiteLLM / enterprise proxy: Claude Code natively reads $ANTHROPIC_BASE_URL
# — if LiteLLM (or any gateway that speaks Anthropic wire on /v1/messages) is
# set there, the CLI Just Works. No config file dance like codex needs.
INNER = r"""
set -e
cd /workspace/repo
# INSTR_B64 already carries the FULLY RENDERED instruction text (template +
# this instance's problem_statement rendered host-side via Jinja2, before any
# shell involvement) — just base64-decode it, no bash splicing needed.
INSTR=$(echo "$INSTR_B64" | base64 -d)
echo '<<<AGENT_START>>>'
# Feed the prompt on STDIN, not as a positional argument. Claude Code's
# multi-value flags (`--allowedTools TOOL...`, `--add-dir DIR...`) are greedy
# and will swallow anything after them, including what we intend to be the
# prompt — leading to "Input must be provided either through stdin or as a
# prompt argument". Stdin-feed sidesteps that entirely.
# Opt-in only: CLAUDE_EFFORT is unset unless --reasoning-effort was passed to
# the runner, in which case this appends --effort <value> verbatim. Empty by
# default so unflagged runs are byte-identical to before this was added.
EFFORT_ARGS=""
if [ -n "$CLAUDE_EFFORT" ]; then
  EFFORT_ARGS="--effort $CLAUDE_EFFORT"
fi
printf '%s' "$INSTR" | claude --print \
    --dangerously-skip-permissions \
    --model "$CLAUDE_MODEL" \
    --output-format stream-json \
    --verbose \
    --allowedTools Bash Edit Write Read Glob Grep \
    --add-dir /workspace/repo $EFFORT_ARGS 2>&1
echo "AGENT_EXIT=$?"
echo '<<<AGENT_END>>>'
# Discard any accidental test-file edits — the harness owns the tests.
git checkout -- '*/src/test/*' 'src/test/*' 2>/dev/null || true
# Delete build-generated files the agent never touched (flatten-maven-plugin's
# .flattened-pom.xml is regenerated on every `mvn test`/`package`, is usually
# untracked, and can appear across dozens of modules) — left alone, `git add
# -N .` below marks them as new files and the diff balloons with boilerplate
# that isn't the model's work. A large enough burst has been observed to hit
# a container-side stdout EAGAIN ("write error: Resource temporarily
# unavailable") that truncates the patch entirely before <<<PATCH_END>>>.
find . -name '.flattened-pom.xml' -delete 2>/dev/null || true
# Mark untracked files as intent-to-add so the diff includes new files
# (e.g. brand-new src/main/.../Foo.java that the agent created). Without
# this, plain `git diff` only shows changes to tracked files and we silently
# drop the agent's new-file work.
git add -N . 2>/dev/null || true
# Diff against HEAD, not the index: if the agent itself ran `git add` while
# inspecting its own work (e.g. `git status`/`git diff --cached`), a plain
# `git diff` shows nothing for that file once its staged content matches the
# worktree — the agent's real, on-disk edits silently vanished from the
# patch. `git diff HEAD` covers staged + unstaged changes together.
echo '<<<PATCH_START>>>'
git diff HEAD
echo '<<<PATCH_END>>>'
"""


def _between(text: str, start: str, end: str) -> str:
    # Match markers only as standalone lines (as the harness's own `echo`
    # commands print them), not wherever the literal text happens to occur.
    # `ps -ef`/`ps aux` run by the agent as a tool call can leak the harness's
    # own INNER script source (it's PID 1's cmdline) into the transcript,
    # embedding these exact marker strings mid-line inside a JSON/log blob
    # well before the real ones are echoed — a naive substring search grabs
    # that spurious pair instead of the real patch/transcript.
    s = re.search(rf"^{re.escape(start)}$", text, re.MULTILINE)
    e = re.search(rf"^{re.escape(end)}$", text, re.MULTILINE)
    if s and e and e.start() > s.end():
        return text[s.end():e.start()].strip("\n")
    return ""


def run_instance(inst: dict, model: str, engine: str, keep_image: bool,
                 echo: bool = True, timeout: float | None = None,
                 prompt_template: jinja2.Template | None = None,
                 run_tag: str = "", reasoning_effort: str | None = None,
                 base_from_image: bool = False) -> dict:
    iid = inst["instance_id"]
    slug = re.sub(r"[^a-z0-9_.-]+", "-", run_tag.lower()).strip("-") if run_tag else ""
    tag = f"swerebench-claude/{slug + '/' if slug else ''}{iid.lower()}"
    logdir = HERE / "agent_logs" / slug if slug else HERE / "agent_logs"
    logdir.mkdir(parents=True, exist_ok=True)
    log_path = logdir / f"{iid}.log"
    with tempfile.TemporaryDirectory() as ctx_s:
        ctx = Path(ctx_s)
        (ctx / "Dockerfile").write_text(agent_dockerfile(inst, base_from_image=base_from_image))
        (ctx / "settings.xml").write_text(MVN_SETTINGS_XML)
        (ctx / "init.gradle").write_text(GRADLE_INIT_GRADLE)
        print(f"[{iid}] building image{' (streaming)' if echo else ' (logging to file)'}...")
        build_out, build_rc = sh_stream([engine, "build", "-t", tag, str(ctx)],
                                        log_path, prefix=f"[{iid} build] ", echo=echo)
        if build_rc != 0:
            if "toomanyrequests" in build_out or "pull rate limit" in build_out:
                status = "registry_rate_limited (set JDK_REGISTRY=public.ecr.aws/docker/library/eclipse-temurin)"
            else:
                status = "build_error"
            return {"instance_id": iid, "model_patch": "", "status": status}

    # `--model` is passed through verbatim. Claude Code accepts model aliases
    # (`opus`, `sonnet`, `fable`) or full ids (`claude-opus-4-8`). LiteLLM
    # gateways may also accept "provider/alias" routing keys; whatever you
    # pass here goes through untouched.
    instr = prompt_template.render(problem_statement=inst["problem_statement"])
    cmd = [engine, "run", "--rm",
           "-e", f"CLAUDE_MODEL={model}",
           # Fully-rendered instruction text (template + this instance's
           # problem_statement, spliced host-side), base64'd so any content
           # is shell-safe; INNER just base64-decodes it, no bash splicing.
           "-e", f"INSTR_B64={base64.b64encode(instr.encode()).decode()}",
           # Claude Code refuses `--dangerously-skip-permissions` when running
           # as root unless IS_SANDBOX is set. Our container is already a
           # throwaway sandbox, so we opt in explicitly. Without this the CLI
           # exits with: "cannot be used with root/sudo privileges".
           "-e", "IS_SANDBOX=1"]
    if reasoning_effort:
        cmd += ["-e", f"CLAUDE_EFFORT={reasoning_effort}"]

    # Optional: mount a hand-curated ~/.claude config dir on the host into the
    # container so users can ship their own settings.json / hooks / etc.
    host_config = os.environ.get("CLAUDE_HOST_CONFIG_DIR")
    if host_config and Path(host_config).is_dir():
        cmd += ["-v", f"{host_config}:/root/.claude:rw"]

    # Auth forwarding. Claude Code natively reads:
    #   ANTHROPIC_API_KEY      — required unless using 3P provider creds
    #   ANTHROPIC_BASE_URL     — LiteLLM / gateway URL (unlike codex, this
    #                            works out-of-the-box; no config.toml needed)
    #   ANTHROPIC_AUTH_TOKEN   — alt auth mechanism some gateways expect
    #   AWS_*                  — Bedrock (auto-detected if CLAUDE_CODE_USE_BEDROCK=1)
    #   GOOGLE_APPLICATION_CREDENTIALS — Vertex (CLAUDE_CODE_USE_VERTEX=1)
    #   ANTHROPIC_MODEL / ANTHROPIC_DEFAULT_HAIKU_MODEL — override defaults
    base_url_vars = ("ANTHROPIC_BASE_URL",)
    host_local = False
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
                "ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                "ANTHROPIC_SMALL_FAST_MODEL",
                "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX",
                "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                "AWS_SESSION_TOKEN", "AWS_REGION", "AWS_DEFAULT_REGION",
                "AWS_PROFILE", "AWS_BEDROCK_MODEL_ID",
                "GOOGLE_APPLICATION_CREDENTIALS", "CLOUD_ML_REGION",
                "ANTHROPIC_VERTEX_PROJECT_ID",
                # Beta / feature flags occasionally needed by LiteLLM configs
                "ANTHROPIC_BETAS", "DISABLE_TELEMETRY",
                ) + base_url_vars:
        val = os.environ.get(var)
        if not val:
            continue
        # If the gateway is host-local, rewrite it so the container can reach
        # the host (podman: host.containers.internal; docker: host.docker.internal).
        if var in base_url_vars and re.search(r"(localhost|127\.0\.0\.1|0\.0\.0\.0)", val):
            host_alias = "host.containers.internal" if engine == "podman" else "host.docker.internal"
            val = re.sub(r"localhost|127\.0\.0\.1|0\.0\.0\.0", host_alias, val)
            host_local = True
        cmd += ["-e", f"{var}={val}"]

    # If GOOGLE_APPLICATION_CREDENTIALS points at a file on the host, bind-mount
    # it in at the same path so the Vertex client inside the container can
    # read it. Applies only when we're actually using Vertex.
    gac = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if gac and Path(gac).is_file() and os.environ.get("CLAUDE_CODE_USE_VERTEX"):
        cmd += ["-v", f"{gac}:{gac}:ro"]

    if host_local:
        cmd += ["--add-host", "host.docker.internal:host-gateway"]

    cmd += [tag, "bash", "-lc", INNER]
    print(f"[{iid}] running agent{' (streaming)' if echo else ' (logging to file)'}...")
    out, _ = sh_stream(cmd, log_path, prefix=f"[{iid}] ", append=True, echo=echo,
                       timeout=timeout)
    if not keep_image:
        sh([engine, "rmi", "-f", tag])
        # --base-from-image: every instance has its OWN ~1-4GB pushed base image
        # (unlike the cold path's single shared eclipse-temurin), so leaving them
        # cached fills the disk after a few dozen instances. Reclaim the base once
        # the agent image is gone. Use a NON-forced rmi so it safely REFUSES (leaving
        # the image) while a concurrent run still has a child agent image/container
        # on the same shared tag — whichever run finishes that instance last
        # reclaims it; a later build just re-pulls if needed. No -f => never breaks
        # another run's live build.
        if base_from_image:
            sh([engine, "rmi", inst["ghcr_image_url"]])

    patch = _between(out, "<<<PATCH_START>>>", "<<<PATCH_END>>>")
    if patch and not patch.endswith("\n"):
        patch += "\n"
    agent = _between(out, "<<<AGENT_START>>>", "<<<AGENT_END>>>")
    # Surface why a patch is empty so the user isn't left guessing. Status
    # strings mirror run_codex.py / run_gemini.py wherever the failure mode
    # is the same.
    if patch:
        status = "ok"
    elif "[timeout] killing process" in out:
        status = "timeout (instance exceeded --timeout; partial work discarded)"
    elif ("Invalid API key" in agent
          or "invalid_api_key" in agent.lower()
          or ("401" in agent and "authentication" in agent.lower())):
        status = "auth_error (credentials not accepted; check ANTHROPIC_API_KEY / --env-file)"
    elif ("model_not_found" in agent.lower()
          or '"code":404' in agent or "code: 404" in agent
          or "unknown model" in agent.lower()
          or "is not a recognized model" in agent.lower()):
        status = "model_not_found (model id wrong for this auth, or auth not forwarded)"
    elif ("rate_limit" in agent.lower()
          or "rate limit" in agent.lower()
          or '"type":"overloaded_error"' in agent):
        status = "rate_limited (gateway / Anthropic throttled this run)"
    elif "permission_error" in agent.lower() or "access denied" in agent.lower():
        status = "model_access_denied (model id not in your allowlist)"
    elif "AGENT_EXIT=0" not in agent and "AGENT_EXIT=" in agent:
        status = "agent_error (see agent_logs/%s.log)" % iid
    else:
        status = "empty_patch (agent made no source edits)"
    return {"instance_id": iid, "model_patch": patch, "status": status}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Anthropic Claude Code CLI on SWE-Rebench-EJ examples.")
    ap.add_argument("--dataset", default=str(DATASET),
                    help=f"local path to an instances.jsonl file. Default: {DATASET}")
    ap.add_argument("--instance-ids", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0,
                    help="process at most N instances (after the resume-skip); 0 = all")
    ap.add_argument("--model", default="claude-opus-4-8",
                    help="claude --model value. Common: 'opus', 'sonnet', "
                         "'fable', or a full id like 'claude-opus-4-8'. When "
                         "talking to a LiteLLM gateway, pass whatever alias "
                         "your gateway routes on (e.g. 'anthropic/opus-4.8').")
    ap.add_argument("--engine", default="podman")
    ap.add_argument("--keep-image", action="store_true")
    ap.add_argument("--timeout", type=float, default=1800,
                    help="kill an instance's container after N seconds (default 1800 "
                         "= 30min). One stuck instance won't hang a 942-instance run.")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore any existing predictions.jsonl and start over")
    ap.add_argument("--shard", default=None,
                    help="process only shard i/n of the instance list (e.g. 0/2). For "
                         "running parallel workers over disjoint slices. Pair each "
                         "shard with its own --out so they don't write the same file.")
    ap.add_argument("--start", type=int, default=None,
                    help="contiguous slice: first instance index (inclusive)")
    ap.add_argument("--end", type=int, default=None,
                    help="contiguous slice: last instance index (exclusive)")
    ap.add_argument("--also-done", nargs="*", default=[],
                    help="extra predictions.jsonl files whose instance_ids count as done. "
                         "Use to keep parallel shards from re-running each other's work.")
    ap.add_argument("-q", "--quiet", action="store_true",
                    help="don't stream build+agent output to stdout; write it only to "
                         "agent_logs/<id>.log (default: stream live to both)")
    ap.add_argument("--out", default=str(HERE / "predictions.jsonl"))
    ap.add_argument("--record-failures", action="store_true",
                    help="record non-ok results (build_error, timeout, auth_error, ...) "
                         "as predictions too. Default OFF: failures go to a sibling "
                         "<out>.failures.jsonl and the instance becomes eligible for "
                         "retry on the next run.")
    ap.add_argument("--env-file", default=None,
                    help="recommended way to supply credentials: path to a "
                         "KEY=VALUE .env file (lines starting with # are comments). "
                         "Loads ANTHROPIC_API_KEY (direct-to-Anthropic, the default "
                         "path) plus optionally ANTHROPIC_BASE_URL (only if you "
                         "want to route through a gateway/proxy instead) into the "
                         "process environment before launching workers. Useful on "
                         "cluster nodes that don't inherit your shell env. Existing "
                         "process env is NOT overridden.")
    ap.add_argument("--prompt-template", default=str(DEFAULT_PROMPT_TEMPLATE),
                    help="path to a Jinja2 template file referencing "
                         "{{ problem_statement }}, rendered host-side per "
                         f"instance. Default: {DEFAULT_PROMPT_TEMPLATE}")
    ap.add_argument("--year", type=int, choices=[2024, 2025, 2026], default=None,
                    help="only process instances whose PR was merged in the given year "
                         "(matched against the dataset's `merged_at` field). Omit to "
                         "process all years.")
    ap.add_argument("--run-tag", default="",
                    help="namespace image tags / agent_logs/ under this slug, so "
                         "concurrent processes (e.g. different models) don't collide "
                         "on the same instance's image tag / log path.")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh", "max"],
                    default=None,
                    help="opt-in: forwarded verbatim as claude-code's own --effort flag. "
                         "Omit for today's default behavior (unchanged).")
    ap.add_argument("--base-from-image", action="store_true",
                    help="build each agent container FROM the instance's own pushed, "
                         "pre-built image (the dataset's ghcr_image_url field — repo @ "
                         "base_commit + JDK + warm build cache) instead of the cold "
                         "eclipse-temurin + git-clone path; only Node + the Claude Code "
                         "CLI are layered on top. Requires ghcr_image_url to point at "
                         "an image that's actually been pushed for each selected "
                         "instance.")
    args = ap.parse_args()

    prompt_template = load_prompt_template(Path(args.prompt_template))

    if args.env_file:
        _load_env_file(Path(args.env_file))

    if args.engine == "podman":
        _ensure_xdg_runtime_dir()

    # Accept any supported auth path:
    #   - ANTHROPIC_API_KEY (direct-to-Anthropic or LiteLLM gateway key)
    #   - ANTHROPIC_AUTH_TOKEN (some gateways use this instead)
    #   - Bedrock (needs CLAUDE_CODE_USE_BEDROCK=1 + AWS_* creds)
    #   - Vertex (needs CLAUDE_CODE_USE_VERTEX=1 + GOOGLE_APPLICATION_CREDENTIALS)
    #   - a populated ~/.claude/ config dir the user wants to mount in
    has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY")
                         or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    has_bedrock = (os.environ.get("CLAUDE_CODE_USE_BEDROCK") == "1"
                   and (os.environ.get("AWS_ACCESS_KEY_ID")
                        or os.environ.get("AWS_PROFILE")))
    has_vertex = (os.environ.get("CLAUDE_CODE_USE_VERTEX") == "1"
                  and os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"))
    has_config_dir = bool(os.environ.get("CLAUDE_HOST_CONFIG_DIR")
                          and Path(os.environ["CLAUDE_HOST_CONFIG_DIR"]).is_dir())
    if not (has_anthropic or has_bedrock or has_vertex or has_config_dir):
        sys.exit("No Claude Code auth found. Set ANTHROPIC_API_KEY (+ optionally "
                 "ANTHROPIC_BASE_URL for a LiteLLM/gateway), or configure "
                 "Bedrock/Vertex, or point CLAUDE_HOST_CONFIG_DIR at your "
                 "~/.claude/. Alternatively pass --env-file path/to/claude.env.")

    dataset = load(args.dataset)
    ids = args.instance_ids or sorted(dataset)

    if args.year is not None:
        before = len(ids)
        ids = [iid for iid in ids
               if _merged_year(dataset.get(iid, {}).get("merged_at")) == args.year]
        print(f"[year] {before} -> {len(ids)} instances matched merged_at.year == {args.year}")

    out_path = Path(args.out)
    done = set()

    def _load_done(p: Path):
        if not p.exists():
            return
        for line in p.read_text().splitlines():
            try:
                done.add(json.loads(line)["instance_id"])
            except (json.JSONDecodeError, KeyError):
                pass

    if out_path.exists() and not args.fresh:
        _load_done(out_path)
    elif args.fresh and out_path.exists():
        out_path.unlink()
    for extra in args.also_done:
        _load_done(Path(extra))
    if done:
        print(f"[resume] {len(done)} instances already done (incl --also-done); will skip.")

    if args.start is not None or args.end is not None:
        if args.shard:
            sys.exit("--start/--end is mutually exclusive with --shard")
        s = args.start or 0
        e = args.end if args.end is not None else len(ids)
        ids = ids[s:e]
        print(f"[range] [{s}:{e}) -> {len(ids)} instances assigned to this worker.")
    elif args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        ids = [iid for idx, iid in enumerate(ids) if idx % n == i]
        print(f"[shard] {i}/{n}: {len(ids)} instances assigned to this worker.")

    todo = [iid for iid in ids if iid in dataset and iid not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[plan] processing {len(todo)} instance(s) "
          f"(of {len(ids)} requested, {len(done)} already done)")

    n_new = n_failures = 0
    failures_path = out_path.with_suffix(out_path.suffix + ".failures.jsonl")
    with open(out_path, "a") as f, open(failures_path, "a") as ff:
        for iid in todo:
            print(f"[claude] {iid} ...")
            res = run_instance(dataset[iid], args.model, args.engine, args.keep_image,
                               echo=not args.quiet, timeout=args.timeout,
                               prompt_template=prompt_template, run_tag=args.run_tag,
                               reasoning_effort=args.reasoning_effort,
                               base_from_image=args.base_from_image)
            print(f"         -> {res['status']} ({len(res['model_patch'])} byte patch)")
            record = {
                "instance_id": iid,
                "model_patch": res["model_patch"],
                "model_name_or_path": f"claude-code/{args.model}",
            }
            if res["status"] == "ok" or args.record_failures:
                f.write(json.dumps(record) + "\n"); f.flush(); n_new += 1
            else:
                ff.write(json.dumps({**record, "status": res["status"]}) + "\n")
                ff.flush()
                n_failures += 1

    total = len(done) + n_new
    print(f"\nWrote {n_new} new predictions ({total} total) -> {out_path}")
    if n_failures:
        print(f"Recorded {n_failures} failure(s) -> {failures_path} "
              f"(eligible for retry on next run; use --record-failures to disable)")
    print(f"Now score them:\n  python ../evaluate.py --predictions {out_path}")


if __name__ == "__main__":
    main()
