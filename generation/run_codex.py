#!/usr/bin/env python3
"""
Run OpenAI Codex CLI as the solving agent on the SWE-Rebench-EJ instances,
producing a predictions.jsonl that evaluate.py can score.

This is the codex sibling of ../gemini_runner/run_gemini.py. CLI surface, file
layout, sharding, resume semantics, env-file handling, JDK_REGISTRY override,
XDG_RUNTIME_DIR self-heal, and predictions/failures schema all match — so a
user who knows run_gemini.py knows this one.

Safety model (two layers of isolation):
  1. The agent runs INSIDE the instance's container (repo at base_commit, the right
     JDK + build tool, NO test_patch, NO gold patch). It can only see/modify that
     repo checkout.
  2. Codex CLI itself runs with `--full-auto`: auto-approves file edits and shell
     commands within the working directory, while still blocking network use and
     out-of-cwd writes. Because the whole thing is already in a throwaway
     container, an escape only touches the container, not your host.

The agent is given ONLY the `problem_statement` (never the gold `patch` or
`test_patch`). After it finishes, we take `git diff` of the repo as the candidate
`model_patch`.

Usage:
    # Default: runs the native Codex CLI with a direct OpenAI (or Azure OpenAI)
    # key. Supply credentials either as real env vars, or via --env-file
    # (recommended for cluster nodes / CI, since it never overrides already-set
    # process env):
    #   echo 'OPENAI_API_KEY=sk-...' > codex.env
    #   python run_codex.py --env-file codex.env
    # A LiteLLM / enterprise proxy is opt-in only, via the same file
    # (OPENAI_BASE_URL — see agent_dockerfile()/INNER for how it's wired into
    # a generated config.toml; codex CLI does not read it directly).

    python run_codex.py                             # local JSONL, default path
    python run_codex.py --dataset path/to/instances.jsonl
    python run_codex.py --instance-ids google__jimfs-435
    python run_codex.py --model gpt-5.5 --engine podman
    python run_codex.py --dataset path/to/instances.jsonl --shard 0/2 \\
        --out preds_p1.jsonl --env-file codex.env --record-failures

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
NODE_VERSION_INSTALL = f"""RUN curl -fsSL https://nodejs.org/dist/v{NODE_VERSION}/node-v{NODE_VERSION}-linux-x64.tar.gz -o /tmp/node.tar.gz \\
    && tar -xzf /tmp/node.tar.gz -C /opt && rm /tmp/node.tar.gz \\
    && ln -sf /opt/node-v{NODE_VERSION}-linux-x64/bin/node /usr/local/bin/node \\
    && ln -sf /opt/node-v{NODE_VERSION}-linux-x64/bin/npm /usr/local/bin/npm \\
    && ln -sf /opt/node-v{NODE_VERSION}-linux-x64/bin/npx /usr/local/bin/npx \\
    && npm --version
ENV PATH="/opt/node-v{NODE_VERSION}-linux-x64/bin:${{PATH}}\""""



def _load_env_file(path: Path) -> None:
    """Load a simple KEY=VALUE file into os.environ. Dependency-free (no dotenv).

    Honors:
      - blank lines and `# ...` comments
      - optional `export ` prefix
      - surrounding single or double quotes around the value
    Does NOT override variables already set in os.environ — the live shell stays
    authoritative, so a cluster node can still override individual values via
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
            continue
        os.environ[key] = val
        n_loaded += 1
    print(f"[env-file] {path}: loaded {n_loaded} vars, skipped {n_skipped} "
          f"already in environ")


def _ensure_xdg_runtime_dir() -> None:
    """Make sure $XDG_RUNTIME_DIR points to an existing, writable directory.

    Rootless Podman tries to lstat $XDG_RUNTIME_DIR (or /run/user/$UID) for its
    socket/config and aborts with "Failed to obtain podman configuration" if it's
    missing — the default state for batch (LSF/SLURM) jobs. We sidestep that with
    a unique per-process directory under $TMPDIR, so concurrent workers on the
    same node never share state. Cleaned up automatically when the process exits."""
    import atexit
    import secrets
    cur = os.environ.get("XDG_RUNTIME_DIR")
    if cur and os.path.isdir(cur) and os.access(cur, os.W_OK):
        return
    base = os.environ.get("TMPDIR") or "/tmp"
    suffix = secrets.token_hex(4)
    target = os.path.join(base, f"podman-runtime-{os.getuid()}-{os.getpid()}-{suffix}")
    os.makedirs(target, mode=0o700, exist_ok=False)
    os.environ["XDG_RUNTIME_DIR"] = target
    atexit.register(lambda p=target: shutil.rmtree(p, ignore_errors=True))
    print(f"[xdg] set XDG_RUNTIME_DIR={target} (was {cur or 'unset'} - missing or "
          f"unwritable; common on LSF/SLURM batch nodes)")


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def sh_stream(cmd, log_path: Path, prefix: str = "", append: bool = False,
              echo: bool = True, timeout: float | None = None) -> tuple:
    """Run `cmd`, writing combined stdout+stderr line-by-line to `log_path` in real
    time. When `echo` is True, each line is also printed to the console live; when
    False, output goes to the log file only. If `timeout` is set (seconds), the
    process is killed after that many seconds of wall-clock — useful for large
    bulk runs where one stuck instance shouldn't hang the whole batch.
    Returns (full_output_str, returncode) where returncode = -9 on timeout-kill."""
    import signal, time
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
                # Append to both the persistent log AND `chunks` so the
                # caller's `out` string carries the marker (needed by the
                # status classifier).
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
    """Instance image (repo @ base_commit, correct JDK/build tool) + Node & Codex CLI.
    NOTE: the test_patch and gold patch are deliberately NOT present here.

    When base_from_image is True, start FROM the instance's own pushed, pre-built
    image (`inst["ghcr_image_url"]` — repo already at base_commit, correct JDK, warm
    build cache) and only layer Node + the Codex CLI on top — skipping the
    eclipse-temurin base, the runtime git clone/checkout, and the build-tool install
    (all baked into the pushed image). Note the pushed tag varies per instance (`:v1`
    or `:v2` in the current dataset) — always read it from `ghcr_image_url` rather
    than assuming one tag for every instance.

    Build context must also carry settings.xml/init.gradle (image_builder's
    MVN_SETTINGS_XML/GRADLE_INIT_GRADLE) — see run_instance()."""
    java = inst["java_version"] or 17
    ic = inst["install_config"]
    # Node (for Codex CLI) + the CLI itself — shared by both bases: the pushed image
    # has JDK + build tool + warm cache but NOT Node/npm.
    node_install = f"""RUN apt-get update && apt-get install -y git curl unzip ca-certificates \\
    && rm -rf /var/lib/apt/lists/*
{NODE_VERSION_INSTALL}
RUN npm install -g @openai/codex@0.141.0"""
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


# Runs inside the container. Feeds the issue to Codex, then prints the diff between
# two unmistakable markers so the host can extract just the patch. Agent output is
# echoed (between AGENT markers) so failures are visible in the captured log.
#
# Why `codex exec` (not `codex` interactive): exec is the headless subcommand that
# runs Codex non-interactively, prints results, and exits — the equivalent of
# gemini's `-p "..."`.
#
# Why `--dangerously-bypass-approvals-and-sandbox`: codex's default `--full-auto`
# still asks before network access and writes outside cwd. We're already in a
# throwaway container, so the extra prompt would block the agent loop forever
# (no TTY = no answer). Bypassing approvals is what unlocks tool use just like
# gemini's --approval-mode=yolo.
#
# Why `--json`: emits NDJSON events (init/agent_message/tool_call/...) instead of
# a TUI rendering, so the captured log is parseable and free of ANSI cursor codes.
#
# Why we generate a config.toml at runtime: codex CLI does NOT read OPENAI_BASE_URL
# from the environment. Custom base URLs (enterprise gateways, LiteLLM proxies,
# Azure OpenAI) MUST be declared in $CODEX_HOME/config.toml as a
# [model_providers.<id>] block, and selected via `model_provider = "<id>"`. We
# render that file from the env vars the user provides (OPENAI_BASE_URL,
# AZURE_OPENAI_*) so they get the same env-var-driven UX as gemini_runner.
INNER = r"""
set -e
mkdir -p "$CODEX_HOME"
# Compose ~/.codex/config.toml from $OPENAI_BASE_URL / Azure env if either is set.
# Without one of these, codex talks to api.openai.com directly and the user's
# OPENAI_API_KEY had better be a real OpenAI key.
if [ -n "$OPENAI_BASE_URL" ]; then
  cat > "$CODEX_HOME/config.toml" <<EOF
model = "$CODEX_MODEL"
model_provider = "proxy"

[model_providers.proxy]
name = "Custom OpenAI-compatible proxy"
base_url = "$OPENAI_BASE_URL"
env_key = "OPENAI_API_KEY"
wire_api = "${OPENAI_WIRE_API:-responses}"
EOF
elif [ -n "$AZURE_OPENAI_ENDPOINT" ]; then
  cat > "$CODEX_HOME/config.toml" <<EOF
model = "$CODEX_MODEL"
model_provider = "azure"

[model_providers.azure]
name = "Azure OpenAI"
base_url = "${AZURE_OPENAI_ENDPOINT%/}/openai"
env_key = "AZURE_OPENAI_API_KEY"
query_params = { api-version = "${AZURE_OPENAI_API_VERSION:-2025-04-01-preview}" }
wire_api = "responses"
EOF
fi
cd /workspace/repo
# INSTR_B64 already carries the FULLY RENDERED instruction text (template +
# this instance's problem_statement rendered host-side via Jinja2, before any
# shell involvement) — just base64-decode it, no bash splicing needed.
INSTR=$(echo "$INSTR_B64" | base64 -d)
echo '<<<AGENT_START>>>'
# Redirect stdin from /dev/null: codex always reads stdin even when a
# positional prompt is supplied ("Reading additional input from stdin..."),
# which would block forever in a non-tty container otherwise.
# Opt-in only: CODEX_REASONING_EFFORT is unset unless --reasoning-effort was
# passed to the runner, in which case this appends a -c override. Empty by
# default so unflagged runs are byte-identical to before this was added.
REASONING_ARGS=""
if [ -n "$CODEX_REASONING_EFFORT" ]; then
  REASONING_ARGS="-c model_reasoning_effort=$CODEX_REASONING_EFFORT"
fi
codex exec \
    --dangerously-bypass-approvals-and-sandbox \
    --model "$CODEX_MODEL" \
    --json \
    --cd /workspace/repo $REASONING_ARGS \
    "$INSTR" </dev/null 2>&1
echo "AGENT_EXIT=$?"
echo '<<<AGENT_END>>>'
# Discard any accidental test-file edits — the harness owns the tests.
git checkout -- '*/src/test/*' 'src/test/*' 2>/dev/null || true
# Mark untracked files as intent-to-add so `git diff` includes new files
# (e.g. brand-new src/main/.../Foo.java that the agent created via
# apply_patch). Without this, plain `git diff` only shows changes to
# tracked files and we silently drop the agent's new-file work.
git add -N . 2>/dev/null || true
echo '<<<PATCH_START>>>'
git diff
echo '<<<PATCH_END>>>'
"""


def _between(text: str, start: str, end: str) -> str:
    # Match markers only as standalone lines (as the harness's own `echo`
    # commands print them), not wherever the literal text happens to occur.
    # `ps -ef`/`ps aux` run by the agent as a tool call can leak the harness's
    # own INNER script source (it's PID 1's cmdline) into the codex JSON
    # transcript, embedding these exact marker strings mid-line inside a JSON
    # blob well before the real ones are echoed — a naive substring search
    # grabs that spurious pair instead of the real patch/transcript.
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
    tag = f"swerebench-codex/{slug + '/' if slug else ''}{iid.lower()}"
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
                                        log_path, prefix=f"[{iid} build] ", echo=echo,
                                        timeout=timeout)
        if build_rc != 0:
            if "[timeout] killing process" in build_out:
                status = "timeout (image build exceeded --timeout; instance skipped)"
            elif "toomanyrequests" in build_out or "pull rate limit" in build_out:
                status = "registry_rate_limited (set JDK_REGISTRY=public.ecr.aws/docker/library/eclipse-temurin)"
            else:
                status = "build_error"
            return {"instance_id": iid, "model_patch": "", "status": status}

    # `--model` is passed through verbatim. The codex CLI itself does not parse
    # "provider/model" slash routing, but the upstream may: e.g. LiteLLM's API
    # treats "azure/gpt-5.5" as a model alias declared in its config and routes
    # it to the Azure deployment. So we MUST forward whatever the user passes,
    # untouched, and let the gateway interpret it.
    instr = prompt_template.render(problem_statement=inst["problem_statement"])
    cmd = [engine, "run", "--rm",
           "-e", f"CODEX_MODEL={model}",
           # Fully-rendered instruction text (template + this instance's
           # problem_statement, spliced host-side), base64'd so any content
           # is shell-safe; INNER just base64-decodes it, no bash splicing.
           "-e", f"INSTR_B64={base64.b64encode(instr.encode()).decode()}",
           # Tell INNER where to write the generated config.toml.
           "-e", "CODEX_HOME=/root/.codex"]
    if reasoning_effort:
        cmd += ["-e", f"CODEX_REASONING_EFFORT={reasoning_effort}"]
    # Auth: we deliberately do NOT mount the host ~/.codex by default. Codex
    # stores config.toml under ~/.codex; mounting the host's would override the
    # one we generate at runtime from env vars (same trap that bit gemini_runner
    # via ~/.gemini/.env). If the user really wants to ship a hand-crafted
    # config.toml, they can mount it themselves via $CODEX_HOST_CONFIG_DIR.
    host_config = os.environ.get("CODEX_HOST_CONFIG_DIR")
    if host_config and Path(host_config).is_dir():
        cmd += ["-v", f"{host_config}:/root/.codex:rw"]
    base_url_vars = ("OPENAI_BASE_URL", "OPENAI_API_BASE")
    host_local = False
    # Forward OPENAI_BASE_URL (and Azure equivalents) — the INNER script reads
    # these at runtime and writes the corresponding [model_providers.<id>] block
    # to $CODEX_HOME/config.toml. Codex CLI itself does NOT read OPENAI_BASE_URL;
    # it only honors what's in config.toml.
    for var in ("OPENAI_API_KEY", "OPENAI_ORGANIZATION", "OPENAI_PROJECT",
                "OPENAI_WIRE_API",
                "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT",
                "AZURE_OPENAI_API_VERSION", "AZURE_OPENAI_DEPLOYMENT") + base_url_vars:
        val = os.environ.get(var)
        if not val:
            continue
        # If the gateway is host-local, rewrite it so the container can reach the host.
        if var in base_url_vars and re.search(r"(localhost|127\.0\.0\.1|0\.0\.0\.0)", val):
            host_alias = "host.containers.internal" if engine == "podman" else "host.docker.internal"
            val = re.sub(r"localhost|127\.0\.0\.1|0\.0\.0\.0", host_alias, val)
            host_local = True
        cmd += ["-e", f"{var}={val}"]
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
    # Surface why a patch is empty so the user isn't left guessing. Status strings
    # mirror run_gemini.py wherever the failure mode is the same.
    if patch:
        status = "ok"
    elif "[timeout] killing process" in out:
        status = "timeout (instance exceeded --timeout; partial work discarded)"
    elif ("Incorrect API key provided" in agent
          or "401" in agent and "authentication" in agent.lower()
          or "invalid_api_key" in agent.lower()):
        status = "auth_error (credentials not accepted; check ~/.codex mount / env)"
    elif ("model_not_found" in agent.lower()
          or '"code":404' in agent or "code: 404" in agent
          or "is not a recognized model" in agent.lower()):
        status = "model_not_found (model id wrong for this auth, or auth not forwarded)"
    elif ("rate_limit_exceeded" in agent.lower()
          or "rate limit" in agent.lower()):
        status = "rate_limited (gateway / OpenAI throttled this run)"
    elif "team_model_access_denied" in agent or "team not allowed to access model" in agent:
        status = "model_access_denied (model id not in your team's allowlist)"
    elif "AGENT_EXIT=0" not in agent and "AGENT_EXIT=" in agent:
        status = "agent_error (see agent_logs/%s.log)" % iid
    else:
        status = "empty_patch (agent made no source edits)"
    return {"instance_id": iid, "model_patch": patch, "status": status}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run OpenAI Codex CLI on SWE-Rebench-EJ examples.")
    ap.add_argument("--dataset", default=str(DATASET),
                    help=f"local path to an instances.jsonl file. Default: {DATASET}")
    ap.add_argument("--instance-ids", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0,
                    help="process at most N instances (after the resume-skip); 0 = all")
    ap.add_argument("--model", default="gpt-5.5",
                    help="codex --model value. Common: gpt-5.5, gpt-5.4, o3, "
                         "o4-mini. The CLI's default is 'gpt-5.1-codex' as of 0.141; "
                         "we override to keep behavior reproducible.")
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
                         "Loads OPENAI_API_KEY (direct-to-OpenAI, the default path), "
                         "or AZURE_OPENAI_* / OPENAI_BASE_URL only if you want to "
                         "route through Azure or a gateway/proxy instead, into the "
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
    ap.add_argument("--reasoning-effort", choices=["minimal", "low", "medium", "high", "xhigh"],
                    default=None,
                    help="opt-in: forwarded as codex's `-c model_reasoning_effort=<value>` "
                         "config override. Omit for today's default behavior (unchanged).")
    ap.add_argument("--base-from-image", action="store_true",
                    help="build each agent container FROM the instance's own pushed, "
                         "pre-built image (the dataset's ghcr_image_url field — repo @ "
                         "base_commit + JDK + warm build cache) instead of the cold "
                         "eclipse-temurin + git-clone path; only Node + the Codex CLI "
                         "are layered on top. Requires ghcr_image_url to point at an "
                         "image that's actually been pushed for each selected "
                         "instance.")
    args = ap.parse_args()

    prompt_template = load_prompt_template(Path(args.prompt_template))

    if args.env_file:
        _load_env_file(Path(args.env_file))

    if args.engine == "podman":
        _ensure_xdg_runtime_dir()

    # Accept any supported auth path: an OpenAI key in env, an Azure OpenAI key,
    # or a populated ~/.codex config dir (sign-in-with-ChatGPT). We forward
    # whichever exists.
    has_auth = (any(os.environ.get(v) for v in
                    ("OPENAI_API_KEY", "AZURE_OPENAI_API_KEY"))
                or (Path.home() / ".codex").is_dir())
    if not has_auth:
        sys.exit("No Codex auth found. Set OPENAI_API_KEY (or AZURE_OPENAI_API_KEY), "
                 "pass --env-file path/to/.env, or sign in once with `codex` so "
                 "~/.codex holds your credentials.")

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
            print(f"[codex] {iid} ...")
            res = run_instance(dataset[iid], args.model, args.engine, args.keep_image,
                               echo=not args.quiet, timeout=args.timeout,
                               prompt_template=prompt_template, run_tag=args.run_tag,
                               reasoning_effort=args.reasoning_effort,
                               base_from_image=args.base_from_image)
            print(f"         -> {res['status']} ({len(res['model_patch'])} byte patch)")
            record = {
                "instance_id": iid,
                "model_patch": res["model_patch"],
                "model_name_or_path": f"codex-cli/{args.model}",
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
