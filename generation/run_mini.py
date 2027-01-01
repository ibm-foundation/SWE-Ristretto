#!/usr/bin/env python3
"""
Run mini-swe-agent (https://github.com/SWE-agent/mini-swe-agent) as the solving
agent on SWE-Rebench-EJ instances, producing a predictions.jsonl that
evaluate.py can score.

This is the mini-swe-agent sibling of ../gemini_runner/run_gemini.py and
../codex_runner/run_codex.py. CLI surface, file layout, sharding, resume
semantics, env-file handling, JDK_REGISTRY override, and XDG_RUNTIME_DIR
self-heal all match — so a user who knows those runners knows this one.

Why mini-swe-agent: it's a model-agnostic agent harness that talks to LiteLLM
under the hood, so the same script can run any model your gateway exposes by
swapping --model. Examples:
    --model azure/gpt-5.5                 (LiteLLM-routed GPT-5.5)
    --model anthropic/claude-sonnet-4-6   (direct Anthropic)
    --model gemini/gemini-2.5-flash       (direct Google)
    --model openrouter/openai/o1          (OpenRouter)

Safety model (two layers of isolation):
  1. The agent runs INSIDE the instance's container (repo at base_commit, the
     right JDK + build tool, NO test_patch, NO gold patch). It can only see /
     modify that repo checkout.
  2. mini-swe-agent runs with `--yolo --exit-immediately`: yolo auto-approves
     all shell commands; exit-immediately skips the end-of-run prompt.
     Because the whole thing is already in a throwaway container, an escape
     only touches the container, not your host.

Usage:
    # 1. Auth — a KEY=VALUE .env file. Required: API key for the provider
    #    you're using (or LITELLM_API_KEY + LITELLM_BASE_URL for a gateway).
    cp mini.env.example mini.env   # create your own; see Setup in README.md
    $EDITOR mini.env

    # 2. Run on the local instances.jsonl dataset
    python run_mini.py --env-file mini.env --model azure/gpt-5.5 --record-failures

    # 3. Bulk run on a different local dataset file, single shard:
    python run_mini.py --dataset path/to/instances.jsonl \\
        --env-file mini.env --model azure/gpt-5.5 \\
        --out preds_SWE-Rebench-EJ_mini.jsonl --record-failures

Output: predictions.jsonl  ({instance_id, model_patch, model_name_or_path}) +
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
# Maven/Gradle mirror config, exact-version install, checkout, and JDK image
# selection are all shared with run_claude.py/run_codex.py/run_gemini.py via
# image_builder.py (dodges repo.maven.apache.org 429s and plugins.gradle.org
# unreachability — the :v1/:v2 base images built by docker_harness don't carry
# any mirror config either, so generation containers had zero mirror coverage
# during the agent's own build/test iteration; see no_tests_ran/timeout
# clusters in run2/run3 and gpt-6-astra).
from image_builder import (
    MVN_SETTINGS_XML,
    GRADLE_INIT_GRADLE,
    checkout_block,
    jdk_image_live,
    tool_version_install_block,
    java_version_check_block,
)


def _load_env_file(path: Path) -> None:
    """Load a simple KEY=VALUE file into os.environ. Dependency-free.

    Honors `# ...` comments, optional `export ` prefix, and surrounding quotes.
    Does NOT override variables already in os.environ — the live shell stays
    authoritative."""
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
    """Self-heal $XDG_RUNTIME_DIR for batch (LSF/SLURM) nodes that don't have
    /run/user/$UID. Creates a unique per-process dir under $TMPDIR; cleaned up
    when the process exits."""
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
    """Run `cmd`, writing combined stdout+stderr line-by-line to `log_path` in
    real time. When `echo` is True, also prints to console. When `timeout` is
    set (seconds), kills the process after that wall-clock budget.
    Returns (full_output_str, returncode); rc = -9 on timeout-kill."""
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


# `./mvnw` self-bootstraps by downloading the Maven distribution zip directly
# from repo.maven.apache.org, BEFORE settings.xml is ever consulted -- so an
# agent-issued `./mvnw test` bypasses the mirror fix above entirely. Only safe
# to alias to the system `mvn` where a version-matched install is guaranteed
# present: the :v2 base image (docker_harness installs the exact
# wrapper-pinned version). NOT applied in agent_dockerfile()'s default
# live-clone path below, where wrapper repos have no system mvn to fall back
# to. `./gradlew` does NOT need this: the :v2 image's wrapper cache
# (~/.gradle/wrapper/dists/) already has the exact pinned Gradle distribution
# pre-warmed, so gradlew reuses it with no network call -- confirmed via
# direct container test (rc=0, both with and without --offline). There's also
# no system `gradle` binary in these images to alias to.
WRAPPER_ALIAS_RUN = """RUN { [ -f mvnw ] && printf '#!/bin/sh\\nexec mvn "$@"\\n' > mvnw && chmod +x mvnw || true; }"""

# docker_harness's own gold-patch verification gate (sweep_v2.py, run once per
# instance before pushing the :v2 image) leaves build OUTPUT behind in the
# pushed layer -- e.g. compiled `target/classes/*.class` and, critically,
# `target/surefire-reports/TEST-*.xml` from test classes it happened to run.
# That stale-but-real surefire output is a trap for the agent's own
# self-verification: mini-swe-agent's shell executor kills any command after
# a hard 30s timeout (minisweagent/environments/{local,docker}.py), so a slow
# `mvn test` on a large reactor gets killed before producing fresh reports --
# and the agent falls back to grepping/counting whatever
# target/surefire-reports/TEST-*.xml already exist. On a FRESH checkout
# (agent_dockerfile()'s non-v2 path) that fallback finds zero reports, an
# unambiguous "don't trust this" signal. On the warm `:v2` filesystem it
# instead finds a non-empty but PARTIAL set of reports from the gate's own
# unrelated test runs, which looks like a clean "all green" result and fools
# the agent into submitting a patch that doesn't actually make its own
# intended tests pass (confirmed end-to-end on FasterXML/jackson-core#1580;
# see experiments/offline2online_runs.md). Deleting build-output dirs here
# (NOT the dependency caches ~/.m2, ~/.gradle/caches -- those are the entire
# point of starting FROM :v2) restores the fresh-checkout "zero reports"
# clarity before the agent ever runs.
#
# Prune `src` (and `.git`) from descent FIRST so a source package/dir that
# happens to be literally named "target" or "build" (e.g. BaseXdb/basex's
# org.basex.build) is never visited -- only module-root build-OUTPUT dirs
# get deleted. Confirmed end-to-end: an earlier version matched by name
# alone deleted basex-core/src/{main,test}/java/org/basex/build wholesale,
# which the agent then "fixed" by deleting every file that referenced the
# now-missing package (a 170KB deletion patch, smoke-tested and diagnosed
# via experiments/offline2online_runs.md).
STALE_BUILD_OUTPUT_CLEAN = (
    "RUN find /workspace/repo \\( -name src -o -name .git \\) -type d -prune "
    "-o -type d \\( -name target -o -name build \\) -exec rm -rf {} +"
)


def agent_dockerfile(inst: dict, base_from_image: bool = False) -> str:
    """Instance image (repo @ base_commit, correct JDK/build tool) + Python &
    mini-swe-agent. NOTE: the test_patch and gold patch are deliberately NOT
    present here.

    When base_from_image is True, start FROM the instance's own pushed, pre-built
    image (`inst["ghcr_image_url"]` — repo already at base_commit, correct JDK, warm
    build cache) and only layer Python + mini-swe-agent on top — skipping the
    eclipse-temurin base, the runtime git clone/checkout, and the build-tool install
    (all baked into the pushed image). Note the pushed tag varies per instance (`:v1`
    or `:v2` in the current dataset) — always read it from `ghcr_image_url` rather
    than assuming one tag for every instance."""
    java = inst["java_version"] or 17
    ic = inst["install_config"]
    # The Python + mini-swe-agent install block is shared by both bases: the pushed
    # image has JDK + build tool + warm cache but NOT Python/pip/mini.
    # `--break-system-packages` because the base image is Debian/Ubuntu, whose Python
    # ships with PEP 668 in effect. The container is throwaway. Fall back to the
    # flag-less form: apt's jammy pip3 (22.0.2) predates PEP 668 and rejects the flag.
    # litellm is PINNED to 1.77.0: the jammy base ships Python 3.10, but litellm >=~1.99
    # does `from typing import NotRequired` (3.11+ only) and fails to import there, so
    # mini-swe-agent can never call the model (empty patches). 1.77.0 is >= mini's
    # `litellm>=1.75.5` floor and imports cleanly on 3.10.
    mini_install = """RUN apt-get update && apt-get install -y git curl unzip ca-certificates \\
    python3 python3-pip python3-venv \\
    && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir --break-system-packages mini-swe-agent==2.4.2 "litellm<1.98.0" \\
    || pip3 install --no-cache-dir mini-swe-agent==2.4.2 "litellm<1.98.0"
RUN python3 -c "\\
import litellm, os; \\
p = os.path.join(os.path.dirname(litellm.__file__), 'types', 'utils.py'); \\
open(p, 'a').write('\\nfrom litellm.types.llms.openai import ChatCompletionReasoningSummaryTextBlock  # noqa: F401 - shim for upstream missing import\\n')" """
    if base_from_image:
        # pushed image = repo @ base_commit + JDK + build tool + warm cache; only add
        # Python/mini. docker_harness's pushed images bake in NO Maven/Gradle mirror
        # config, so the agent's own live build/test iteration would otherwise hit
        # repo.maven.apache.org 429s / unreachable plugins.gradle.org directly.
        return f"""FROM {inst['ghcr_image_url']}
COPY settings.xml /root/.m2/settings.xml
COPY init.gradle /root/.gradle/init.d/mirrors.gradle
{STALE_BUILD_OUTPUT_CLEAN}
{mini_install}
WORKDIR /workspace/repo
{WRAPPER_ALIAS_RUN}
"""
    image = jdk_image_live(java)
    # tool_version_install_block() / java_version_check_block() both read the
    # repo's own files, so they must run after the checkout below — not
    # before, like the old apt-install did.
    return f"""FROM {image}
# Python (for mini-swe-agent) + git + the agent itself.
{mini_install}
COPY settings.xml /root/.m2/settings.xml
COPY init.gradle /root/.gradle/init.d/mirrors.gradle
WORKDIR /workspace
{checkout_block(inst['repo'], inst['base_commit'])}
{tool_version_install_block(ic)}
{java_version_check_block(java)}
WORKDIR /workspace/repo
"""
# Runs inside the container. Feeds the issue to mini-swe-agent (`mini`), then
# prints the diff between two unmistakable markers so the host can extract just
# the patch. Agent output is echoed (between AGENT markers) so failures are
# visible in the captured log.
#
# Why `mini -y --exit-immediately`:
#   -y / --yolo           skip per-action confirmations (we are already in a
#                         throwaway container, so the prompt would block forever)
#   --exit-immediately    skip the end-of-run "are you done?" prompt; treat the
#                         agent's "I'm done" as final
#   -t "$INSTR"           the task / problem statement (single string, base64'd
#                         from the host to avoid shell-escaping issues)
#   -m "$MINI_MODEL"      model id (provider-prefixed: "azure/gpt-5.5",
#                         "anthropic/claude-sonnet-4-6", "gemini/gemini-2.5-flash")
#   -o /tmp/mini.traj.json  trajectory JSON (saved for diagnostics)
#   -l 0                  disable cost limit (default $3 cap aborts long runs)
#
# When using a LiteLLM-style proxy gateway, the runner exports OPENAI_API_KEY
# and OPENAI_BASE_URL into the container; litellm picks them up automatically
# for any "openai/*" or "azure/*" routed model. For other providers
# (anthropic/, gemini/) the corresponding native env vars are forwarded too.

# Some reasoning models (observed: azure/FW-GLM-5.2 via the LiteLLM gateway)
# return a `reasoning_content` field on the assistant message; litellm's
# OpenAI-compatible response parser mirrors that into a
# `provider_specific_fields: {...}` dict on the message. mini-swe-agent then
# appends that raw response message verbatim into the running conversation
# and replays it as part of the *request* on the next turn — but
# `provider_specific_fields` is response-only metadata, and some backends
# (confirmed: the Azure/GLM-5.2 gateway) enforce a strict request schema that
# rejects it: "Extra inputs are not permitted, field:
# 'messages[N].provider_specific_fields'". Every subsequent call in the
# conversation then fails identically, regardless of credentials.
#
# Fix: a sitecustomize.py (auto-imported by Python at interpreter startup,
# see the `site` module docs) that monkeypatches litellm.completion/
# acompletion to strip `provider_specific_fields` from every message dict
# before the request goes out. This is a no-op for providers that never echo
# that field back, so it's safe to apply unconditionally.
SITECUSTOMIZE_SCRUB = r'''
import sys as _sys

try:
    import litellm as _litellm
except Exception as _e:
    print(f"[fixup] failed to import litellm: {_e}", file=_sys.stderr)
else:
    def _strip(obj):
        if isinstance(obj, dict):
            obj.pop("provider_specific_fields", None)
            for _v in obj.values():
                _strip(_v)
        elif isinstance(obj, list):
            for _v in obj:
                _strip(_v)

    def _wrap(name):
        orig = getattr(_litellm, name)

        def wrapped(*args, **kwargs):
            messages = kwargs.get("messages")
            if messages is None and len(args) >= 2:
                messages = args[1]
            _strip(messages)
            return orig(*args, **kwargs)
        return wrapped

    for _name in ("completion", "acompletion"):
        if hasattr(_litellm, _name):
            setattr(_litellm, _name, _wrap(_name))
'''

INNER = r"""
set -e
cd /workspace/repo

# See SITECUSTOMIZE_SCRUB above: strips provider_specific_fields from
# outgoing messages so replayed reasoning_content doesn't trip strict
# backend schema validation (observed with azure/FW-GLM-5.2).
mkdir -p /root/sitecustomize
echo "$SITECUSTOMIZE_B64" | base64 -d > /root/sitecustomize/sitecustomize.py
export PYTHONPATH="/root/sitecustomize:$PYTHONPATH"

# Pre-seed mini's global config so it doesn't trigger an interactive setup
# wizard on first run ("This setup will ask you for your model and an API
# key..."). The wizard reads stdin, which is closed in our non-tty container,
# so it just aborts and produces an empty patch.
#
# The exact trigger is `configure_if_first_time()` in
# minisweagent/run/utilities/config.py — it checks the env var
# MSWEA_CONFIGURED (loaded from the dotenv) and runs setup() if it's missing.
# Set it to `true` (the same marker the wizard writes when it completes) and
# also pre-fill MSWEA_MODEL_NAME so mini has a default model. Real auth still
# flows through the litellm-honored env vars (OPENAI_API_KEY,
# OPENAI_BASE_URL, ANTHROPIC_API_KEY, etc.) we forward separately.
mkdir -p /root/.config/mini-swe-agent
# MSWEA_COST_TRACKING=ignore_errors is critical when going through a LiteLLM
# proxy: the gateway-aliased model id (e.g. openai/gcp/gemini-3.1-pro-preview)
# isn't in litellm's pricing catalog, so mini's cost-tracker raises
# `RuntimeError: This model isn't mapped yet` after the FIRST successful API
# call. With ignore_errors set, mini skips cost calculation gracefully and
# the agent loop proceeds.
cat > /root/.config/mini-swe-agent/.env <<EOF
MSWEA_CONFIGURED=true
MSWEA_MODEL_NAME=$MINI_MODEL
MSWEA_COST_TRACKING=ignore_errors
EOF
# Belt-and-braces: also export them directly into this shell, in case mini's
# dotenv loader has any quirk.
export MSWEA_CONFIGURED=true
export MSWEA_COST_TRACKING=ignore_errors

# INSTR_B64 already carries the FULLY RENDERED instruction text (template +
# this instance's problem_statement rendered host-side via Jinja2, before any
# shell involvement) — just base64-decode it, no bash splicing needed.
INSTR=$(echo "$INSTR_B64" | base64 -d)
echo '<<<AGENT_START>>>'
# Opt-in only: MINI_REASONING_EFFORT is unset unless --reasoning-effort was
# passed to the runner. mini's `-c key=value` REPLACES the bundled default
# config rather than merging into it, so it must be paired with `-c mini.yaml`
# (the default config file name) to keep everything else unchanged. Empty by
# default so unflagged runs pass zero -c flags, exactly as before this was added.
REASONING_ARGS=""
if [ -n "$MINI_REASONING_EFFORT" ]; then
  REASONING_ARGS="-c mini.yaml -c model.model_kwargs.reasoning_effort=$MINI_REASONING_EFFORT"
fi
# Opt-in only: MINI_MODEL_CLASS is unset unless --model-class was passed to
# the runner. mini's built-in --model-class flag selects which Model
# implementation to instantiate (see minisweagent.models.get_model_class) —
# e.g. `litellm_response` uses litellm.responses()/the Responses API instead
# of the default litellm_model.LitellmModel's litellm.completion(), needed
# for models (e.g. Azure gpt-6-astra) that reject function tools combined
# with reasoning_effort on /v1/chat/completions.
MODEL_CLASS_ARGS=""
if [ -n "$MINI_MODEL_CLASS" ]; then
  MODEL_CLASS_ARGS="--model-class $MINI_MODEL_CLASS"
fi
# Opt-in only: MINI_AGENT_TIMEOUT is unset unless --agent-timeout (or the
# --base-from-image default, see main()) applies. mini's shell
# executor hard-kills any command after config.environment.timeout seconds
# (default 30 -- environments/{local,docker}.py). On a cold/fresh checkout a
# 30s-killed `mvn test` leaves zero surefire reports, an unambiguous signal
# the agent correctly distrusts. On a warm :v2 filesystem it used to leave a
# stale PARTIAL report set that looked like a clean pass (see
# STALE_BUILD_OUTPUT_CLEAN above and experiments/offline2online_runs.md) --
# now that build output is cleaned at image-build time, raising this timeout
# lets a real `mvn test`/`./gradlew test` actually finish instead of being
# killed into a partial-signal fallback.
TIMEOUT_ARGS=""
if [ -n "$MINI_AGENT_TIMEOUT" ]; then
  TIMEOUT_ARGS="-c mini.yaml -c environment.timeout=$MINI_AGENT_TIMEOUT"
fi
mini \
    $REASONING_ARGS \
    $MODEL_CLASS_ARGS \
    $TIMEOUT_ARGS \
    --yolo \
    --exit-immediately \
    --model "$MINI_MODEL" \
    --task "$INSTR" \
    --cost-limit 0 \
    --output /tmp/mini.traj.json </dev/null 2>&1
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
# Mark untracked files as intent-to-add so the diff includes new files the
# agent created. Without this, the diff only shows changes to tracked files
# and we silently drop brand-new source files from the patch.
git add -N . 2>/dev/null || true
# git add -N also flags NEW test files the agent created (git checkout above only
# reverts *modified tracked* tests), so drop those before diffing — the harness
# owns the tests and must never see agent-authored test edits, new or modified.
git reset -q -- '*/src/test/*' 'src/test/*' 2>/dev/null || true
# Diff against HEAD, not the index: if the agent itself ran `git add` while
# inspecting its own work (a plain-diff `git diff` shows nothing for a file
# once its staged content matches the worktree, so a self-staging agent's
# edits vanished from the patch even though they were real and on disk).
# `git diff HEAD` covers staged + unstaged changes together, so it's
# unaffected by whatever the agent happened to stage.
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
                 base_from_image: bool = False, model_class: str | None = None,
                 agent_timeout: int | None = None) -> dict:
    iid = inst["instance_id"]
    slug = re.sub(r"[^a-z0-9_.-]+", "-", run_tag.lower()).strip("-") if run_tag else ""
    tag = f"swerebench-mini/{slug + '/' if slug else ''}{iid.lower()}"
    logdir = HERE / "agent_logs" / slug if slug else HERE / "agent_logs"
    logdir.mkdir(parents=True, exist_ok=True)
    log_path = logdir / f"{iid}.log"
    with tempfile.TemporaryDirectory() as ctx_s:
        ctx = Path(ctx_s)
        dockerfile = agent_dockerfile(inst, base_from_image=base_from_image)
        (ctx / "Dockerfile").write_text(dockerfile)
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

    # If LITELLM_API_KEY + LITELLM_BASE_URL are set in the env, the user wants
    # ALL traffic routed through that LiteLLM gateway, regardless of what the
    # --model id looks like (gcp/..., aws/..., anthropic/..., azure/..., etc.
    # are all gateway aliases, not litellm-native provider prefixes).
    #
    # The way to make litellm-the-library route via the gateway is to use its
    # `openai/` provider class against the gateway's base URL. We do two
    # things at this point:
    #   1. Ensure the model id starts with `openai/` (auto-wrap if not).
    #   2. Translate LITELLM_BASE_URL/LITELLM_API_KEY to OPENAI_BASE_URL /
    #      OPENAI_API_KEY for the container environment, since litellm's
    #      OpenAI client reads those.
    #
    # If neither LITELLM_BASE_URL nor LITELLM_API_KEY is set, we leave the
    # model id alone and let direct-provider env vars (ANTHROPIC_API_KEY,
    # GEMINI_API_KEY, ...) flow through unchanged.
    using_gateway = bool(os.environ.get("LITELLM_BASE_URL")
                         or os.environ.get("LITELLM_API_KEY"))
    if using_gateway and not model.lower().startswith("openai/"):
        wrapped = f"openai/{model}"
        print(f"[{iid}] note: routing via LiteLLM gateway — model {model!r} -> {wrapped!r}")
        model_to_use = wrapped
    else:
        model_to_use = model

    instr = prompt_template.render(problem_statement=inst["problem_statement"])
    cmd = [engine, "run", "--rm",
           "-e", f"MINI_MODEL={model_to_use}",
           # Fully-rendered instruction text (template + this instance's
           # problem_statement, spliced host-side), base64'd so any content
           # is shell-safe; INNER just base64-decodes it, no bash splicing.
           "-e", f"INSTR_B64={base64.b64encode(instr.encode()).decode()}",
           "-e", f"SITECUSTOMIZE_B64={base64.b64encode(SITECUSTOMIZE_SCRUB.encode()).decode()}"]
    if reasoning_effort:
        cmd += ["-e", f"MINI_REASONING_EFFORT={reasoning_effort}"]
    if model_class:
        cmd += ["-e", f"MINI_MODEL_CLASS={model_class}"]
    if agent_timeout:
        cmd += ["-e", f"MINI_AGENT_TIMEOUT={agent_timeout}"]
    # Translate LITELLM_* into the OPENAI_* names litellm's OpenAI client
    # expects, so the gateway gets hit transparently. Done as -e in the
    # container's env, not by mutating the parent process env.
    if using_gateway:
        gw_base = os.environ.get("LITELLM_BASE_URL")
        gw_key = os.environ.get("LITELLM_API_KEY")
        if gw_base:
            # rewrite host-local addresses so the container can reach the host
            if re.search(r"(localhost|127\.0\.0\.1|0\.0\.0\.0)", gw_base):
                host_alias = "host.containers.internal" if engine == "podman" else "host.docker.internal"
                gw_base = re.sub(r"localhost|127\.0\.0\.1|0\.0\.0\.0", host_alias, gw_base)
                cmd += ["--add-host", "host.docker.internal:host-gateway"]
            cmd += ["-e", f"OPENAI_BASE_URL={gw_base}"]
        if gw_key:
            cmd += ["-e", f"OPENAI_API_KEY={gw_key}"]

    # Auth forwarding: litellm honors a wide range of provider env vars. We
    # forward whichever the user has set; the agent's `--model` string
    # determines which one litellm actually consumes.
    base_url_vars = ("OPENAI_BASE_URL", "OPENAI_API_BASE", "ANTHROPIC_BASE_URL",
                     "AZURE_API_BASE", "AZURE_OPENAI_ENDPOINT")
    auth_vars = ("OPENAI_API_KEY", "OPENAI_ORGANIZATION", "OPENAI_PROJECT",
                 "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
                 "AZURE_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_API_VERSION",
                 "AZURE_OPENAI_API_VERSION",
                 "GEMINI_API_KEY", "GOOGLE_API_KEY",
                 "GOOGLE_GEMINI_BASE_URL", "GOOGLE_GENAI_BASE_URL",
                 "DEEPSEEK_API_KEY", "OPENROUTER_API_KEY",
                 "PORTKEY_API_KEY", "XAI_API_KEY", "MISTRAL_API_KEY",
                 "GROQ_API_KEY", "COHERE_API_KEY",
                 "MSWEA_MODEL_NAME", "LITELLM_LOG", "LITELLM_DROP_PARAMS")
    # When in gateway mode, do NOT forward the host's OPENAI_BASE_URL /
    # OPENAI_API_KEY — they would shadow the LITELLM_-derived values we just
    # wrote into the cmd above.
    skip_in_gateway_mode = {"OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_API_KEY"}
    host_local = False
    for var in auth_vars + base_url_vars:
        if using_gateway and var in skip_in_gateway_mode:
            continue
        val = os.environ.get(var)
        if not val:
            continue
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

    patch = _between(out, "<<<PATCH_START>>>", "<<<PATCH_END>>>")
    if patch and not patch.endswith("\n"):
        patch += "\n"
    agent = _between(out, "<<<AGENT_START>>>", "<<<AGENT_END>>>")
    # Surface why a patch is empty so the user isn't left guessing. Status
    # strings mirror the gemini/codex runners where the failure mode is the same.
    if patch:
        status = "ok"
    elif "[timeout] killing process" in out:
        status = "timeout (instance exceeded --timeout; partial work discarded)"
    elif ("AuthenticationError" in agent
          or "Incorrect API key" in agent or "invalid_api_key" in agent.lower()):
        status = "auth_error (credentials not accepted; check --env-file / API key)"
    elif ("model_not_found" in agent.lower() or "404" in agent
          or "is not a valid model" in agent.lower()):
        status = "model_not_found (model id wrong for this auth, or auth not forwarded)"
    elif "team_model_access_denied" in agent or "team not allowed to access model" in agent:
        status = "model_access_denied (model id not in your team's allowlist)"
    elif "rate_limit" in agent.lower() or "429" in agent:
        status = "rate_limited (gateway / provider throttled this run)"
    elif "cost_limit" in agent.lower() or "Cost limit exceeded" in agent:
        status = "cost_limit (mini's $-cap kicked in; pass --cost-limit 0 to disable)"
    elif "step_limit" in agent.lower() or "step limit" in agent.lower():
        status = "step_limit (mini's max-step cap kicked in)"
    elif "AGENT_EXIT=0" not in agent and "AGENT_EXIT=" in agent:
        status = "agent_error (see agent_logs/%s.log)" % iid
    else:
        status = "empty_patch (agent made no source edits)"
    return {"instance_id": iid, "model_patch": patch, "status": status}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run mini-swe-agent on SWE-Rebench-EJ examples.")
    ap.add_argument("--dataset", default=str(DATASET),
                    help=f"local path to an instances.jsonl file. Default: {DATASET}")
    ap.add_argument("--instance-ids", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0,
                    help="process at most N instances (after the resume-skip); 0 = all")
    ap.add_argument("--model", default="azure/gpt-5.5",
                    help="mini's --model value. Provider-prefixed: 'azure/gpt-5.5', "
                         "'anthropic/claude-sonnet-4-6', 'gemini/gemini-2.5-flash', "
                         "'openai/gpt-5'. The prefix tells litellm which provider "
                         "to route to.")
    ap.add_argument("--engine", default="podman")
    ap.add_argument("--keep-image", action="store_true")
    ap.add_argument("--timeout", type=float, default=1800,
                    help="kill an instance's container after N seconds (default 1800 "
                         "= 30min). One stuck instance won't hang a 942-instance run.")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore any existing predictions.jsonl and start over")
    ap.add_argument("--shard", default=None,
                    help="process only shard i/n of the instance list (e.g. 0/2). "
                         "Pair each shard with its own --out so they don't write the "
                         "same file.")
    ap.add_argument("--start", type=int, default=None,
                    help="contiguous slice: first instance index (inclusive)")
    ap.add_argument("--end", type=int, default=None,
                    help="contiguous slice: last instance index (exclusive)")
    ap.add_argument("--also-done", nargs="*", default=[],
                    help="extra predictions.jsonl files whose instance_ids count as done. "
                         "Use to keep parallel shards from re-running each other's work.")
    ap.add_argument("-q", "--quiet", action="store_true",
                    help="don't stream build+agent output to stdout; write it only "
                         "to agent_logs/<id>.log (default: stream live to both)")
    ap.add_argument("--out", default=str(HERE / "predictions.jsonl"))
    ap.add_argument("--record-failures", action="store_true",
                    help="record non-ok results (build_error, timeout, auth_error, ...) "
                         "as predictions too. Default OFF: failures go to a sibling "
                         "<out>.failures.jsonl and the instance becomes eligible for "
                         "retry on the next run.")
    ap.add_argument("--env-file", default=None,
                    help="recommended way to supply credentials: path to a "
                         "KEY=VALUE .env file (lines starting with # are comments). "
                         "Loads either LITELLM_API_KEY + LITELLM_BASE_URL (route "
                         "everything through one gateway) or a direct-provider key "
                         "(OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, ...) "
                         "into the process environment before launching workers.")
    ap.add_argument("--prompt-template", default=str(DEFAULT_PROMPT_TEMPLATE),
                    help="path to a Jinja2 template file referencing "
                         "{{ problem_statement }}, rendered host-side per "
                         f"instance. Default: {DEFAULT_PROMPT_TEMPLATE}")
    ap.add_argument("--year", type=int, choices=[2024, 2025, 2026], default=None,
                    help="only process instances whose PR was merged in the given year "
                         "(matched against the dataset's `merged_at` field). Omit to "
                         "process all years.")
    ap.add_argument("--run-tag", default="",
                    help="namespaces the per-instance image tag "
                         "(swerebench-mini/<tag>/<id>) and log dir "
                         "(agent_logs/<tag>/) so concurrent runs (e.g. different "
                         "models against the same dataset) don't collide.")
    ap.add_argument("--reasoning-effort", default=None,
                    help="opt-in: forwarded as `-c mini.yaml -c "
                         "model.model_kwargs.reasoning_effort=<value>` to "
                         "mini-swe-agent. Omit for today's default behavior "
                         "(unchanged).")
    ap.add_argument("--base-from-image", action="store_true",
                    help="build each agent image FROM the instance's own pushed, "
                         "pre-built image (the dataset's ghcr_image_url field — repo "
                         "@ base_commit, correct JDK, warm Maven/Gradle cache) instead "
                         "of the cold eclipse-temurin+clone path. Only the pip/agent "
                         "install step runs; no tool_install, no git clone. The agent "
                         "container still has live network access (unlike "
                         "evaluate.py's fully-offline --use-image scoring) so it can "
                         "reach the LLM gateway. Requires ghcr_image_url to point at "
                         "an image that's actually been pushed for each selected "
                         "instance.")
    ap.add_argument("--model-class", default=None,
                    help="opt-in: forwarded as mini-swe-agent's own "
                         "`--model-class` flag (shortcut name or full import "
                         "path, e.g. `litellm_response` for "
                         "minisweagent.models.litellm_response_model."
                         "LitellmResponseModel, which uses litellm.responses() "
                         "/ the Responses API instead of the default "
                         "litellm.completion(). Needed for models that reject "
                         "function tools + reasoning_effort on /v1/chat/"
                         "completions, e.g. Azure gpt-6-astra. Omit for "
                         "today's default behavior (unchanged).")
    ap.add_argument("--agent-timeout", type=int, default=None,
                    help="forwarded as `-c mini.yaml -c "
                         "environment.timeout=<value>` to mini-swe-agent, "
                         "overriding its hard-coded 30s per-command kill. "
                         "Defaults to 120 automatically when --base-from-image is "
                         "set (the warm pushed-image filesystem's build-output is "
                         "now cleaned at image-build time, so a full mvn/gradle "
                         "test run has a real chance to finish instead of being "
                         "killed into a stale, misleadingly-partial pass/fail "
                         "signal — see experiments/offline2online_runs.md). Pass 0 "
                         "to force mini's own 30s default even on an image-based "
                         "run. No effect on non-image runs unless set explicitly.")
    args = ap.parse_args()
    print(f"[args] {vars(args)}")

    prompt_template = load_prompt_template(Path(args.prompt_template))

    if args.env_file:
        _load_env_file(Path(args.env_file))

    if args.engine == "podman":
        _ensure_xdg_runtime_dir()

    # Accept any supported auth path: a LiteLLM-proxy gateway (preferred —
    # routes everything through one URL), or a direct-provider API key.
    auth_check = ("LITELLM_API_KEY",
                  "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AZURE_API_KEY",
                  "AZURE_OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
                  "DEEPSEEK_API_KEY", "OPENROUTER_API_KEY", "PORTKEY_API_KEY",
                  "XAI_API_KEY", "GROQ_API_KEY", "COHERE_API_KEY",
                  "MISTRAL_API_KEY")
    has_auth = any(os.environ.get(v) for v in auth_check)
    if not has_auth:
        sys.exit("No model auth found. Set LITELLM_API_KEY + LITELLM_BASE_URL "
                 "(for a LiteLLM gateway) or a direct-provider key like "
                 "ANTHROPIC_API_KEY / GEMINI_API_KEY / OPENAI_API_KEY in your "
                 "shell, or pass --env-file path/to/.env.")

    # See --agent-timeout help: an image-based run with no explicit override gets a
    # raised default (0 is an explicit opt-out, distinct from None/unset).
    if args.agent_timeout is not None:
        agent_timeout = args.agent_timeout or None
    elif args.base_from_image:
        agent_timeout = 120
    else:
        agent_timeout = None
    print(f"[agent-timeout] mini per-command kill = {agent_timeout or 30}s"
          f"{' (mini default)' if agent_timeout is None else ''}")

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
            print(f"[mini] {iid} ...")
            res = run_instance(dataset[iid], args.model, args.engine, args.keep_image,
                               echo=not args.quiet, timeout=args.timeout,
                               prompt_template=prompt_template,
                               run_tag=args.run_tag,
                               reasoning_effort=args.reasoning_effort,
                               base_from_image=args.base_from_image,
                               model_class=args.model_class,
                               agent_timeout=agent_timeout)
            print(f"         -> {res['status']} ({len(res['model_patch'])} byte patch)")
            record = {
                "instance_id": iid,
                "model_patch": res["model_patch"],
                "model_name_or_path": f"mini-swe-agent/{args.model}",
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
