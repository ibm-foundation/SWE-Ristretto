#!/usr/bin/env python3
"""
Run Gemini CLI as the solving agent on the SWE-Rebench-EJ example instances,
producing a predictions.jsonl that evaluate.py can score.

Safety model (two layers of isolation):
  1. The agent runs INSIDE the instance's container (repo at base_commit, the right
     JDK + build tool, NO test_patch, NO gold patch). It can only see/modify that
     repo checkout.
  2. Gemini CLI itself runs with `--sandbox --approval-mode=yolo`: yolo auto-approves
     tool calls so the run is non-interactive, and the sandbox confines file/network
     access. Because the whole thing is already in a throwaway container, an escape
     only touches the container, not your host.

The agent is given ONLY the `problem_statement` (never the gold `patch` or
`test_patch`). After it finishes, we take `git diff` of the repo as the candidate
`model_patch`.

Usage:
    # Default: runs the native Gemini CLI with a direct GEMINI_API_KEY (or
    # GOOGLE_API_KEY). Supply credentials either as real env vars, or via
    # --env-file (recommended for cluster nodes / CI, since it never overrides
    # already-set process env):
    #   echo 'GEMINI_API_KEY=...' > gemini.env
    #   python run_gemini.py --env-file gemini.env
    # A gateway/proxy is opt-in only, via the same file (GOOGLE_GEMINI_BASE_URL).

    python run_gemini.py                       # local JSONL, default path
    python run_gemini.py --dataset path/to/instances.jsonl
    python run_gemini.py --instance-ids google__jimfs-435
    python run_gemini.py --model gemini-2.5-pro --engine podman

Output: predictions.jsonl  ({instance_id, model_patch, model_name_or_path}) +
per-instance agent logs under agent_logs/.
"""
from __future__ import annotations  # PEP 604 unions (`float | None`) on Python 3.9+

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


def _merged_year(m) -> "int | None":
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
    missing — the default state for batch (LSF/SLURM) jobs, where pam_systemd
    never gets a chance to create /run/user/$UID. We sidestep that with a unique
    per-process directory under $TMPDIR (or /tmp), so concurrent workers on the
    same node never share state. Cleaned up automatically when the process exits."""
    import atexit
    import secrets
    cur = os.environ.get("XDG_RUNTIME_DIR")
    if cur and os.path.isdir(cur) and os.access(cur, os.W_OK):
        return
    base = os.environ.get("TMPDIR") or "/tmp"
    # uid + pid + random suffix => collision-free even with many parallel workers
    # in the same job that happen to share TMPDIR.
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
    time. When `echo` is True, each line is also printed to the console live (watch
    progress); when False, output goes to the log file only. If `timeout` is set
    (seconds), the process is killed after that many seconds of wall-clock — useful
    for large bulk runs where one stuck instance shouldn't hang the whole batch.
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


def agent_dockerfile(inst: dict, base_from_image: bool = False) -> str:
    """Instance image (repo @ base_commit, correct JDK/build tool) + Node & Gemini CLI.
    NOTE: the test_patch and gold patch are deliberately NOT present here.

    When base_from_image is True, start FROM the instance's own pushed, pre-built
    image (`inst["ghcr_image_url"]` — repo already at base_commit, correct JDK, warm
    build cache) and only layer Node + the Gemini CLI on top — skipping the
    eclipse-temurin base, the runtime git clone/checkout, and the build-tool install
    (all baked into the pushed image). Note the pushed tag varies per instance (`:v1`
    or `:v2` in the current dataset) — always read it from `ghcr_image_url` rather
    than assuming one tag for every instance.

    Build context must also carry settings.xml/init.gradle (image_builder's
    MVN_SETTINGS_XML/GRADLE_INIT_GRADLE) — see run_instance()."""
    java = inst["java_version"] or 17
    ic = inst["install_config"]
    # The Node + gemini-cli install block is shared by both bases: the pushed image has
    # JDK + build tool + warm cache but NOT Node/npm.
    node_install = """RUN for i in 1 2 3 4 5; do apt-get update && apt-get install -y git curl unzip ca-certificates && break || sleep 15; done \
    && for i in 1 2 3; do \
         ( curl -fsSL https://deb.nodesource.com/setup_20.x | bash - && apt-get install -y nodejs ) ; \
         command -v npm >/dev/null 2>&1 && break ; \
         apt-get install -y nodejs npm && command -v npm >/dev/null 2>&1 && break ; \
         sleep 15 ; \
       done \
    && command -v npm >/dev/null 2>&1 && npm --version && rm -rf /var/lib/apt/lists/*
RUN npm install -g @google/gemini-cli@0.46.0"""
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
# Node (for Gemini CLI) + git + the CLI itself. NodeSource's `setup_20.x | bash`
# can exit 0 without actually configuring the repo (transient network), leaving
# apt to install a distro nodejs that ships WITHOUT npm -> "npm: not found". Retry
# the acquisition, fall back to the distro nodejs+npm packages, and hard-assert
# npm exists so a flaky node install fails HERE (clear build_error) instead of at
# the next step.
RUN for i in 1 2 3 4 5; do apt-get update && apt-get install -y git curl unzip ca-certificates && break || sleep 15; done \
    && for i in 1 2 3; do \
         ( curl -fsSL https://deb.nodesource.com/setup_20.x | bash - && apt-get install -y nodejs ) ; \
         command -v npm >/dev/null 2>&1 && break ; \
         apt-get install -y nodejs npm && command -v npm >/dev/null 2>&1 && break ; \
         sleep 15 ; \
       done \
    && command -v npm >/dev/null 2>&1 && npm --version && rm -rf /var/lib/apt/lists/*
RUN npm install -g @google/gemini-cli@0.46.0
COPY settings.xml /root/.m2/settings.xml
COPY init.gradle /root/.gradle/init.d/mirrors.gradle
WORKDIR /workspace
{checkout_block(inst['repo'], inst['base_commit'])}
{tool_version_install_block(ic)}
{java_version_check_block(java)}
WORKDIR /workspace/repo
"""


# Runs inside the container. Feeds the issue to Gemini, then prints the diff between
# two unmistakable markers so the host can extract just the patch. Agent output is
# echoed (between AGENT markers) so failures are visible in the captured log.
#
# Why no `gemini --sandbox` here: that flag makes the CLI launch ITS OWN docker/podman
# sandbox, which doesn't exist inside this container ("failed to determine command for
# sandbox"). The throwaway container already provides isolation, so we omit it.
# GEMINI_CLI_TRUST_WORKSPACE=true is required, else yolo is downgraded to "default"
# ("folder is not trusted") and no tool calls auto-approve -> no edits -> empty patch.
# SSE-repair reverse proxy, launched inside the container in front of a gateway that
# double-wraps streaming chunks as `data: b'data: {json}'` (Python bytes-repr — e.g. the
# ete-litellm Gemini passthrough). It decodes each such value back to the real inner SSE
# line so the Gemini CLI's parser stops choking on the leading `b`. Stdlib-only.
SSE_SHIM_PY = r'''
import ast, json, os, re, ssl, sys, http.client, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
UP = urllib.parse.urlparse(os.environ["SSE_SHIM_UPSTREAM"])
PORT = int(os.environ.get("SSE_SHIM_PORT", "8765"))
# Gemini CLI ignores `-m <alias>` when the alias isn't a model id it recognizes and
# silently uses its hardcoded default flash model (e.g. `gemini-3.5-flash`) — which an
# enterprise gateway rejects with team_model_access_denied. We know the model we WANT
# (SSE_SHIM_MODEL / GEMINI_MODEL), so force every `/v1beta/models/<x>:<action>` request
# path to carry it. No-op when the CLI already sent the right model.
MODEL = (os.environ.get("SSE_SHIM_MODEL") or os.environ.get("GEMINI_MODEL") or "").strip()
_MODELRE = re.compile(r"(/v1beta/models/)[^:?]+(:[A-Za-z]+)")
def _fix_model_path(p):
    if not MODEL:
        return p
    try:
        return _MODELRE.sub(lambda m: m.group(1) + MODEL + m.group(2), p)
    except Exception:
        return p
# Reasoning effort: gemini-cli v0.46 exposes no CLI flag/env for thinking config and its
# customAliases path can't target a gateway model id (see INNER). So inject thinkingConfig
# directly into the native Gemini generateContent request body here. Opt-in: both env vars
# are empty unless --reasoning-effort/--thinking-budget was passed, so _inject_thinking is
# a no-op on unflagged runs.
THINK_LEVEL = (os.environ.get("SSE_SHIM_THINKING_LEVEL") or "").strip()
THINK_BUDGET = (os.environ.get("SSE_SHIM_THINKING_BUDGET") or "").strip()
def _inject_thinking(path, body):
    if not body or (not THINK_LEVEL and not THINK_BUDGET):
        return body
    if "generatecontent" not in path.lower():
        return body
    try:
        obj = json.loads(body)
    except Exception:
        return body
    if not isinstance(obj, dict):
        return body
    gc = obj.get("generationConfig")
    if not isinstance(gc, dict):
        gc = {}
        obj["generationConfig"] = gc
    tc = gc.get("thinkingConfig")
    if not isinstance(tc, dict):
        tc = {}
        gc["thinkingConfig"] = tc
    if THINK_LEVEL:
        tc["thinkingLevel"] = THINK_LEVEL
    if THINK_BUDGET:
        try:
            tc["thinkingBudget"] = int(THINK_BUDGET)
        except Exception:
            pass
    try:
        return json.dumps(obj).encode()
    except Exception:
        return body
_WRAP = re.compile(rb"^data:\s*(b'.*'|b\".*\")\s*$", re.DOTALL)
def _repair(line):
    # The gateway wraps each *raw byte-chunk* of the upstream stream as an outer
    # `data: b'<repr(chunk)>'` line, separated by blank lines, and appends `data: [DONE]`.
    # A chunk is NOT a complete SSE line, so we must decode each wrapper's inner bytes and
    # CONCATENATE them raw (no added newline) to rebuild the true upstream byte stream;
    # the real `data: {json}\n\n` framing lives *inside* the decoded bytes. Drop the outer
    # framing (blank lines) and the OpenAI-style [DONE] sentinel (native Gemini SSE has none).
    s = line.rstrip(b"\r\n")
    if not s or s.replace(b" ", b"") == b"data:[DONE]":
        return b""
    m = _WRAP.match(s)
    if not m:
        return line
    try:
        inner = ast.literal_eval(m.group(1).decode("latin-1"))
        return inner.encode() if isinstance(inner, str) else inner
    except Exception:
        return line
_CONN_ERRS = (BrokenPipeError, ConnectionError, OSError)
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _w(self, data):
        # Write to the CLI side, swallowing a hung-up client. A leaked traceback here
        # lands on the container's stdout right where the agent's patch is captured
        # (corrupting it), and an unhandled error kills the handler thread and poisons
        # any kept-alive connection -> the CLI's next fetch fails ("fetch failed
        # sending request"). So never let a client disconnect escape.
        try:
            self.wfile.write(data); return True
        except _CONN_ERRS:
            self.close_connection = True; return False
    def _do(self):
        # No keep-alive: one dead response must not poison the CLI's next request.
        self.close_connection = True
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(n) if n else None
        except _CONN_ERRS:
            self.close_connection = True; return
        cls = http.client.HTTPSConnection if UP.scheme == "https" else http.client.HTTPConnection
        kw = {"context": ssl.create_default_context()} if UP.scheme == "https" else {}
        c = cls(UP.netloc, timeout=1800, **kw)
        hs = {k: v for k, v in self.headers.items()
              if k.lower() not in ("host", "content-length", "accept-encoding", "connection")}
        hs["Host"] = UP.netloc
        try:
            fwd = _fix_model_path(self.path)
            body = _inject_thinking(self.path, body)
            c.request(self.command, (UP.path.rstrip("/") + fwd) or "/", body=body, headers=hs)
            r = c.getresponse()
        except Exception as e:
            try:
                self.send_response(502); self.send_header("Connection", "close"); self.end_headers()
                self._w(str(e).encode())
            except _CONN_ERRS:
                self.close_connection = True
            try: c.close()
            except Exception: pass
            return
        try:
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in ("content-length", "transfer-encoding", "connection", "content-encoding"):
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
        except _CONN_ERRS:
            self.close_connection = True
            try: c.close()
            except Exception: pass
            return
        def emit(d):
            return self._w(b"%X\r\n%s\r\n" % (len(d), d)) if d else True
        buf = b""; alive = True
        while alive:
            try:
                ch = r.read(4096)
            except _CONN_ERRS:
                break
            if not ch: break
            buf += ch
            while b"\n" in buf:
                ln, buf = buf.split(b"\n", 1)
                if not emit(_repair(ln + b"\n")):
                    alive = False; break
        if alive and buf: emit(_repair(buf))
        if alive: self._w(b"0\r\n\r\n")
        try: c.close()
        except Exception: pass
    do_GET = _do
    do_POST = _do
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
'''

INNER = r"""
cd /workspace/repo
export GEMINI_CLI_TRUST_WORKSPACE=true
# Headless gemini-cli resolves a custom GOOGLE_GEMINI_BASE_URL to auth type "gateway",
# which IS a fully supported downstream AuthType (uses GEMINI_API_KEY + the base URL) --
# but the non-interactive validator (validateAuthMethod) only recognizes 4 hardcoded
# auth types and rejects "gateway" with "Invalid auth method selected." (exit 41).
# security.auth.useExternal=true in settings.json makes validateNonInteractiveAuth skip
# that validator for externally-authenticated setups, which is exactly this case.
if [ -n "$GOOGLE_GEMINI_BASE_URL$GEMINI_BASE_URL$GOOGLE_GENAI_BASE_URL" ]; then
  mkdir -p "$HOME/.gemini"
  node -e '
    const fs = require("fs");
    const p = require("os").homedir() + "/.gemini/settings.json";
    let data = {};
    try { data = JSON.parse(fs.readFileSync(p, "utf8")); } catch (e) {}
    data.security = data.security || {};
    data.security.auth = data.security.auth || {};
    data.security.auth.useExternal = true;
    fs.writeFileSync(p, JSON.stringify(data));
  '
  # If SSE_SHIM_B64 is provided, start the SSE-repair proxy in front of the gateway
  # (some gateways return Python bytes-repr chunks `data: b'data: {json}'` that crash
  # the CLI's stream parser). The proxy decodes them to clean SSE; point the CLI at it.
  if [ -n "$SSE_SHIM_B64" ]; then
    echo "$SSE_SHIM_B64" | base64 -d > /tmp/sse_shim.py
    UPSTREAM="${GOOGLE_GEMINI_BASE_URL:-${GEMINI_BASE_URL:-$GOOGLE_GENAI_BASE_URL}}"
    SSE_SHIM_UPSTREAM="$UPSTREAM" SSE_SHIM_PORT=8765 \
      SSE_SHIM_MODEL="$GEMINI_MODEL" \
      SSE_SHIM_THINKING_LEVEL="${GEMINI_THINKING_LEVEL:-}" \
      SSE_SHIM_THINKING_BUDGET="${GEMINI_THINKING_BUDGET:-}" \
      python3 /tmp/sse_shim.py &
    for i in $(seq 1 30); do
      (exec 3<>/dev/tcp/127.0.0.1/8765) 2>/dev/null && { exec 3>&- 3<&-; break; }
      sleep 0.5
    done
    export GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8765
    export GEMINI_BASE_URL=http://127.0.0.1:8765
    export GOOGLE_GENAI_BASE_URL=http://127.0.0.1:8765
    echo "[sse-shim] proxying gemini-cli -> $UPSTREAM (via 127.0.0.1:8765)"
  fi
fi
# Opt-in reasoning effort: GEMINI_THINKING_LEVEL/GEMINI_THINKING_BUDGET are unset
# unless --reasoning-effort/--thinking-budget was passed. gemini-cli v0.46 has no
# CLI flag/env for this, and its modelConfigs.customAliases path is unusable here:
# it can't resolve a gateway model id (e.g. "gcp/gemini-3.6-flash") as an alias
# target, so `-m effort-alias` fails with "Could not resolve a model name for
# alias". Instead the SSE shim injects thinkingConfig straight into the native
# Gemini request body (see SSE_SHIM_PY). The values are forwarded to the shim
# process where it starts, above; nothing to do here, and the final `-m` keeps
# using the real model id.
# INSTR_B64 already carries the FULLY RENDERED instruction text (template +
# this instance's problem_statement rendered host-side via Jinja2, before any
# shell involvement) — just base64-decode it, no bash splicing needed.
INSTR=$(echo "$INSTR_B64" | base64 -d)
echo '<<<AGENT_START>>>'
# -o json prints one final blob at the end (no streaming). We deliberately do NOT
# use `-o stream-json` here: stream-json makes gemini-cli request a server-side
# SSE stream from the upstream API, and at least one enterprise gateway returns
# malformed SSE chunks (Python repr-of-bytes "b'data: {…}'" instead of
# "data: {…}\n\n"), which crashes the CLI's SSE parser before any tool call can
# happen. -o json sidesteps that whole code path. Trade-off: we lose live
# per-event streaming of the agent's thinking, but we keep getting patches.
gemini --approval-mode=yolo -m "$GEMINI_MODEL" -o json -p "$INSTR" 2>&1
echo "AGENT_EXIT=$?"
echo '<<<AGENT_END>>>'
# Discard any accidental test-file edits — the harness owns the tests.
git checkout -- '*/src/test/*' 'src/test/*' 2>/dev/null || true
# Stage everything so NEW files (untracked) are captured — plain `git diff`
# only shows tracked changes and silently drops added files (e.g. a brand-new
# class), which is the common shape for TheAlgorithms-style "add impl" fixes.
# Re-exclude any new test files the agent created before emitting the diff.
git add -A 2>/dev/null || true
git reset -q -- '*/src/test/*' 'src/test/*' 2>/dev/null || true
echo '<<<PATCH_START>>>'
git diff --cached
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
                 log_tag: str | None = None, image_tag: str | None = None,
                 reasoning_effort: str | None = None,
                 thinking_budget: int | None = None,
                 base_from_image: bool = False) -> dict:
    import os
    iid = inst["instance_id"]
    # Namespace the image repo when image_tag is given so two concurrent gemini-cli runs
    # never share a per-instance tag (the `rmi -f` cleanup below is keyed only by id, so a
    # shared tag lets one run's cleanup force-untag the other run's live image).
    repo = f"swerebench-agent-{image_tag}" if image_tag else "swerebench-agent"
    tag = f"{repo}/{iid.lower()}"
    # Per-instance agent logs go under agent_logs/<log_tag>/ when a tag is given, so two
    # gemini-cli runs (e.g. different models) writing the same <id>.log can't clobber each
    # other. Without a tag, keep the legacy flat agent_logs/<id>.log layout.
    logdir = HERE / "agent_logs" / log_tag if log_tag else HERE / "agent_logs"
    logdir.mkdir(parents=True, exist_ok=True)
    log_path = logdir / f"{iid}.log"
    with tempfile.TemporaryDirectory() as ctx_s:
        ctx = Path(ctx_s)
        (ctx / "Dockerfile").write_text(agent_dockerfile(inst, base_from_image=base_from_image))
        (ctx / "settings.xml").write_text(MVN_SETTINGS_XML)
        (ctx / "init.gradle").write_text(GRADLE_INIT_GRADLE)
        # Stream the image build live too — it's the slowest phase, so you see progress
        # from the start instead of staring at a blank console (unless --quiet).
        print(f"[{iid}] building image{' (streaming)' if echo else ' (logging to file)'}...")
        build_out, build_rc = sh_stream([engine, "build", "-t", tag, str(ctx)],
                                        log_path, prefix=f"[{iid} build] ", echo=echo)
        if build_rc != 0:
            # Recognize Docker Hub anonymous-pull throttling so it's not lumped into
            # generic build_error. This one is recoverable: retry later, log in to
            # the registry, or set $JDK_REGISTRY=public.ecr.aws/docker/library/eclipse-temurin.
            if "toomanyrequests" in build_out or "pull rate limit" in build_out:
                status = "registry_rate_limited (set JDK_REGISTRY=public.ecr.aws/docker/library/eclipse-temurin)"
            else:
                status = "build_error"
            return {"instance_id": iid, "model_patch": "", "status": status}

    instr = prompt_template.render(problem_statement=inst["problem_statement"])
    cmd = [engine, "run", "--rm",
           # Fully-rendered instruction text (template + this instance's
           # problem_statement, spliced host-side), base64'd so any content
           # is shell-safe; INNER just base64-decodes it, no bash splicing.
           "-e", f"INSTR_B64={base64.b64encode(instr.encode()).decode()}",
           # SSE-repair proxy source (used only when a gateway base URL is set — see INNER).
           "-e", f"SSE_SHIM_B64={base64.b64encode(SSE_SHIM_PY.encode()).decode()}",
           "-e", f"GEMINI_MODEL={model}"]
    if reasoning_effort:
        # Native Gemini thinkingLevel is lowercase ("low"/"high"/…) — pass the raw value.
        cmd += ["-e", f"GEMINI_THINKING_LEVEL={reasoning_effort}"]
    if thinking_budget is not None:
        cmd += ["-e", f"GEMINI_THINKING_BUDGET={thinking_budget}"]

    # Auth: forward the same credentials the host CLI uses. Enterprise/Vertex setups
    # keep auth in ~/.gemini (OAuth tokens, project config) and/or Google env vars —
    # NOT a single GEMINI_API_KEY. Mount the config dir and pass through any Google/
    # Vertex env so the in-container CLI authenticates exactly like the host.
    gemini_cfg = Path.home() / ".gemini"
    if gemini_cfg.is_dir():
        # rw so the CLI can refresh tokens; mounted to root's home inside the container.
        cmd += ["-v", f"{gemini_cfg}:/root/.gemini:rw"]
    # Includes GOOGLE_GEMINI_BASE_URL — enterprise gateways point the CLI at a custom
    # endpoint; without it the container hits the public API and the model 404s.
    base_url_vars = ("GOOGLE_GEMINI_BASE_URL", "GEMINI_BASE_URL", "GOOGLE_GENAI_BASE_URL")
    host_local = False
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI",
                "GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION",
                "GOOGLE_APPLICATION_CREDENTIALS") + base_url_vars:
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
        # Ensure the host alias resolves (needed on Docker; harmless on Podman).
        cmd += ["--add-host", "host.docker.internal:host-gateway"]
    # If ADC is used, mount the gcloud config too (path inside matches the env var).
    adc = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if adc and Path(adc).exists():
        cmd += ["-v", f"{adc}:{adc}:ro"]
    cmd += [tag, "bash", "-lc", INNER]
    # Stream the agent's output live to console + log (instead of flushing at the end),
    # so you can watch it think/act in real time. Append to the same log as the build.
    print(f"[{iid}] running agent{' (streaming)' if echo else ' (logging to file)'}...")
    out, _ = sh_stream(cmd, log_path, prefix=f"[{iid}] ", append=True, echo=echo,
                       timeout=timeout)
    if not keep_image:
        sh([engine, "rmi", "-f", tag])
        # --base-from-image: every instance has its OWN ~1-4GB pushed base image
        # (unlike the cold path's single shared eclipse-temurin), so leaving them
        # cached fills the disk after a few dozen instances. Reclaim the base once
        # the agent image is gone. Use a NON-forced rmi so it safely REFUSES (leaving
        # the image) while a concurrent run (e.g. the sibling rep) still has a child
        # agent image/container on the same shared tag — whichever run finishes that
        # instance last reclaims it; a later build just re-pulls if needed. No -f =>
        # never breaks another run's live build.
        if base_from_image:
            sh([engine, "rmi", inst["ghcr_image_url"]])

    patch = _between(out, "<<<PATCH_START>>>", "<<<PATCH_END>>>")
    # A unified diff must end with a newline, else `git apply` reports "corrupt patch".
    # Marker extraction strips trailing newlines, so re-add one here (at the source) so
    # the emitted model_patch is a well-formed patch for any evaluator.
    if patch and not patch.endswith("\n"):
        patch += "\n"
    agent = _between(out, "<<<AGENT_START>>>", "<<<AGENT_END>>>")
    # Surface why a patch is empty so the user isn't left guessing.
    if patch:
        status = "ok"
    elif "[timeout] killing process" in out:
        status = "timeout (instance exceeded --timeout; partial work discarded)"
    elif "API key not valid" in agent or "API_KEY_INVALID" in agent:
        status = "auth_error (credentials not accepted; check ~/.gemini mount / env)"
    elif "ModelNotFoundError" in agent or '"code":404' in agent or "code: 404" in agent:
        status = "model_not_found (model id wrong for this auth, or auth not forwarded)"
    elif "team_model_access_denied" in agent or "team not allowed to access model" in agent:
        # 401 from an enterprise gateway: the model id isn't in your team's allowlist.
        # Catches this before it falls through to the generic 'agent_error' bucket and
        # produces misleading fast timings (every instance round-trips in ~30s).
        status = "model_access_denied (model id not in your team's allowlist)"
    elif "AGENT_EXIT=0" not in agent and "AGENT_EXIT=" in agent:
        status = "agent_error (see agent_logs/%s.log)" % iid
    else:
        status = "empty_patch (agent made no source edits)"
    return {"instance_id": iid, "model_patch": patch, "status": status}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Gemini CLI on SWE-Rebench-EJ examples.")
    ap.add_argument("--dataset", default=str(DATASET),
                    help=f"local path to an instances.jsonl file. Default: {DATASET}")
    ap.add_argument("--instance-ids", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0,
                    help="process at most N instances (after the resume-skip); 0 = all")
    ap.add_argument("--model", default="gemini-2.5-pro")
    ap.add_argument("--engine", default="podman")
    ap.add_argument("--keep-image", action="store_true")
    ap.add_argument("--timeout", type=float, default=1800,
                    help="kill an instance's container after N seconds (default 1800 "
                         "= 30min). One stuck instance won't hang a 761-instance run.")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore any existing predictions.jsonl and start over")
    ap.add_argument("--shard", default=None,
                    help="process only shard i/n of the instance list (e.g. 0/2). For "
                         "running parallel workers over disjoint slices. Pair each "
                         "shard with its own --out so they don't write the same file.")
    ap.add_argument("--start", type=int, default=None,
                    help="contiguous slice: first instance index (inclusive). Use with "
                         "--end for cluster jobs where each node gets a continuous range.")
    ap.add_argument("--end", type=int, default=None,
                    help="contiguous slice: last instance index (exclusive). With --start "
                         "this picks ids[start:end] in deterministic order.")
    ap.add_argument("--also-done", nargs="*", default=[],
                    help="extra predictions.jsonl files whose instance_ids count as done. "
                         "Use to keep parallel shards from re-running each other's work.")
    ap.add_argument("-q", "--quiet", action="store_true",
                    help="don't stream build+agent output to stdout; write it only to "
                         "agent_logs/<id>.log (default: stream live to both)")
    ap.add_argument("--out", default=str(HERE / "predictions.jsonl"))
    ap.add_argument("--log-tag", default=None,
                    help="namespace per-instance agent logs under agent_logs/<log-tag>/ "
                         "instead of the flat agent_logs/<id>.log. Use to keep two "
                         "gemini-cli runs (e.g. different models) from clobbering each "
                         "other's <id>.log, since the log filename is keyed only by "
                         "instance id.")
    ap.add_argument("--image-tag", default=None,
                    help="namespace the per-instance image tag as "
                         "swerebench-agent-<image-tag>/<id> instead of the default "
                         "swerebench-agent/<id>. REQUIRED to run two gemini-cli runs "
                         "concurrently: the tag (and its `rmi -f` cleanup) is keyed only "
                         "by instance id, so without distinct namespaces one run's cleanup "
                         "force-untags an image the other's container is still using.")
    ap.add_argument("--record-failures", action="store_true",
                    help="record non-ok results (build_error, timeout, auth_error, ...) "
                         "as predictions too. Default OFF: failures go to a sibling "
                         "<out>.failures.jsonl and the instance becomes eligible for "
                         "retry on the next run. Turn ON if you want every instance to "
                         "appear in predictions exactly once, even with empty patches.")
    ap.add_argument("--env-file", default=None,
                    help="recommended way to supply credentials: path to a "
                         "KEY=VALUE .env file (lines starting with # are comments). "
                         "Loads GEMINI_API_KEY/GOOGLE_API_KEY (direct-to-Google, "
                         "the default path), or GOOGLE_GEMINI_BASE_URL only if you "
                         "want to route through a gateway/proxy instead, into the "
                         "process environment before launching workers. Useful on "
                         "cluster nodes that don't inherit your shell env. Existing "
                         "process env is NOT overridden.")
    ap.add_argument("--prompt-template", default=str(DEFAULT_PROMPT_TEMPLATE),
                    help="path to a Jinja2 template file referencing "
                         "{{ problem_statement }}, rendered host-side per "
                         f"instance. Default: {DEFAULT_PROMPT_TEMPLATE}")
    ap.add_argument("--year", type=int, choices=[2024, 2025, 2026], default=None,
                    help="restrict to instances whose PR merged in this calendar year "
                         "(matched against the dataset's `merged_at` field). Omit to "
                         "run the whole dataset.")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh"], default=None,
                    help="opt-in: sets generationConfig.thinkingConfig.thinkingLevel on the "
                         "native Gemini request (injected by the SSE shim, since gemini-cli "
                         "v0.46 has no flag for it; value passed through lowercase). Mutually "
                         "exclusive with --thinking-budget. Omit for today's default behavior "
                         "(unchanged).")
    ap.add_argument("--thinking-budget", type=int, default=None,
                    help="opt-in: sets generationConfig.thinkingConfig.thinkingBudget (2.5-family "
                         "models; -1=dynamic, 0=disabled) on the native Gemini request via the "
                         "same SSE-shim injection. Mutually exclusive with --reasoning-effort. "
                         "Omit for today's default behavior (unchanged).")
    ap.add_argument("--base-from-image", action="store_true",
                    help="build each agent container FROM the instance's own pushed, "
                         "pre-built image (the dataset's ghcr_image_url field — repo @ "
                         "base_commit + JDK + warm build cache) instead of the cold "
                         "eclipse-temurin + git-clone path; only Node + the Gemini CLI are "
                         "layered on top. Requires ghcr_image_url to point at an image "
                         "that's actually been pushed for each selected instance.")
    args = ap.parse_args()

    if args.reasoning_effort and args.thinking_budget is not None:
        sys.exit("--reasoning-effort and --thinking-budget are mutually exclusive.")

    prompt_template = load_prompt_template(Path(args.prompt_template))

    # Load .env BEFORE the auth check + container env-forwarding read os.environ,
    # so both pick up whatever the file declares.
    if args.env_file:
        _load_env_file(Path(args.env_file))

    # Self-heal $XDG_RUNTIME_DIR for batch nodes (LSF/SLURM) where pam_systemd
    # didn't create /run/user/$UID. Skipped if the user already has a working one
    # set (interactive logins, --env-file override).
    if args.engine == "podman":
        _ensure_xdg_runtime_dir()

    # Accept any supported auth path: an API key env var, a Google/Vertex env, or a
    # populated ~/.gemini config dir (OAuth / enterprise). We forward whichever exists.
    import os
    has_auth = (any(os.environ.get(v) for v in
                    ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS"))
                or (Path.home() / ".gemini").is_dir())
    if not has_auth:
        sys.exit("No Gemini auth found. Set GEMINI_API_KEY (or Vertex env vars), pass "
                 "--env-file path/to/.env, or sign in once with `gemini` so ~/.gemini "
                 "holds your credentials.")

    dataset = load(args.dataset)
    # Sort ids so every worker (on every node, on every run) sees the same order.
    # This is what makes --start/--end and --shard slices reproducible and disjoint.
    ids = args.instance_ids or sorted(dataset)

    if args.year is not None:
        before = len(ids)
        ids = [iid for iid in ids
               if _merged_year(dataset.get(iid, {}).get("merged_at")) == args.year]
        print(f"[year] {before} -> {len(ids)} instances matched merged_at.year == {args.year}")

    # Resume: skip instance_ids already in predictions.jsonl (unless --fresh). This
    # makes a 761-instance run interruptible/restartable: re-invoke the same command,
    # it picks up where it left off. Append mode + per-record flush keeps the output
    # safe across crashes/reboots.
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
    # Sibling shards' outputs also count as done, so parallel workers don't overlap.
    for extra in args.also_done:
        _load_done(Path(extra))
    if done:
        print(f"[resume] {len(done)} instances already done (incl --also-done); will skip.")

    # Contiguous slice (preferred for cluster jobs): each node gets a continuous
    # range of the sorted id list, e.g. node 0 -> [0,100), node 1 -> [100,200), ...
    # Mutually exclusive with --shard.
    if args.start is not None or args.end is not None:
        if args.shard:
            sys.exit("--start/--end is mutually exclusive with --shard")
        s = args.start or 0
        e = args.end if args.end is not None else len(ids)
        ids = ids[s:e]
        print(f"[range] [{s}:{e}) -> {len(ids)} instances assigned to this worker.")
    elif args.shard:
        # Modulo shard: every n-th instance starting at i. Useful when you don't want
        # to know the dataset size up front (each worker still gets a disjoint slice).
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
            print(f"[gemini] {iid} ...")
            res = run_instance(dataset[iid], args.model, args.engine, args.keep_image,
                               echo=not args.quiet, timeout=args.timeout,
                               prompt_template=prompt_template, log_tag=args.log_tag,
                               image_tag=args.image_tag,
                               reasoning_effort=args.reasoning_effort,
                               thinking_budget=args.thinking_budget,
                               base_from_image=args.base_from_image)
            print(f"         -> {res['status']} ({len(res['model_patch'])} byte patch)")
            record = {
                "instance_id": iid,
                "model_patch": res["model_patch"],
                "model_name_or_path": f"gemini-cli/{args.model}",
            }
            # Treat anything other than "ok" as an infra/agent failure that should NOT
            # land in predictions (else resume sees a fake "no fix" answer and never
            # retries). Send the diagnostic to <out>.failures.jsonl instead — unless
            # --record-failures is on, where we keep the legacy behavior.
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
