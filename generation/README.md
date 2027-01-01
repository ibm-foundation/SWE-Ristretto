# Generation

Runs a coding agent (Claude Code, Codex CLI, or Gemini CLI) against SWE-Rebench-EJ instances inside a throwaway container, producing a `predictions.jsonl` that `evaluate.py` can score. The three scripts below are "siblings": same CLI surface, file layout, sharding, resume semantics, `.env`-file handling, and output schema — learning one teaches you the others.

> `run_mini.py` (a fourth, model-agnostic runner wrapping [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) over a LiteLLM gateway) also lives in this directory but is **not** covered here — it has no "native CLI" to default to, so it's intentionally out of scope for this doc. It does share the dataset-default-path, Jinja2 prompt-template, and `image_builder.py`-based Dockerfile logic described below.

All four runners (plus `run_mini.py`) build their per-instance Dockerfiles from a shared `image_builder.py` module living alongside them in this directory — the JDK base image, the Maven/Gradle mirror config (`settings.xml`/`init.gradle`, dodges `repo.maven.apache.org`/`plugins.gradle.org` rate limits), the shallow-fetch-with-retry repo checkout, the exact-version Maven/Gradle install (reads the repo's own wrapper/pom.xml instead of installing apt's stale default), and a Java-version cross-check (compares the dataset's `java_version` against what the repo's `pom.xml`/`build.gradle` actually declares, logging a warning on mismatch — it cannot change which JDK image was already pulled, since that decision happens before any repo file is readable; see `image_builder.java_version_check_block()`'s docstring) are all defined once there instead of duplicated per runner. `eval/evaluate.py` imports from the same module (its own build-context code path, `eval_dockerfile()`, is separate and untouched by any of this).

## Stirrup runner (`run_stirrup.py`)

[Stirrup](https://github.com/ArtificialAnalysis/Stirrup) is a fifth, different kind of runner: its agent loop runs on the **host** and only its `code_exec` tool runs inside the instance's own pre-built image (`ghcr_image_url`). No agent CLI is installed in the container and nothing is built, so it behaves like `--base-from-image` always being on. `stirrup_provider.py` holds the small `DockerCodeExecToolProvider` subclass that makes this work (Stirrup's stock one bind-mounts an empty dir over the working directory, which would hide `/workspace/repo`).

It must be run with a Python >= 3.12 environment that has Stirrup installed (this README's `requirements.txt` environment is not enough):

```bash
cd /path/to/Stirrup && uv sync --extra docker        # or: uv pip install -e '.[docker]'
export LITELLM_API_BASE=https://<gateway>  LITELLM_API_KEY=...   # any OpenAI-compatible endpoint
cd SWE-Ristretto/generation
/path/to/Stirrup/.venv/bin/python run_stirrup.py \
    --dataset ../example/data/instances_example.jsonl \
    --instance-ids hub4j__github-api-2180 --model aws/claude-sonnet-4-6
```

- `--model` is sent verbatim to the endpoint (`GET <base>/v1/models` lists valid ids). It also accepts `--base-url` and `--reasoning-effort`.
- Same shared flags as the other runners (`--instance-ids`, `--limit`, `--shard`, `--start/--end`, `--also-done`, `--fresh`, `--record-failures`, `--env-file`, `--prompt-template`, `--year`, `--run-tag`, `--timeout`, `-q`). Default `--out` is `predictions_stirrup.jsonl`; `model_name_or_path` is `stirrup/<model>`.
- Stirrup-specific: `--max-turns` (default **100**; Stirrup's own default of 30 is too low for build/test loops), `--shell-timeout` (per command, default 900 s), `--max-tokens`, `--context-window` (Stirrup summarises history at 70% of it; set it to the model's real window).
- `--engine podman` (default) only locates the container API socket and sets `DOCKER_HOST`; Stirrup talks to the engine through the Docker SDK.
- The agent gets only `code_exec` plus a `finish(reason)` tool; Stirrup's default web tools are deliberately not attached (the prompt forbids internet use). Per-instance logs: `agent_logs/[<tag>/]<id>.log` (status, turns, tokens, duration) and `<id>.stirrup.json` (full message trace).
- Patch extraction runs in the container after the agent stops: `git add -N .`, then `git diff HEAD` excluding `src/test/**`, `mvnw`, and crash dumps (`*.core`, `hs_err_pid*.log`).
- Running the `amd64` instance images on an Apple-silicon host goes through QEMU emulation, which is slow and makes the JVM crash intermittently; use a native `amd64` host for real benchmark runs, and give a Podman VM enough memory (>= 6-8 GiB).

## Safety model (two layers of isolation)

1. **Container isolation** — the agent runs inside the instance's own container (repo checked out at `base_commit`, correct JDK + build tool). It never sees `test_patch` or the gold `patch`, and can only read/modify that one checkout.
2. **Non-interactive auto-approval** — each CLI is invoked with its own "don't ask, just do it" flag (`--dangerously-skip-permissions` for Claude, `--full-auto`/`--dangerously-bypass-approvals-and-sandbox` for Codex, `--approval-mode=yolo` for Gemini), since a non-TTY container can never answer an approval prompt. This is safe only because layer 1 already confines the blast radius to the throwaway container.

The agent is given **only** `problem_statement` — never the gold patch or test patch. After it finishes, the harness takes `git diff` of the repo as the candidate `model_patch`.

## The three runners

Each one **defaults to running its own specialized CLI directly against the model provider** — no gateway/LiteLLM involved unless you explicitly configure one (e.g. by setting a base-URL override in your `.env` file).

| Script | Agent | Default auth | Opt-in gateway path |
| --- | --- | --- | --- |
| `run_claude.py` | [Claude Code CLI](https://github.com/anthropics/claude-code) (`claude --print`) | Direct `ANTHROPIC_API_KEY` | `ANTHROPIC_BASE_URL` (Anthropic-wire proxy), or Bedrock/Vertex |
| `run_codex.py` | [OpenAI Codex CLI](https://github.com/openai/codex) (`codex exec`) | Direct `OPENAI_API_KEY` | `OPENAI_BASE_URL` / Azure OpenAI (`AZURE_OPENAI_*`) |
| `run_gemini.py` | [Gemini CLI](https://github.com/google-gemini/gemini-cli) | Direct `GEMINI_API_KEY` / `GOOGLE_API_KEY` | `GOOGLE_GEMINI_BASE_URL`, or Vertex |

All three write `predictions.jsonl` (`{instance_id, model_patch, model_name_or_path}`) plus per-instance logs under `agent_logs/`.

## Setup

Install the host-side dependencies (just `jinja2`, for prompt rendering):

```bash
pip install -r requirements.txt
```

Each runner also needs:

1. A container engine — `podman` (default) or `docker`, selectable via `--engine`.
2. **Credentials for its model provider.** The recommended way is a `.env`-style `KEY=VALUE` file passed via `--env-file path/to/some.env` — it's loaded into the process environment before launching workers, and never overrides variables already set in your shell. Plain environment variables work too, if you'd rather export them directly.

```bash
# claude.env
ANTHROPIC_API_KEY=sk-ant-...

# codex.env
OPENAI_API_KEY=sk-...

# gemini.env
GEMINI_API_KEY=...
```

| Script | Direct-auth env vars (default path) | Alternate paths |
| --- | --- | --- |
| `run_claude.py` | `ANTHROPIC_API_KEY` | `ANTHROPIC_AUTH_TOKEN`; Bedrock (`CLAUDE_CODE_USE_BEDROCK=1` + AWS creds); Vertex (`CLAUDE_CODE_USE_VERTEX=1` + `GOOGLE_APPLICATION_CREDENTIALS`); a mounted `CLAUDE_HOST_CONFIG_DIR` |
| `run_codex.py` | `OPENAI_API_KEY` | `AZURE_OPENAI_API_KEY` + `AZURE_OPENAI_ENDPOINT`; a signed-in `~/.codex` config dir |
| `run_gemini.py` | `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Vertex env (`GOOGLE_GENAI_USE_VERTEXAI`, `GOOGLE_CLOUD_PROJECT`, ...); a mounted `~/.gemini` |

If the engine is `podman`, each script self-heals `$XDG_RUNTIME_DIR` when it's missing/unwritable (common on LSF/SLURM batch nodes), so nothing extra is needed there.

## Dataset input

`--dataset` is a local path to an `instances.jsonl`-format file (defaults to
`../huggingface_release/data/instances.jsonl`, relative to each script).

## Usage

```bash
# Claude Code — direct Anthropic auth via .env file
python run_claude.py --env-file claude.env

# Codex CLI — direct OpenAI auth, explicit model
python run_codex.py --env-file codex.env --model gpt-5.5

# Gemini CLI — direct Google auth
python run_gemini.py --env-file gemini.env --model gemini-2.5-pro

# Point at a different local dataset file
python run_claude.py --env-file claude.env --dataset path/to/instances.jsonl

# Run just one instance, with a chosen model
python run_claude.py --env-file claude.env \
    --instance-ids OpenAPITools__openapi-generator-22970 --model claude-opus-4-8

# Shard a bulk run across two parallel workers
python run_codex.py --env-file codex.env --shard 0/2 --out preds_p1.jsonl --record-failures
python run_codex.py --env-file codex.env --shard 1/2 --out preds_p2.jsonl --record-failures
```

## Shared CLI options

These flags behave identically across all three scripts:

| Flag | Description | Default |
| --- | --- | --- |
| `--dataset PATH` | Local JSONL path — see "Dataset input" above | `../huggingface_release/data/instances.jsonl` |
| `--instance-ids [ID ...]` | Only process these instance ids | all instances in the dataset |
| `--limit N` | Process at most N instances (after resume-skip); `0` = all | `0` |
| `--model MODEL` | Model id/alias, passed through verbatim to the CLI | varies per script (see each script's `--help`) |
| `--engine {podman,docker}` | Container engine | `podman` |
| `--keep-image` | Don't delete the built image after the run | off (image is removed) |
| `--timeout SECONDS` | Kill a stuck instance's container after this many seconds | `1800` (30 min) |
| `--fresh` | Ignore any existing `--out` file and start over | off (resumes) |
| `--shard i/n` | Process only shard `i` of `n` (disjoint slices for parallel workers) — mutually exclusive with `--start`/`--end` | — |
| `--start N` / `--end N` | Contiguous slice `[start, end)` of the instance list | full list |
| `--also-done [FILE ...]` | Extra `predictions.jsonl` files whose instance ids count as "already done" — keeps parallel shards from redoing each other's work | none |
| `-q`, `--quiet` | Don't stream build/agent output to stdout; log only to `agent_logs/<id>.log` | off (streams live) |
| `--out PATH` | Output predictions path | `predictions.jsonl` |
| `--record-failures` | Record non-`ok` results (`build_error`, `timeout`, `auth_error`, ...) into `--out` too. Default off: failures go to a sibling `<out>.failures.jsonl` and remain eligible for retry on the next run | off |
| `--env-file PATH` | Recommended way to supply credentials: load a `KEY=VALUE` file into the process env before launching workers (existing env vars are never overridden) | — |
| `--prompt-template PATH` | Path to a Jinja2 template file referencing `{{ problem_statement }}`, rendered host-side once per instance and shipped into the container as the agent's instruction text | `prompt_template.jinja` (alongside the scripts) |
| `--year {2024,2025,2026}` | Only process instances whose PR's `merged_at` falls in this year | all years |
| `--reasoning-effort VALUE` | Forwarded to the underlying CLI's own reasoning/thinking-effort flag (choices and exact wire format differ per script — see each script's `--help`) | unset (today's default behavior) |
| `--run-tag SLUG` (`run_claude.py`, `run_codex.py`) / `--log-tag` + `--image-tag` (`run_gemini.py`) | Namespaces image tags and `agent_logs/` so concurrent runs (e.g. different models against the same dataset) don't collide | none |
| `--base-from-image` | Build the agent container FROM the instance's own pushed, pre-built image (the dataset's `ghcr_image_url` field) instead of the cold eclipse-temurin + git-clone path — skips the live clone and build-tool install entirely, only layering the CLI on top. Each instance's pushed image may be tagged `:v1` or `:v2`; the runner always reads the exact reference from `ghcr_image_url` rather than assuming one tag. | off (builds from scratch) |

Run any script with `--help` for the authoritative, full list — a few options are specific to one runner (e.g. `run_gemini.py`'s `--thinking-budget`).

### Customizing the prompt

The instruction text handed to the agent lives in `prompt_template.jinja` — a [Jinja2](https://jinja.palletsprojects.com/) template referencing `{{ problem_statement }}`, rendered host-side (with `undefined=StrictUndefined`, so a missing variable fails loudly instead of silently rendering blank) before anything reaches the container. To experiment with a different prompt, copy the file, edit it, and pass `--prompt-template path/to/your_template.jinja`; no code changes needed — it can use any Jinja2 feature (conditionals, loops, filters), not just a flat placeholder. This replaced the old `eval/PROMPTS.py` module (a hardcoded `{"v1": ..., "v2": ...}` dict selected via `--prompt {v1,v2}`), which also had a broken import path in this checkout — both issues are fixed by moving to a single external Jinja2 template file alongside the scripts. Requires `pip install jinja2` (see `requirements.txt`).

## How it works

1. **Build an agent image.** A Dockerfile is generated per instance: start from the right `eclipse-temurin` JDK image for that instance's `java_version` (registry overridable via `$JDK_REGISTRY` to dodge Docker Hub's anonymous pull rate limit), shallow-clone the repo at `base_commit`, install the exact Maven/Gradle version the repo needs (unless it ships its own wrapper), then layer on Node and the chosen CLI.
2. **Render the prompt.** The host compiles `--prompt-template` as a Jinja2 template and renders it with this instance's `problem_statement`, then base64-encodes the fully-rendered result — kept shell-safe with no further substitution needed inside the container.
3. **Run the agent.** The container is started with the model/auth env vars forwarded in and the rendered instruction text, then the agent is invoked in its CLI's non-interactive/auto-approve mode. Output is streamed to both stdout and `agent_logs/<id>.log`.
4. **Extract the patch.** After the agent exits, the container script discards any edits under `src/test/` (the harness owns the tests), marks new files as intent-to-add (`git add -N .`) so `git diff` picks them up, and prints the diff between unmistakable markers. The host parses out just that diff as `model_patch`.
5. **Classify failures.** If no patch came out, the script inspects the captured transcript to label *why* (`auth_error`, `model_not_found`, `rate_limited`, `timeout`, `build_error`, `agent_error`, or `empty_patch`) so a failed run is diagnosable without re-running it.

## Output

- `predictions.jsonl` — one line per successfully-solved instance (plus failures too, if `--record-failures` is set): `{"instance_id": ..., "model_patch": "...", "model_name_or_path": "..."}`.
- `<out>.failures.jsonl` — non-`ok` results when `--record-failures` is *not* set, each tagged with a `status` string explaining the failure. Instances recorded here are automatically retried on the next run (they're not in `predictions.jsonl`, so they don't count as "done").
- `agent_logs/<id>.log` (or `agent_logs/<tag>/<id>.log` with a run/log tag) — the full build + agent transcript for that instance.

Score the result with the sibling evaluator:

```bash
python ../eval/evaluate.py --predictions predictions.jsonl
```
