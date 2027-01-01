<p align="center">
  <img src="assets/swe-ristretto-logo.png" alt="" width="84">
</p>
<h1 align="center">SWE-Ristretto</h1>
<p align="center">A continuously-updated, validated benchmark of real GitHub issue-resolution tasks for enterprise Java.</p>

<p align="center">
  <a href="https://ibm-foundation.github.io/SWE-Ristretto/">Webpage</a> ·
  <a href="https://ibm-foundation.github.io/SWE-Ristretto/leaderboard.html">Leaderboard</a> ·
  <a href="https://github.com/ibm-foundation/SWE-Ristretto">GitHub</a> ·
  <a href="https://huggingface.co/datasets/ibm-research/SWE-Ristretto">Hugging Face</a>
</p>

---

SWE-Ristretto pairs a validated dataset of real (repository, issue, fix-PR) tasks with the full pipeline used to build it: repository/PR mining, dataset packaging, coding-agent runners, a scoring harness, a dataset browser, and a public leaderboard.

## About the dataset

- **839** validated instances across **90** distinct repositories
- Build systems: **Maven** (739) and **Gradle** (100)
- Working JDKs (LTS): **8** (×216), **11** (×185), **17** (×331), **21** (×107)
- **7,339** `FAIL_TO_PASS` test methods, **31,477** `PASS_TO_PASS` test methods
- PR years: **2024** (337), **2025** (322), **2026** (180)
- Held-out **test set (v1)**: the **180** instances merged in 2026 — see [`huggingface_release/data/instances_2026_test_v1.jsonl`](huggingface_release/data/instances_2026_test_v1.jsonl). 2024/2025 instances are part of the broader pool only, not the test set.

Each instance is a real GitHub issue + its fix PR: the agent gets the repository at the commit *before* the fix plus the issue text, and must produce a patch that makes the PR's own tests pass (fail→pass on `FAIL_TO_PASS`, no regressions on `PASS_TO_PASS`). Format follows [SWE-bench](https://github.com/swe-bench/SWE-bench) / [SWE-rebench-V2](https://huggingface.co/datasets/nebius/SWE-rebench-V2) conventions.

A 5-row sample lives at [`example/data/instances_example.jsonl`](example/data/instances_example.jsonl) — enough to try every tool in this repo without pulling the full dataset. The full task pool is [`huggingface_release/data/instances_all.jsonl`](huggingface_release/data/instances_all.jsonl) (839 rows); the held-out leaderboard test set is [`huggingface_release/data/instances_2026_test_v1.jsonl`](huggingface_release/data/instances_2026_test_v1.jsonl) (180 rows, 2026-merged only). See **[`huggingface_release/README.md`](huggingface_release/README.md)** for the complete dataset card (full schema, validation methodology, licensing, known limitations).

### Schema (most relevant fields)

| field | meaning |
| --- | --- |
| `instance_id` | Unique id, `<owner>__<repo>-<pr>` |
| `repo` | GitHub `owner/repo` |
| `base_commit` | Repository state **before** the fix |
| `problem_statement` | Issue text — the agent's input |
| `patch` / `test_patch` | Gold solution diff / the diff with the gating tests — never fed to the agent |
| `FAIL_TO_PASS` / `PASS_TO_PASS` | Test methods (`Class::method`) that gate the fix |
| `install_config` | `{base_image_name, build_tool, uses_wrapper, test_cmd}` |
| `java_version` | JDK that builds and runs the tests correctly (8/11/17/21) |
| `ghcr_image_url` | Pre-built container image for this instance, e.g. `ghcr.io/swe-glue/swe-ristretto-<id>:v3` — repo already checked out at `base_commit` with the right JDK + build-tool mirror config baked in |

Full field-by-field documentation (including `metadata`/`meta`) is in [`huggingface_release/README.md`](huggingface_release/README.md#schema).

## Code map

| Path | What it is |
| --- | --- |
| [`data_collection/`](data_collection/README.md) | Stage 1: discovers eligible Java repositories on GitHub, mines merged PRs linked to closed issues, filters to real bug-fix-shaped candidates. |
| [`java_analysis/`](java_analysis/README.md) | Standalone analyzer for a single Java repo (framework/pattern/complexity detection) plus an LLM-based PR task-category tagger (`label_pr.py`). |
| [`huggingface_release/`](huggingface_release/README.md) | The dataset card, `push_to_hub.py`, and `data/instances_all.jsonl` / `data/instances_2026_test_v1.jsonl` — the packaged, released dataset and its held-out test split. |
| [`generation/`](generation/README.md) | Four coding-agent runners (Claude Code, Codex, Gemini, mini-swe-agent) that solve instances inside a throwaway container and write `predictions.jsonl`, plus the shared `image_builder.py` Dockerfile logic. |
| [`eval/evaluate.py`](eval/evaluate.py) | Scoring harness: applies `test_patch` + a prediction's `model_patch`, runs the recorded `test_cmd`, parses JUnit XML, reports resolved/unresolved. |
| [`visualization/`](visualization/README.md) | `view_dataset.py` — a local web UI for browsing/searching/filtering the dataset. |
| [`docs/`](docs/index.html) | The public [webpage](https://ibm-foundation.github.io/SWE-Ristretto/) and [leaderboard](https://ibm-foundation.github.io/SWE-Ristretto/leaderboard.html) — static pages (`index.html`, `leaderboard.html` + `swe-ristretto-eval.json`), deployable as-is to any static host (e.g. GitHub Pages serving from `/docs`). |
| [`example/data/instances_example.jsonl`](example/data/instances_example.jsonl) | 5-instance sample used throughout this README and the sub-READMEs for copy-pasteable examples. |

## Running generation

Each of the four runners in `generation/` either builds its agent's container **from scratch** (clones the repo live, pulls a JDK base image, installs the exact Maven/Gradle version) or **from the instance's own provided image** (`--base-from-image`), skipping the live clone and build-tool install entirely since the pulled image already has the repo checked out at `base_commit` with a warm dependency cache. The pulled reference always comes straight from the dataset's own `ghcr_image_url` field (not a hardcoded tag — different instances are pushed as `:v1` or `:v3`). See **[`generation/README.md`](generation/README.md)** for the full flag reference, auth setup, and safety model.

```bash
cd generation

# From scratch (any of the four runners) — live clone + JDK pull, needs network
python run_claude.py --env-file claude.env \
    --dataset ../example/data/instances_example.jsonl \
    --instance-ids hub4j__github-api-2180

# From the instance's provided image (any of the four runners) — builds FROM
# whatever ghcr_image_url names for this instance instead of cloning
python run_gemini.py --env-file gemini.env \
    --dataset ../example/data/instances_example.jsonl \
    --instance-ids hub4j__github-api-2180 --base-from-image
```

## Running evaluation

`eval/evaluate.py` scores a `predictions.jsonl` (one `{instance_id, model_patch, model_name_or_path}` per line — exactly what the `generation/` runners write) against the dataset. Like `generation/`, it supports both a from-scratch path (default) and scoring directly against each instance's provided image (`--use-image`):

```bash
cd eval

# From scratch — builds a fresh image per instance (live JDK pull + git clone)
python evaluate.py --predictions preds.jsonl \
    --dataset ../example/data/instances_example.jsonl \
    --instance-ids hub4j__github-api-2180

# From the instance's provided image — pulls ghcr.io/swe-glue/swe-ristretto-hub4j__github-api-2180:v3
# and scores fully offline (--network=none) against the exact command the image was proven with
python evaluate.py --predictions preds.jsonl \
    --dataset ../example/data/instances_example.jsonl \
    --instance-ids hub4j__github-api-2180 --use-image
```


## Visualizing the dataset

```bash
python visualization/view_dataset.py --dataset example/data/instances_example.jsonl
```

See **[`visualization/README.md`](visualization/README.md)** for what it shows and the full option list.

## License

Code in this repository is licensed under [Apache 2.0](LICENSE). The released dataset itself is [CDLA-Permissive-2.0](huggingface_release/LICENSE-DATA), and each instance's source code retains its own repository's original license (see [`huggingface_release/README.md`](huggingface_release/README.md#license)).
