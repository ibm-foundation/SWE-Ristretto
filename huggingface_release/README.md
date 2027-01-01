---
license: cdla-permissive-2.0
language:
- en
tags:
- code
- code-generation
- benchmark
- software-engineering
- java
- enterprise-java
- swe-bench
- swe-rebench
task_categories:
- text-generation
size_categories:
- 1K<n<10K
pretty_name: SWE-Ristretto
configs:
- config_name: default
  data_files:
  - split: train
    path: data/instances_all.jsonl
  - split: test
    path: data/instances_2026_test_v1.jsonl
---

# SWE-Ristretto — Enterprise Java SWE benchmark

[Webpage](https://ibm-foundation.github.io/SWE-Ristretto/) ·
[Leaderboard](https://ibm-foundation.github.io/SWE-Ristretto/leaderboard.html) ·
[GitHub](https://github.com/ibm-foundation/SWE-Ristretto) ·
[Hugging Face](https://huggingface.co/datasets/ibm-research/SWE-Ristretto)

A continuously-updated, validated benchmark of real GitHub issue-resolution tasks
specifically focused on **enterprise Java**. Each instance is a real
(repository, issue, fix-PR) tuple where the agent receives the repo at the commit
*before* the fix plus the issue text and must produce a patch that makes the PR's
tests pass.

Format follows
[SWE-bench](https://github.com/swe-bench/SWE-bench) /
[SWE-rebench-V2](https://huggingface.co/datasets/nebius/SWE-rebench-V2) conventions
so existing agentic harnesses work with minimal changes. Two enterprise-Java
specific additions:
- Each instance records a **`java_version`** that is verified to build and run the
  tests correctly (found by sweeping LTS JDKs 8/11/17/21 in a container).
- Each instance carries a per-instance reproducible **Dockerfile recipe** in the
  source repo (`docker_harness/dataset/instances/<id>.Dockerfile`), and a
  **pre-built container image** ready to pull (`ghcr_image_url`) — no local
  build required to evaluate against it.

## At a glance

- **Instances:** 839 validated (≥1 test method goes fail→pass, all PASS_TO_PASS stay green)
- **Distinct repositories:** 90
- **Build systems:** Maven (739) and Gradle (100)
- **Working JDKs (LTS):** 8 (×216), 11 (×185), 17 (×331), 21 (×107)
- **FAIL_TO_PASS test methods (total):** 7,339
- **PASS_TO_PASS test methods (total):** 31,477
- **PR years covered:** 2024–2026 (2024: 337, 2025: 322, 2026: 180)

The full pipeline before filtering produced 1,272 candidate instances; only the
839 that the validation harness confirms are *real* fail→pass tasks are released
here. Inconclusive / build-error / skip rows are excluded.

### Train / test split

- **`train`** (`data/instances_all.jsonl`, 839 rows): the full validated pool, spanning PRs merged in 2024–2026.
- **`test`** (`data/instances_2026_test_v1.jsonl`, 180 rows): the held-out **test set (v1)** used for leaderboard evaluation, restricted to the instances merged in 2026 only. 2024/2025 instances are kept out of the test set and used only as the broader task pool.

## Schema

Each row is one task instance. SWE-rebench-V2-aligned fields (top-level):

| field | type | meaning |
|---|---|---|
| `instance_id` | string | Unique id, `<owner>__<repo>-<pr>` |
| `repo` | string | GitHub `owner/repo` |
| `base_commit` | string | 40-char SHA — repository state **before** the fix |
| `patch` | string | Gold solution diff (non-test files). For scoring/reference; **do not feed to the agent** |
| `test_patch` | string | Diff with the tests that gate the fix. Applied by the harness, **not** the agent |
| `problem_statement` | string | Issue text — the agent's primary input |
| `pr_description` | string | Full PR description |
| `created_at` | string | ISO timestamp the linked issue (or PR if no issue) was originally filed. **Can predate the dataset's PR-merge window** — long-tail bugs reported years before they were fixed. |
| `merged_at` | string | ISO timestamp the PR was merged. This is the date the harness filtered on, so this field is always within 2024–2026. |
| `image_name` | string | Tag of the per-instance container image (recipe shipped with the source repo) |
| `ghcr_image_url` | string | Pre-built, ready-to-pull container image for this instance on the GitHub Container Registry: `ghcr.io/swe-glue/swe-ristretto-<instance_id_lowercase>:v3`. Pulling this image gives you the repo checked out at `base_commit` with the correct JDK and build-tool mirror config already in place — no local build needed. |
| `language` | string | `Java` |
| `java_version` | int | JDK that **builds and runs** the tests correctly (8/11/17/21) |
| `license` | string | The repository's SPDX license at `base_commit` (respect it per-instance) |
| `FAIL_TO_PASS` | list[string] | Test methods that fail before the patch and pass after, `Class::method` |
| `PASS_TO_PASS` | list[string] | Test methods that pass both before and after (regression guard) |
| `install_config` | struct | `{base_image_name, build_tool, uses_wrapper, test_cmd}` — how to build & run tests |
| `metadata` | struct | PR-level metadata (see below) |
| `meta` | struct | Provenance + harness validation details |

### `metadata`

| field | type | meaning |
|---|---|---|
| `issues_numbers` | list[int] | Issues this PR closes/fixes/resolves |
| `pr_labels` | list[string] | Reserved for the user's manual taxonomy; **always empty in this release**. |
| `pr_tags_github` | list[string] | Raw labels/tags scraped from the GitHub PR (`[]` if none). |
| `num_modified_files` | int | **Source** files changed by the fix (test files excluded) |
| `num_modified_lines` | int | **Source** lines changed (additions + deletions, test files excluded) |
| `llm_pr_categories` | list[string] | Multi-LLM consensus task categories ($\geq 2$ of 6 models agree). Drawn from the canonical seven-class vocabulary `{Bug fix, Feature addition, Refactoring, Documentation, Performance, Testing, Security}`. Categories are not mutually exclusive: a single PR can carry multiple tags (179 / 839 rows do). Models: DeepSeek V3.2, Kimi K2.5, MiniMax M2.5, Claude Sonnet 4.6, Gemini 3.1 Pro, GPT-5.4. Coverage across the 839 instances: Bug fix 50.8%, Feature addition 36.9%, Refactoring 21.6%, Documentation 8.2%, Performance 1.9%, Testing 1.8%, Security 0.7%. |

### `meta`

Harness-internal provenance: `stars`, `pr_title`, `merged_at`, `language_stats`,
`validation_status` (always `validated` in this release), `fail_to_pass: true`,
`container_exit`, `jdk_candidates_tried` (which JDKs the sweep tried).

## How instances are validated

Each instance is run through a containerized harness using the recorded
`install_config.test_cmd`:

1. Clone the repo and `git checkout base_commit` inside the container.
2. Apply `test_patch` (adds the failing tests).
3. Run the targeted test class — record per-method results from JUnit XML.
4. Apply the gold `patch` on top.
5. Re-run the same test class — record per-method results.
6. **Resolved iff** every method in `FAIL_TO_PASS` transitions from fail→pass
   **and** every method in `PASS_TO_PASS` stays passing (no regressions).

Per-method (not class-level) granularity is critical — class-level scoring would
miss instances where only specific methods change behaviour.

## Loading

```python
from datasets import load_dataset
ds = load_dataset("ibm-research/SWE-Ristretto", split="train")
print(len(ds))      # 839
print(ds[0].keys()) # ['instance_id', 'repo', 'base_commit', ...]

# Held-out leaderboard test set (v1) — 180 instances merged in 2026 only
test_ds = load_dataset("ibm-research/SWE-Ristretto", split="test")
print(len(test_ds)) # 180
```

## Evaluating an agent's solution

Predictions follow the SWE-bench standard: one JSON object per line, with
`instance_id`, `model_patch` (a unified-diff string applied at `base_commit`), and
`model_name_or_path`.

The companion harness in the source repository (`example_dataset/evaluate.py`) builds
the per-instance container, applies `test_patch` then your `model_patch`, runs the
recorded `test_cmd`, parses JUnit XML, and reports resolved counts.

```bash
python evaluate.py --predictions preds.jsonl
# -> resolved/unresolved + per-instance FAIL_TO_PASS/PASS_TO_PASS breakdown
```

## Build and run environment

The `install_config` makes each instance reproducible:
- `base_image_name` (e.g. `java_17`) — the JDK base image that builds and runs it.
- `build_tool` (`maven` / `gradle`) and `uses_wrapper` (whether the repo ships
  `mvnw` / `gradlew`).
- `test_cmd` — the exact command used by the validating harness.

The harness picks the working JDK by **sweeping** candidate LTS versions
(detected → 17 → 21 → 11 → 8) and keeping the first that builds + runs the tests.
The winning version is `java_version`.

Rather than rebuilding this environment yourself, you can pull the pre-built
image directly from each row's `ghcr_image_url`
(`ghcr.io/swe-glue/swe-ristretto-<instance_id_lowercase>:v3`) — it ships the
repo already checked out at `base_commit` with the matching JDK and
Maven/Gradle mirror config baked in, ready for `test_patch` + `model_patch` to
be applied and `test_cmd` to be run.

## Splits and configs

- **`train`** (`instances_all.jsonl`, 839 rows): the full validated pool, PRs merged 2024–2026.
- **`test`** (`instances_2026_test_v1.jsonl`, 180 rows): the held-out **test set (v1)**
  used for the public leaderboard, restricted to PRs merged in 2026. Every instance
  (train or test) is a public PR with a known fix; agents are scored against the
  recorded fail→pass behaviour, not on labels withheld from the data itself — the
  split exists to keep leaderboard comparisons anchored to one fixed, versioned
  slice rather than the whole, continuously-growing pool.

## License

- **Dataset packaging**: [CDLA-Permissive-2.0](LICENSE-DATA). You may use,
  modify, and redistribute the dataset (including for training models) with
  no attribution or share-back requirement beyond passing along the license
  text with any redistributed copy; outputs of computational analysis (e.g.
  trained models) are explicitly unrestricted by this license.
- **Per-instance code**: each row's `license` field is the repository's SPDX
  license at `base_commit`. Respect each repository's license when reproducing,
  redistributing, or building on top of its source.

## Ethical considerations / known limitations

- **PRs reflect their authors' choices** about what counts as "the fix." The
  benchmark scores against those tests; agent solutions that pass them aren't
  necessarily *the* correct fix or even the simplest one.
- **Inconclusive instances are excluded.** Roughly 34% of candidate PRs ran
  cleanly but didn't show a per-method fail→pass transition (e.g. tests already
  passed, or required a JDK no candidate satisfied). Excluding them keeps signal
  high, but biases the benchmark toward fixes whose tests cleanly gate them.
- **Container reproducibility ≠ binary determinism.** Maven/Gradle fetch
  dependencies at run time; transient resolver/network failures are possible.
- **Some PRs may have been seen by foundation models** trained on GitHub. The
  per-row `created_at` is included so users can filter by date for
  contamination-aware evaluation.

## Source and provenance

Built from public GitHub PRs in permissively-licensed Java repositories with
build/test signals (Maven `pom.xml` / Gradle `build.gradle*`, ≥1 modified test
file, exactly one linked closing issue). The full collection + analysis
pipeline lives at [github.com/ibm-foundation/SWE-Ristretto](https://github.com/ibm-foundation/SWE-Ristretto);
the public webpage and leaderboard are at
[ibm-foundation.github.io/SWE-Ristretto](https://ibm-foundation.github.io/SWE-Ristretto/).

## Citation

If you use this dataset in research:

```bibtex
@dataset{swe_rebench_ej,
  title = {SWE-Ristretto: A Validated Issue-Resolution Benchmark for Enterprise Java},
  author = {{The SWE-Ristretto authors}},
  year = {2026},
  publisher = {Hugging Face},
  url = {https://huggingface.co/datasets/ibm-research/SWE-Ristretto}
}
```

## Acknowledgements

Format influenced by:
[SWE-bench](https://github.com/swe-bench/SWE-bench),
[SWE-rebench-V2](https://huggingface.co/datasets/nebius/SWE-rebench-V2),
[SWE-PolyBench](https://github.com/amazon-science/SWE-PolyBench),
[Multi-SWE-bench](https://github.com/multi-swe-bench/multi-swe-bench).
