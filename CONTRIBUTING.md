# Contributing to SWE-Ristretto

Thanks for your interest in contributing. SWE-Ristretto is both a **dataset** (real GitHub issue-resolution tasks for enterprise Java) and the **pipeline** that builds, runs, and scores it. Most contributions fall into one of these buckets:

- Fixing or improving a pipeline stage (`data_collection/`, `java_analysis/`, `generation/`, `eval/`, `visualization/`)
- Proposing new dataset instances or flagging a bad one
- Adding support for a new coding agent in `generation/`
- Documentation fixes

If you're not sure which bucket your idea fits, open an issue describing what you want to do before writing code — it's much easier to agree on an approach up front than to rework a finished PR.

## Project map

Read the root [`README.md`](README.md) first — its **Code map** table is the authoritative list of what lives where. In short, data flows through the repo in this order:

```
data_collection/  →  huggingface_release/  →  generation/  →  eval/
  (mine PRs)         (package dataset)       (solve tasks)    (score patches)
```

`java_analysis/` and `visualization/` are supporting tools (repo/PR analysis and a local dataset browser, respectively) that read the dataset but don't sit in the main pipeline. `docs/` is the static public leaderboard.

Every directory with real Python code has its own `README.md` with setup/usage/flag reference — read the one for the part of the pipeline you're touching before changing it.

## Development setup

There's no single repo-wide `requirements.txt`; each pipeline stage has its own:

```bash
pip install -r data_collection/requirements.txt
pip install -r java_analysis/requirements.txt
pip install -r generation/requirements.txt
```

`eval/evaluate.py` and `visualization/view_dataset.py` have no third-party dependencies (standard library only).

Most scripts take a `--dataset` flag pointing at a local `.jsonl` file. Use [`example/data/instances_example.jsonl`](example/data/instances_example.jsonl) (5 rows) for fast local iteration instead of pulling the full dataset — every README's usage examples are written against it.

Several pieces (repo/PR mining, running a coding agent, evaluating a patch) need a GitHub token and/or model-provider credentials and/or a container engine (`podman` or `docker`). Check the relevant README's **Setup** section for exactly what's required before you start — don't assume you need all of them for every change.

## Proposing changes to the pipeline code

1. Open an issue first for anything beyond a small, obvious fix (typo, broken link, off-by-one) — see "Getting agreement" below.
2. Make the change in the smallest relevant scope. Each pipeline stage is intentionally decoupled (see the shared-logic note in [`generation/README.md`](generation/README.md) about `image_builder.py`) — if you find yourself duplicating logic across two runners or stages, that's usually a sign it belongs in a shared module instead.
3. There is currently no automated test suite or CI in this repo. That means **you are the test suite**: before opening a PR, actually run the code path you changed end-to-end (against `example/data/instances_example.jsonl` if it touches dataset-shaped data) and say what you ran in the PR description. A plausible-looking diff that was never executed is not an acceptable PR here.
4. Match the surrounding code's style: minimal comments (only for non-obvious *why*, not restating *what* the code does), no speculative abstractions or config knobs for hypothetical future needs, and CLI flags/help text that match the conventions already used in that file (see any `generation/run_*.py` for the house style).
5. Update the relevant README in the same PR if you change a flag, default, or file path it documents. A stale README is worse than no README — this repo has had real bugs caused by docs/code drift (e.g. a flag that silently stopped matching what the code actually did), so keeping them in lockstep matters.

## Proposing new dataset instances

New instances come from `data_collection/`'s mining pipeline, not by hand-editing `instances.jsonl`. To propose a new source repository:

- Run `python -m data_collection.collect_data --scout-repos --topics <topic> --min-stars <N>` to see candidate repos and their estimated PR yield (see [`data_collection/README.md`](data_collection/README.md)).
- A repository is only eligible if it has a Maven or Gradle build, a permissive license (MIT, Apache-2.0, BSD-2/3-Clause, ISC, or 0BSD — see `PERMISSIVE_LICENSES` in `data_collection/config.py`), and is majority-Java.
- A mined PR only becomes a candidate instance if it touches both test and non-test files, has a linked closing issue with a real description, and isn't from a bot (Dependabot, Renovate, etc.).
- A candidate instance only becomes a **released** instance after it passes the containerized validation harness described in [`huggingface_release/README.md`](huggingface_release/README.md#how-instances-are-validated) — every `FAIL_TO_PASS` method must go fail→pass and every `PASS_TO_PASS` method must stay passing, at the per-method (not per-class) level.

If you want to suggest a specific repository or a batch of repositories, open an issue with the repo list and why you think they're a good fit (build system, rough PR volume, license) rather than mining and submitting raw data yourself — the validation step requires infrastructure (a container engine, time to run the full sweep) that's easier to coordinate than to redo.

## Reporting a bad instance

If you find an instance whose `problem_statement`, linked issue, or `FAIL_TO_PASS`/`PASS_TO_PASS` set looks wrong, open an issue with:

- the `instance_id`
- what's wrong (e.g. wrong linked issue, test that doesn't actually gate the fix, flaky test)
- how you found it (a specific command/run is more useful than "I think this looks off")

Don't open a PR that edits `instances.jsonl` directly — the file is generated by the pipeline, so a hand-edit will be overwritten by the next regeneration. Fix the underlying pipeline bug instead (most likely in `data_collection/` or the validation harness), and regenerate.

## Adding a new coding-agent runner to `generation/`

The four existing runners (`run_claude.py`, `run_codex.py`, `run_gemini.py`, `run_mini.py`) are deliberately written as "siblings" — same CLI surface, sharding/resume semantics, `.env`-file handling, and output schema (see [`generation/README.md`](generation/README.md)). If you're adding support for a new agent:

- Copy the closest existing sibling (most CLIs look like `run_claude.py`/`run_codex.py`; a LiteLLM-routed, model-agnostic harness looks like `run_mini.py`) and adapt only what's actually different — the CLI-install block and the in-container invocation.
- Reuse `generation/image_builder.py` for the Dockerfile-building pieces that are identical across runners (JDK image selection, Maven/Gradle mirror config, checkout, exact-version tool install, the Java-version cross-check) rather than re-deriving them.
- Support both the from-scratch build path and `--base-from-image` (build FROM the instance's own `ghcr_image_url` instead of cloning) — every existing runner supports both.
- Keep the two safety layers intact: the agent only ever sees the repo checked out at `base_commit` (never `test_patch` or the gold `patch`), and the agent's CLI runs in a non-interactive/auto-approve mode because it's already confined to a throwaway container.

## Getting agreement before a larger change

For anything that changes a public interface (a dataset field, a CLI flag someone might already script against, the schema of `predictions.jsonl`) or restructures a pipeline stage, open an issue describing the problem and your proposed approach before implementing it. This repo has already been through a few rounds of "fix a flag that turned out to be duplicated/misnamed across files" — surfacing the design question early is cheaper than discovering it in review.

## Code style notes

- No comments that restate what the code does — comments should explain a non-obvious *why* (a workaround, an invariant, a constraint from the data). Grep any `generation/*.py` for examples of the house style.
- Don't add configuration options, abstractions, or error handling for cases that can't currently happen. Keep changes scoped to what's asked.
- Prefer updating an existing shared module (`image_builder.py`, the `filters.py`/`collector.py` split in `data_collection/`) over introducing a parallel implementation.
- CLI help text should be precise about defaults and about what external resources a flag needs (a specific dataset field, a pushed image, a particular env var) — several bugs found in this repo were CLI options whose help text described behavior the code didn't actually have.

## License

By contributing, you agree that your contributions to the pipeline code are licensed under this repo's [Apache 2.0 license](LICENSE). The packaged dataset itself (the released `instances.jsonl`) is licensed under [CDLA-Permissive-2.0](huggingface_release/LICENSE-DATA), separate from the code license. If you're proposing new dataset instances, be aware that each instance's underlying source code keeps its *own* repository's license (see [`huggingface_release/README.md`](huggingface_release/README.md#license)) — only propose repositories whose license is in the project's permissive-license allowlist.
