# Visualization

A local web UI for browsing the SWE-Ristretto `instances.jsonl` dataset — a quick way to look at individual tasks (problem statement, PR description, patch, test patch, FAIL_TO_PASS/PASS_TO_PASS) without writing a script.

## Setup

No dependencies — `view_dataset.py` only uses the Python standard library (`http.server`). Nothing to `pip install`.

## Usage

Run as a plain script from the **repository root** (its `--dataset` default is resolved relative to the current working directory, not the script's own location, so either run it from the repo root or always pass `--dataset` explicitly):

```bash
# Quick look using the small bundled sample (5 instances, no download needed)
python visualization/view_dataset.py --dataset example/data/instances_example.jsonl

# Browse the full released dataset
python visualization/view_dataset.py --dataset huggingface_release/data/instances.jsonl

# Custom port, don't auto-open a browser tab
python visualization/view_dataset.py --dataset huggingface_release/data/instances.jsonl --port 8080 --no-browser
```

Then open the printed URL (defaults to `http://127.0.0.1:8000/`) if it didn't open automatically.

### CLI options

| Flag | Description | Default |
| --- | --- | --- |
| `--dataset PATH` | Path to an `instances.jsonl`-format file | `huggingface_release/data/instances.jsonl` (resolved relative to the cwd) |
| `--port N` | Port to serve on | `8000` |
| `--no-browser` | Don't automatically open a browser tab | off (opens one) |

## What it shows

- **List pane** — every instance with its merge year, repo, PR title, and LLM-assigned task-category tags (`metadata.llm_pr_categories`). Filterable by free-text search, by year, and by category, with pagination (50 rows/page).
- **Detail pane** — clicking a row shows:
  - Overview (Java version, build tool, license, dates, stars, modified-file/line counts)
  - **Problem Statement** and **PR Description**, each in a distinctly color-coded box (orange for Problem Statement, teal for PR Description) so the two are never confused
  - The gold `patch` and `test_patch` diffs
  - `FAIL_TO_PASS` / `PASS_TO_PASS` test-method lists
  - `install_config`
  - A collapsible **Raw JSON** section with the complete record, for anything not surfaced above

## How it works

The script loads the whole dataset into memory once at startup, then serves a small single-page app over a local HTTP server: `/api/instances` returns a paginated, filtered summary list, and `/api/instance?id=...` returns one instance's full record. No database, no build step — just `python visualization/view_dataset.py`.
