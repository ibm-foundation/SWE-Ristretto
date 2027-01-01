# Data Collection (Stage 1)

Collects candidate Java repository PR/issue pairs from GitHub for building SWE-bench-style tasks. This is stage 1 of the pipeline: it discovers eligible repositories, then mines merged pull requests linked to closed issues, filtering down to pairs that look like real bug-fix tasks (test changes + non-test changes + a linked, well-described issue).

## Setup

Install dependencies:

```bash
pip install -r data_collection/requirements.txt
```

Create a `.env` file in the repo root with a GitHub token (needs public repo read access):

```
GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxx
# Optional: comma-separated tokens for rotation under rate limits
GITHUB_TOKENS=ghp_xxx,ghp_yyy
```

## Usage

Run as a module from the repository root (the package uses relative imports):

```bash
# Discover and store repositories by searching GitHub
python -m data_collection.collect_data --collect-repos --repos 100 --min-stars 100

# Collect a fixed list of repositories from a CSV instead of searching
python -m data_collection.collect_data --collect-repos --repos-csv data_collection/test_repos.csv

# Mine PRs/issues for repositories already collected
python -m data_collection.collect_data --collect-prs --year 2025

# Mine PRs/issues for a single repository
python -m data_collection.collect_data --collect-prs --repo-name owner/repo --year 2025

# Full pipeline: repositories + PRs in one run
python -m data_collection.collect_data --full-pipeline --repos 1000 --min-stars 100

# Discover new candidate repositories by topic, ranked by estimated PR yield
python -m data_collection.collect_data --scout-repos --topics spring-boot quarkus --min-stars 200
```

### CLI options

| Flag | Description | Default |
| --- | --- | --- |
| `--collect-repos` | Run repository discovery only | |
| `--collect-prs` | Run PR/issue mining only (repos must already be collected) | |
| `--full-pipeline` | Run both phases | |
| `--scout-repos` | Discovery-only pass: find new candidate repos by topic, ranked by estimated PR yield | |
| `--repos N` | Max number of repositories to collect (search mode) | unlimited |
| `--min-stars N` | Minimum star count for repository discovery/scouting | `100` |
| `--min-java-percentage N` | Minimum required percentage of Java code in a repository | `75` |
| `--repos-csv PATH` | Collect a fixed list of repos from a CSV instead of searching (see below) | |
| `--year Y` | Year to filter merged PRs / scout PR-yield estimate | `2026` |
| `--repo-name owner/repo` | Mine PRs for one specific repository instead of all stored repos | all repos |
| `--min-file-changes N` | Minimum number of changed files required for a PR to be kept | `1` |
| `--max-file-changes N` | Maximum number of changed files allowed for a PR to be kept | `15` |
| `--data PATH` | Output JSONL path | `data/stage1_collection.jsonl` |
| `--stats PATH` | Statistics JSON output path | `data/stage1_stats.json` |
| `--verbose` | Enable debug logging | off |

All of the above are plain CLI options with hardcoded defaults in `collect_data.py` — there is no longer a `config.py` setting to edit for these; pass the flag to override.

Scouting-only options (used with `--scout-repos`):

| Flag | Description | Default |
| --- | --- | --- |
| `--topics [T ...]` | GitHub topics to search | enterprise-Java set (spring-boot, quarkus, micronaut, ...) |
| `--max-per-topic N` | Max repositories to consider per topic | 100 |
| `--min-yield N` | Minimum estimated merged PRs to keep a candidate | 3 |
| `--top N` | Print at most N highest-yield candidates | 50 |
| `--exclude-csv PATH` | Additional CSV of repos to exclude (same format as `--repos-csv`) | |
| `--scout-json PATH` | Write scouted candidates as JSON | |

One of `--collect-repos`, `--collect-prs`, `--full-pipeline`, or `--scout-repos` is required.

### Collecting from a CSV of known repos

`--repos-csv` skips GitHub search and collects exactly the repositories listed in a CSV file, via `collector.collect_repositories_from_list`. Each row still goes through the same `filter_repository` checks (Java %, build system, license) as searched repos. The loader (`load_repo_names_from_csv`) accepts either:

- a `full_name` or `repo` column with `owner/repo` directly, or
- a `project` column using the seed-list convention `owner__repo` or `owner_repo` (split on the first underscore), e.g. see `test_repos.csv`:

```csv
project,status,java-version,build-system
TheAlgorithms_Java,success,11.0.26-sem,maven
dromara_liteflow,success,8.0.452-tem,maven
```

## Pipeline

1. **Repository discovery** (`collect_repositories` / `collect_repositories_from_list`) — either searches GitHub for Java repositories above a star threshold (`--min-stars`), or loads a fixed list from `--repos-csv`. Either way, each repo gets its language breakdown and build files fetched, then must pass `filter_repository`: at least `--min-java-percentage` Java, a Maven or Gradle build file, and a permissive license (MIT, Apache-2.0, BSD-2/3-Clause, ISC, 0BSD).
2. **PR/issue mining** (`collect_pull_requests_for_repo` / `collect_all_pull_requests`) — for each stored repository, searches merged PRs in the target year (`--year`), drops bot PRs (Dependabot, Renovate, etc.), inspects changed files, and extracts a linked issue number from the PR body (`Fixes #123`-style references). A PR/issue pair is kept only if:
   - the PR touches both test and non-test files,
   - the file count is within `--min-file-changes`–`--max-file-changes`,
   - the linked issue exists, is closed, and has a description of at least `MIN_ISSUE_DESCRIPTION_LENGTH` characters.
3. **Statistics** — `save_statistics` writes processed/accepted/rejected counts and rejection reasons to the stats JSON file after each run (or on `Ctrl+C`).

### Scouting new repositories (`--scout-repos`)

A separate, lightweight discovery pass for finding *new* candidate repositories before running the full pipeline on them. For each `--topics` entry it searches GitHub for permissive-licensed Java repos with that topic, excludes anything already in the stage 1 data file, already validated in `huggingface_release/data/instances.jsonl`, or listed in `--exclude-csv`, then estimates each remaining candidate's merged-PR yield for `--year` using a cheap `/search/issues` count (no PRs are fetched or validated). Candidates are ranked by yield and printed as a table (optionally written to `--scout-json`).

This does not write to the stage 1 data file — it only prints/writes a candidate list for review. Feed promising candidates into `--collect-repos --repos-csv` (after saving them as a CSV) to actually collect them.

## Modules

- `config.py` — GitHub token(s), permissive license list, build file names, bot authors, test file/directory patterns, rate limiting, and `MIN_ISSUE_DESCRIPTION_LENGTH`; loaded from `.env` via `python-dotenv`. Per-run tunables (star/Java thresholds, year, file-change bounds, output paths) are CLI flags on `collect_data.py`, not config settings — see the CLI options table above.
- `github_client.py` — `GitHubClient` wraps PyGithub with rate-limit checking, token rotation, and retries.
- `filters.py` — pure filtering/validation logic for repositories, PRs, and issues (no network calls), plus test-file detection and issue-reference extraction.
- `collector.py` — `DataCollector` orchestrates discovery + mining, tracks run statistics, and writes to the data store.
- `database.py` — `Database`: JSONL-backed storage for collected records (see below).
- `collect_data.py` — CLI entry point with `rich`-formatted progress output; also hosts the CSV-loading and repo-scouting helpers used by `--repos-csv` and `--scout-repos`.
- `requirements.txt` — pinned third-party dependencies (`PyGithub`, `rich`, `tqdm`, `python-dotenv`, `requests`).

## Output format

Collected data is stored as JSON Lines at `--data` (default `data/stage1_collection.jsonl`). Each line is one record, tagged by `"type"`:

```jsonl
{"type": "repository", "id": 1, "full_name": "owner/repo", "owner": "owner", "name": "repo", "stars": 1234, "language_stats": {...}, "license": "mit", "has_maven": true, "has_gradle": false, "created_at": "...", "updated_at": "..."}
{"type": "pull_request", "id": 20, "repo_id": 1, "number": 42, "title": "...", "body": "...", "author": "...", "merged_at": "...", "files_changed": 2, "additions": 10, "deletions": 3, "linked_issue_number": 41, "has_test_changes": true, "has_non_test_changes": true}
{"type": "issue", "id": 10, "repo_id": 1, "number": 41, "title": "...", "body": "...", "created_at": "...", "closed_at": "...", "labels": ["bug"], "state": "closed"}
{"type": "file_change", "pr_id": 20, "filename": "Foo.java", "status": "modified", "is_test": false, "additions": 8, "deletions": 2}
```

`Database` rewrites this file on every insert and reloads existing records on startup, so re-running the pipeline against the same `--data` path resumes/updates in place rather than duplicating records (matching the old `INSERT OR REPLACE` behavior).

Run statistics (separate from the data file) are written to `--stats` (default `data/stage1_stats.json`) and include both this run's counters (`collection_stats`) and cumulative totals over the data file (`database_stats`).
