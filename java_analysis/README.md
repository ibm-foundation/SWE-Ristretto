# Java Analysis

Analyzes a single Java repository for:

- **Framework/platform tags** — build system, Java version, architecture style, and framework/library usage across categories like web, persistence, messaging, security, observability, testing, etc. (`analyzers/framework_detector.py`)
- **Design patterns** — dependency injection, builder, singleton, factory, observer, and other common patterns (`analyzers/pattern_detector.py`)
- **Size/complexity metrics** — module count, file/class/method/field counts, and McCabe cyclomatic complexity (`analyzers/complexity_analyzer_treesitter.py` or `analyzers/complexity_analyzer_cldk.py`)

The standalone entry point, `analyze_repo.py`, runs both framework detection and complexity analysis on one repository and writes a merged JSON + HTML report pair. See `example/OpenAPITools_openapi-diff.json` and `example/OpenAPITools_openapi-diff.html` for a sample of the expected output.

## Setup

Install dependencies:

```bash
pip install -r java_analysis/requirements.txt
```

`tqdm` is required. `tree-sitter` + `tree-sitter-java` are required for the default complexity backend (`treesitter`). `cldk` is only needed if you pass `--complexity-backend cldk` — it's commented out in `requirements.txt` since it pulls in its own Java/WALA-backed analysis engine; uncomment or `pip install cldk` separately if you want to use it.

If a selected complexity backend's package isn't installed, `analyze_repo.py` doesn't fail the whole run — it records a `complexity_error` in the output and still produces framework-detection results.

## Usage

Run as a module from the repository root (the package uses relative imports):

```bash
# Analyze a GitHub repo by name (git-clones it into a temp dir, analyzes, then cleans up)
python -m java_analysis.analyze_repo --repo OpenAPITools/openapi-diff

# Analyze a repo already checked out on disk
python -m java_analysis.analyze_repo --repo-path /path/to/openapi-diff --repo-name OpenAPITools/openapi-diff

# Use the cldk complexity backend instead of the tree-sitter default
python -m java_analysis.analyze_repo --repo OpenAPITools/openapi-diff --complexity-backend cldk

# Write the report pair to a specific directory
python -m java_analysis.analyze_repo --repo OpenAPITools/openapi-diff --output-dir reports/

# Keep the temporary clone around instead of deleting it after analysis
python -m java_analysis.analyze_repo --repo OpenAPITools/openapi-diff --keep-clone
```

### CLI options

| Flag | Description | Default |
| --- | --- | --- |
| `--repo OWNER/REPO` | Repository to git-clone and analyze | |
| `--repo-path PATH` | Path to an already checked-out repository | |
| `--repo-name OWNER/REPO` | Override the repo full name used in the output (derived from `--repo`, or the directory name for `--repo-path`) | derived |
| `--repo-url URL` | Override the repo URL used in the output | derived from `--repo`, empty for `--repo-path` |
| `--complexity-backend {treesitter,cldk}` | Complexity analysis backend | `treesitter` |
| `--output-dir DIR` | Directory to write the JSON/HTML report pair into | `.` |
| `--keep-clone` | Don't delete the temporary clone created for `--repo` | off (clone is deleted) |
| `--verbose` | Enable debug logging | off |

Exactly one of `--repo` or `--repo-path` is required. A path passed via `--repo-path` is never deleted.

## Output

Two files are written to `--output-dir`, named `<owner>_<repo>.json` and `<owner>_<repo>.html` (e.g. `OpenAPITools_openapi-diff.json` / `.html`):

- **JSON** — framework tags, detected patterns, dependencies, and a `complexity_treesitter` (or `complexity_cldk`) block with the size/complexity metrics; `complexity_error` instead if the backend failed. See `example/OpenAPITools_openapi-diff.json` for the full shape.
- **HTML** — a standalone styled report with one card per dimension (Platform, Architecture, Java Version, Build System, Framework/Toolkit), a detected-patterns table, and a Complexity card with the metrics from the JSON's complexity block. See `example/OpenAPITools_openapi-diff.html`.

## PR task classification (`label_pr.py`)

`label_pr.py` classifies each PR/instance in a SWE-Ristretto-style dataset into a task category (Bug fix, Feature addition, Refactoring, Testing, Security, Performance, Documentation) using an LLM, and writes the results to a JSONL file.

It accepts either a local `.jsonl` file in the `instances.jsonl` format (see `huggingface_release/data/instances.jsonl`) or a HuggingFace dataset name, and calls an OpenAI-compatible chat completions endpoint configured via a `.env` file.

### Setup

Create a `.env` file with the API credentials for your OpenAI-compatible endpoint:

```bash
BASE_URL=https://your-endpoint/v1
API_KEY=your-api-key
```

### Usage

Run as a module from the repository root:

```bash
# Classify all instances in a local instances.jsonl file
python -m java_analysis.label_pr --dataset-name huggingface_release/data/instances.jsonl --model gpt-4o-mini --env .env

# Classify a HuggingFace dataset instead of a local file
python -m java_analysis.label_pr --dataset-name org/dataset-name --model gpt-4o-mini --env .env

# Only classify a slice of the dataset (e.g. instances 100 through 199)
python -m java_analysis.label_pr --dataset-name huggingface_release/data/instances.jsonl --model gpt-4o-mini --env .env --start 100 --end 200

# Write to a custom output path
python -m java_analysis.label_pr --dataset-name huggingface_release/data/instances.jsonl --model gpt-4o-mini --env .env --output results/gpt-4o-mini.jsonl
```

### CLI options

| Flag | Description | Default |
| --- | --- | --- |
| `--dataset-name NAME` | Local `.jsonl` path (instances.jsonl format) or HuggingFace dataset name | required |
| `--model MODEL` | Model identifier passed to the chat completions API | required |
| `--env PATH` | Path to a `.env` file providing `BASE_URL` and `API_KEY` | required |
| `--start N` | Start index (inclusive) of instances to analyze | `0` |
| `--end N` | End index (exclusive) of instances to analyze | all instances |
| `--output PATH` | Path to the output JSONL file | `output.jsonl` |

### Output

One JSON object per line, one per analyzed instance:

```json
{"instance_id": "TheAlgorithms__Java-6333", "model_pr_tags": {"category": "Bug fix", "reasoning": "..."}, "model": "gpt-4o-mini"}
```

`model_pr_tags` is `null` if the API call or response parsing ultimately failed after retries (the run continues rather than aborting on a single bad row).

## Modules

- `analyze_repo.py` — standalone CLI: resolves the repo input (clone or local path), runs framework detection + complexity analysis, merges results, writes the JSON/HTML pair.
- `label_pr.py` — standalone CLI: classifies PRs/instances in an `instances.jsonl`-format dataset or HuggingFace dataset into task categories via an LLM, writes results to a JSONL file.
- `analyzers/framework_detector.py` — `analyze_repository()` orchestrates build-system detection and framework/pattern tagging.
- `analyzers/html_utility.py` — `generate_html_report()` renders the HTML report (including the complexity section `analyze_repo.py` populates).
- `analyzers/build_analyzer.py` — parses Maven `pom.xml` / Gradle `build.gradle[.kts]` for build system, Java version, and dependencies.
- `analyzers/pattern_detector.py` — detects design patterns and DI/AOP/reactive usage via regex over Java source.
- `analyzers/complexity_analyzer_treesitter.py` — default complexity backend; parses Java with tree-sitter for exact class/method/field counts and grammar-derived cyclomatic complexity.
- `analyzers/complexity_analyzer_cldk.py` — optional complexity backend using `cldk`'s Java/WALA-based analysis for the same metrics.
- `analyzers/config.py` — confidence weights and framework/task-type keyword taxonomies used by detection.
- `requirements.txt` — third-party dependencies (`tqdm`, `tree-sitter`, `tree-sitter-java`; `cldk` optional).
- `example/` — a sample JSON/HTML report pair showing the expected output format.
