"""
Standalone CLI: analyze a single Java repository for framework/platform tags
and size/complexity metrics, producing a JSON + HTML report pair.

Takes either a repo name (clones it with git) or a path to an already
checked-out repository, runs framework detection (analyzers/framework_detector.py) and
a complexity analysis backend (tree-sitter by default, cldk optional), merges
both into one result dict, and writes ``<owner>_<repo>.json`` /
``<owner>_<repo>.html`` to the output directory.

Usage:
    python -m java_analysis.analyze_repo --repo OpenAPITools/openapi-diff
    python -m java_analysis.analyze_repo --repo-path /path/to/checkout --repo-name OpenAPITools/openapi-diff
    python -m java_analysis.analyze_repo --repo OpenAPITools/openapi-diff --complexity-backend cldk
"""
import argparse
import json
import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional, Tuple

from .analyzers.framework_detector import RepoInfo, analyze_repository
from .analyzers.html_utility import generate_html_report

logger = logging.getLogger(__name__)


def _clone_repo(repo_name: str, dest: Path) -> None:
    url = f"https://github.com/{repo_name}"
    logger.info(f"Cloning {url} into {dest}")
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", url, str(dest)],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"git clone failed for {url}: {e.stderr.strip()}") from e


def _resolve_input(args) -> Tuple[Path, str, str, bool]:
    """
    Returns (repo_path, repo_full_name, repo_url, is_temp_clone).
    """
    if args.repo:
        owner_repo = args.repo_name or args.repo
        repo_url = args.repo_url or f"https://github.com/{args.repo}"
        clone_dir = Path(tempfile.mkdtemp(prefix="java_analysis_"))
        _clone_repo(args.repo, clone_dir)
        return clone_dir, owner_repo, repo_url, True

    repo_path = Path(args.repo_path)
    if not repo_path.exists():
        raise FileNotFoundError(f"--repo-path not found: {repo_path}")

    owner_repo = args.repo_name or repo_path.name
    repo_url = args.repo_url or ""
    return repo_path, owner_repo, repo_url, False


def _run_complexity_analysis(repo_path: Path, backend: str, results: dict) -> None:
    try:
        if backend == "treesitter":
            from .analyzers.complexity_analyzer_treesitter import (
                analyze_repository_complexity_treesitter,
            )
            results["complexity_treesitter"] = analyze_repository_complexity_treesitter(str(repo_path))
        else:
            from .analyzers.complexity_analyzer_cldk import (
                analyze_repository_complexity_cldk,
            )
            results["complexity_cldk"] = analyze_repository_complexity_cldk(str(repo_path))
    except (RuntimeError, FileNotFoundError) as e:
        logger.warning(f"Complexity analysis ({backend}) failed: {e}")
        results["complexity_error"] = str(e)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze a Java repository for framework tags and complexity metrics."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", metavar="OWNER/REPO",
                        help="Repository to git-clone and analyze, e.g. OpenAPITools/openapi-diff")
    source.add_argument("--repo-path", metavar="PATH",
                        help="Path to an already checked-out repository")

    parser.add_argument("--repo-name", metavar="OWNER/REPO", default=None,
                        help="Override the repo full name used in output (required-ish for --repo-path)")
    parser.add_argument("--repo-url", metavar="URL", default=None,
                        help="Override the repo URL used in output")
    parser.add_argument("--complexity-backend", choices=["treesitter", "cldk"], default="treesitter",
                        help="Complexity analysis backend to use (default: treesitter)")
    parser.add_argument("--output-dir", default=".",
                        help="Directory to write the JSON/HTML report pair into (default: current dir)")
    parser.add_argument("--keep-clone", action="store_true",
                        help="Do not delete the temporary clone created for --repo")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")

    return parser


def main() -> int:
    args = _build_arg_parser().parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    try:
        repo_path, repo_full_name, repo_url, is_temp_clone = _resolve_input(args)
    except (RuntimeError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    try:
        owner, _, name = repo_full_name.partition("/")
        if not name:
            owner, name = "local", owner

        repo_info = RepoInfo(
            repo_name=repo_full_name,
            repo_url=repo_url,
            language="Java",
            instance_id=0,
        )

        results = analyze_repository(str(repo_path), repo_info)
        _run_complexity_analysis(repo_path, args.complexity_backend, results)

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        base_name = f"{owner}_{name}"
        json_path = output_dir / f"{base_name}.json"
        html_path = output_dir / f"{base_name}.html"

        results["html_report"] = html_path.name

        generate_html_report(results, output_path=str(html_path))
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        print(f"Status: {results.get('status', 'unknown')}")
        print(f"JSON report: {json_path}")
        print(f"HTML report: {html_path}")

        return 0 if results.get("status") == "success" else 1
    finally:
        if is_temp_clone and not args.keep_clone:
            shutil.rmtree(repo_path, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
