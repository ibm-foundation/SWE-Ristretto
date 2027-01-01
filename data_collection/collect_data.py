#!/usr/bin/env python3
"""
Main script for Stage 1 data collection.

Usage:
    python -m data_collection.collect_data --collect-repos --repos 100 --min-stars 100
    python -m data_collection.collect_data --collect-repos --repos-csv seed_repos.csv
    python -m data_collection.collect_data --collect-prs --year 2026
    python -m data_collection.collect_data --full-pipeline --repos 1000
    python -m data_collection.collect_data --scout-repos --topics spring-boot quarkus
"""

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

import requests

from data_collection.collector import DataCollector
from data_collection.config import (
    GITHUB_TOKEN,
    GITHUB_TOKENS,
    PERMISSIVE_LICENSES,
)

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich import print as rprint

console = Console()

DEFAULT_SCOUT_TOPICS = [
    "spring-boot", "spring-framework", "quarkus", "micronaut",
    "jakarta-ee", "hibernate", "helidon", "dropwizard", "vertx",
    "openliberty", "vaadin",
]

# Defaults for options previously hardcoded in config.py
DEFAULT_MIN_STARS = 100
DEFAULT_MIN_JAVA_PERCENTAGE = 75
DEFAULT_TARGET_YEAR = 2026
DEFAULT_MIN_FILE_CHANGES = 1
DEFAULT_MAX_FILE_CHANGES = 15
DEFAULT_DATA_PATH = "data/stage1_collection.jsonl"
DEFAULT_STATS_FILE = "data/stage1_stats.json"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_repo_names_from_csv(csv_path: str) -> list:
    """
    Load a fixed list of 'owner/repo' names from a CSV file.

    Accepts a 'full_name' or 'repo' column using 'owner/repo' directly, or a
    'project' column using the seed-list convention: 'owner__repo' (double
    underscore) or 'owner_repo' (single underscore), split on the first
    occurrence -- same convention used by scout_new_repos_2026.py.
    """
    repo_names = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            value = row.get("full_name") or row.get("repo") or row.get("project")
            if not value:
                continue
            value = value.strip()
            if not value:
                continue
            if "/" not in value:
                if "__" in value:
                    value = value.replace("__", "/", 1)
                elif "_" in value:
                    value = value.replace("_", "/", 1)
            repo_names.append(value)
    return repo_names


def _scout_github_token() -> str:
    """Get a GitHub token for the raw /search requests used by repo scouting."""
    if GITHUB_TOKEN:
        return GITHUB_TOKEN
    if GITHUB_TOKENS:
        return GITHUB_TOKENS[0]
    raise ValueError("No GitHub tokens provided. Set GITHUB_TOKEN in .env file.")


def _scout_gh_get(url: str, token: str) -> requests.Response:
    """GET a GitHub API URL with auth, raising on HTTP errors."""
    resp = requests.get(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp


DATASET_JSONL = Path(__file__).resolve().parent.parent / "huggingface_release" / "data" / "instances.jsonl"


def load_excluded_repos(data_path: str, exclude_csv: str = None) -> set:
    """
    Repos to skip during scouting, all lower-cased 'owner/repo':
      - repos already in the stage 1 JSONL data file
      - repos already validated in the released dataset (huggingface_release)
      - repos in an optional exclude CSV (same format as --repos-csv)
    """
    excluded = set()

    if Path(data_path).exists():
        with open(data_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if record.get("type") == "repository" and record.get("full_name"):
                    excluded.add(record["full_name"].lower())

    if DATASET_JSONL.exists():
        with open(DATASET_JSONL) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    excluded.add(json.loads(line)["repo"].lower())
                except (json.JSONDecodeError, KeyError):
                    pass

    if exclude_csv:
        for repo_name in load_repo_names_from_csv(exclude_csv):
            excluded.add(repo_name.lower())

    return excluded


def scout_search_repos(topic: str, min_stars: int, token: str, max_results: int = 100) -> list:
    """
    Search GitHub for permissive-licensed Java repositories tagged with the
    given topic, sorted by stars descending.
    """
    query = (
        f"topic:{topic} language:java stars:>={min_stars} archived:false "
        f"pushed:>2025-01-01"
    )
    results = []
    for page in range(1, 1 + (max_results + 99) // 100):
        url = (
            f"https://api.github.com/search/repositories?q={query}"
            f"&sort=stars&order=desc&per_page=100&page={page}"
        )
        try:
            data = _scout_gh_get(url, token).json()
        except requests.HTTPError as e:
            logger.warning(f"[{topic}] search error: {e}")
            return results

        for repo in data.get("items", []):
            license_key = ((repo.get("license") or {}).get("key") or "").lower()
            if license_key in PERMISSIVE_LICENSES:
                results.append({
                    "full_name": repo["full_name"],
                    "stars": repo["stargazers_count"],
                    "license": license_key,
                    "topic": topic,
                    "default_branch": repo.get("default_branch", "main"),
                    "pushed_at": repo.get("pushed_at"),
                })

        if len(data.get("items", [])) < 100:
            break
        time.sleep(0.5)  # /search is heavily rate-limited

    return results


def scout_estimate_pr_yield(repo: str, year: int, token: str) -> int:
    """
    Estimate how many merged PRs in `repo` during `year` mention a closing
    keyword, using the /search/issues `total_count` as a cheap yield signal.
    This does not fetch or validate the PRs themselves.
    """
    query = (
        f"repo:{repo} is:pr is:merged merged:{year}-01-01..{year}-12-31 "
        f"(fixes OR fix OR closes OR close OR resolves OR resolve) in:body"
    )
    url = f"https://api.github.com/search/issues?q={query}&per_page=1"
    try:
        return _scout_gh_get(url, token).json().get("total_count", 0)
    except requests.HTTPError:
        return 0


def scout_new_repos(
    topics: list,
    min_stars: int,
    max_per_topic: int,
    min_yield: int,
    top: int,
    year: int,
    excluded: set,
) -> list:
    """
    Discover candidate Java repositories across `topics`, excluding any repo
    already in `excluded`, and rank by estimated merged-PR yield for `year`.

    This is a discovery pass only: no enrichment, no validation. The output
    is candidates to review before running --collect-repos-csv / --collect-prs
    against them.
    """
    token = _scout_github_token()

    candidates = {}  # full_name (lower) -> dict, deduped across topics
    for topic in topics:
        console.print(f"[cyan]== topic: {topic} ==[/cyan]")
        repos = scout_search_repos(topic, min_stars, token, max_per_topic)
        new = [
            r for r in repos
            if r["full_name"].lower() not in excluded
            and r["full_name"].lower() not in candidates
        ]
        console.print(f"  found {len(repos)} permissive repos, {len(new)} new (post-exclusion)")
        for r in new:
            candidates[r["full_name"].lower()] = r
        time.sleep(1.0)

    if not candidates:
        return []

    console.print(f"\n[cyan]Estimating {year} PR yield for {len(candidates)} candidate repo(s)...[/cyan]")
    ranked = []
    for i, r in enumerate(candidates.values(), 1):
        n = scout_estimate_pr_yield(r["full_name"], year, token)
        r["pr_yield"] = n
        if n >= min_yield:
            ranked.append(r)
        if i % 10 == 0:
            console.print(f"  {i}/{len(candidates)} repos checked")
        time.sleep(0.6)  # /search/issues rate limit is 30 req/min

    ranked.sort(key=lambda r: (-r["pr_yield"], -r["stars"]))
    return ranked[:top]


def main():
    parser = argparse.ArgumentParser(
        description="Collect Java repository PR/issue pairs for SWE-bench"
    )
    
    # Collection mode
    parser.add_argument(
        "--collect-repos",
        action="store_true",
        help="Collect repositories only"
    )
    parser.add_argument(
        "--collect-prs",
        action="store_true",
        help="Collect PRs for existing repositories"
    )
    parser.add_argument(
        "--full-pipeline",
        action="store_true",
        help="Run full pipeline (repos + PRs)"
    )
    parser.add_argument(
        "--scout-repos",
        action="store_true",
        help=(
            "Discover new candidate repositories by GitHub topic, ranked by "
            "estimated merged-PR yield. Discovery only -- prints/writes "
            "candidates, does not collect them."
        )
    )

    # Repository collection options
    parser.add_argument(
        "--repos",
        type=int,
        help="Maximum number of repositories to collect"
    )
    parser.add_argument(
        "--min-stars",
        type=int,
        default=DEFAULT_MIN_STARS,
        help=f"Minimum star count (default: {DEFAULT_MIN_STARS})"
    )
    parser.add_argument(
        "--min-java-percentage",
        type=float,
        default=DEFAULT_MIN_JAVA_PERCENTAGE,
        help=f"Minimum required percentage of Java code (default: {DEFAULT_MIN_JAVA_PERCENTAGE})"
    )
    parser.add_argument(
        "--repos-csv",
        type=str,
        help=(
            "Collect a fixed list of repositories from a CSV file instead of "
            "searching GitHub. Accepts a 'full_name'/'repo' column (owner/repo) "
            "or a 'project' column (owner__repo or owner_repo)."
        )
    )

    # Repository scouting options (--scout-repos)
    parser.add_argument(
        "--topics",
        type=str,
        nargs="*",
        default=DEFAULT_SCOUT_TOPICS,
        help="GitHub topics to search when scouting (default: enterprise-Java set)"
    )
    parser.add_argument(
        "--max-per-topic",
        type=int,
        default=100,
        help="Max repositories to consider per topic when scouting (default: 100)"
    )
    parser.add_argument(
        "--min-yield",
        type=int,
        default=3,
        help="Minimum estimated merged PRs to keep a scouted candidate (default: 3)"
    )
    parser.add_argument(
        "--top",
        type=int,
        default=50,
        help="Print at most N highest-yield scouted candidates (default: 50)"
    )
    parser.add_argument(
        "--exclude-csv",
        type=str,
        help="Additional CSV of repos to exclude when scouting (same format as --repos-csv)"
    )
    parser.add_argument(
        "--scout-json",
        type=str,
        help="Write scouted candidates as JSON to this path"
    )

    # PR collection options
    parser.add_argument(
        "--year",
        type=int,
        default=DEFAULT_TARGET_YEAR,
        help=f"Year to filter PRs (default: {DEFAULT_TARGET_YEAR})"
    )
    parser.add_argument(
        "--repo-name",
        type=str,
        help="Collect PRs for specific repository (owner/repo)"
    )
    parser.add_argument(
        "--min-file-changes",
        type=int,
        default=DEFAULT_MIN_FILE_CHANGES,
        help=f"Minimum number of changed files required for a PR (default: {DEFAULT_MIN_FILE_CHANGES})"
    )
    parser.add_argument(
        "--max-file-changes",
        type=int,
        default=DEFAULT_MAX_FILE_CHANGES,
        help=f"Maximum number of changed files allowed for a PR (default: {DEFAULT_MAX_FILE_CHANGES})"
    )

    # Output data options
    parser.add_argument(
        "--data",
        type=str,
        default=DEFAULT_DATA_PATH,
        help=f"Output JSONL path (default: {DEFAULT_DATA_PATH})"
    )

    # Output options
    parser.add_argument(
        "--stats",
        type=str,
        default=DEFAULT_STATS_FILE,
        help=f"Statistics output file (default: {DEFAULT_STATS_FILE})"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Validate arguments
    if not any([args.collect_repos, args.collect_prs, args.full_pipeline, args.scout_repos]):
        parser.error(
            "Must specify one of: --collect-repos, --collect-prs, "
            "--full-pipeline, --scout-repos"
        )

    # Print welcome banner
    console.print(Panel.fit(
        "[bold cyan]Multi-SWE-Rebench Stage 1[/bold cyan]\n"
        "[yellow]Java Repository Data Collection[/yellow]",
        border_style="cyan"
    ))

    # Scouting is a standalone discovery pass -- it doesn't collect into
    # the data file, so it runs independently of DataCollector.
    if args.scout_repos:
        console.print(Panel(
            "[bold white]Repository Scouting[/bold white]\n"
            f"[cyan]Topics:[/cyan] {', '.join(args.topics)}\n"
            f"[cyan]Min Stars:[/cyan] {args.min_stars}\n"
            f"[cyan]Year:[/cyan] {args.year}",
            title="🔭 Scout",
            border_style="blue"
        ))

        excluded = load_excluded_repos(args.data, args.exclude_csv)
        console.print(f"Excluding {len(excluded)} known repo(s)")

        candidates = scout_new_repos(
            topics=args.topics,
            min_stars=args.min_stars,
            max_per_topic=args.max_per_topic,
            min_yield=args.min_yield,
            top=args.top,
            year=args.year,
            excluded=excluded,
        )

        if not candidates:
            console.print(
                "[yellow]No new candidate repos found; relax --min-stars, "
                "--min-yield, or expand --topics[/yellow]"
            )
            return

        table = Table(title=f"{len(candidates)} Candidate Repositories", show_header=True, header_style="bold cyan")
        table.add_column("Repository", style="cyan")
        table.add_column("Stars", justify="right", style="green")
        table.add_column(f"{args.year} PR Yield", justify="right", style="green")
        table.add_column("Topic / License", style="white")
        for r in candidates:
            table.add_row(
                r["full_name"], f"{r['stars']:,}", str(r["pr_yield"]),
                f"{r['topic']} / {r['license']}"
            )
        console.print(table)

        if args.scout_json:
            Path(args.scout_json).write_text(json.dumps(candidates, indent=2))
            console.print(f"\n[green]Wrote {args.scout_json}[/green]")

        console.print(
            "\n[dim]Next step: feed candidates as a CSV to --repos-csv to "
            "collect them, or via --repo-name to mine PRs for one at a time.[/dim]"
        )
        return

    # Initialize collector
    console.print("\n[bold green]→[/bold green] Initializing data collector...")
    collector = DataCollector(data_path=args.data)
    
    try:
        # Collect repositories
        if args.collect_repos or args.full_pipeline:
            if args.repos_csv:
                repo_names = load_repo_names_from_csv(args.repos_csv)
                console.print(Panel(
                    "[bold white]PHASE 1: Repository Collection (from CSV)[/bold white]\n"
                    f"[cyan]Source:[/cyan] {args.repos_csv}\n"
                    f"[cyan]Repositories:[/cyan] {len(repo_names)}",
                    title="🔍 Discovery",
                    border_style="blue"
                ))

                collector.collect_repositories_from_list(
                    repo_names,
                    min_java_percentage=args.min_java_percentage
                )
            else:
                console.print(Panel(
                    "[bold white]PHASE 1: Repository Collection[/bold white]\n"
                    f"[cyan]Target:[/cyan] {args.repos or 'unlimited'} repositories\n"
                    f"[cyan]Min Stars:[/cyan] {args.min_stars}",
                    title="🔍 Discovery",
                    border_style="blue"
                ))

                collector.collect_repositories(
                    max_repos=args.repos,
                    min_stars=args.min_stars,
                    min_java_percentage=args.min_java_percentage
                )

        # Collect PRs
        if args.collect_prs or args.full_pipeline:
            console.print(Panel(
                "[bold white]PHASE 2: Pull Request Collection[/bold white]\n"
                f"[cyan]Year:[/cyan] {args.year}\n"
                f"[cyan]Repository:[/cyan] {args.repo_name or 'all'}",
                title="📝 PR Collection",
                border_style="blue"
            ))

            if args.repo_name:
                # Collect for specific repository
                collector.collect_pull_requests_for_repo(
                    args.repo_name,
                    year=args.year,
                    min_file_changes=args.min_file_changes,
                    max_file_changes=args.max_file_changes
                )
            else:
                # Collect for all repositories
                collector.collect_all_pull_requests(
                    year=args.year,
                    min_file_changes=args.min_file_changes,
                    max_file_changes=args.max_file_changes
                )
        
        # Save statistics
        console.print("\n[bold green]→[/bold green] Saving statistics...")
        collector.save_statistics(args.stats)
        
        # Print summary with rich formatting
        print_rich_summary(collector)
        
        console.print(Panel(
            "[bold green]✓ Data collection complete![/bold green]\n"
            f"[cyan]Data file:[/cyan] {args.data}\n"
            f"[cyan]Statistics:[/cyan] {args.stats}",
            title="✅ Success",
            border_style="green"
        ))
        
    except KeyboardInterrupt:
        console.print("\n[bold yellow]⚠ Collection interrupted by user[/bold yellow]")
        collector.save_statistics(args.stats)
        print_rich_summary(collector)
    except Exception as e:
        console.print(f"\n[bold red]✗ Error during collection:[/bold red] {e}")
        logger.error(f"Error during collection: {e}", exc_info=True)
        sys.exit(1)
    finally:
        collector.close()


def print_rich_summary(collector: DataCollector):
    """Print collection summary with rich formatting."""
    stats = collector.stats
    db_stats = collector.db.get_statistics()
    
    # Create summary table
    table = Table(title="Collection Summary", show_header=True, header_style="bold cyan")
    table.add_column("Category", style="cyan", width=25)
    table.add_column("Metric", style="white", width=20)
    table.add_column("Value", justify="right", style="green", width=15)
    
    # Repository stats
    table.add_row(
        "📊 Repositories",
        "Processed",
        f"{stats['repositories_processed']:,}"
    )
    table.add_row(
        "",
        "Accepted",
        f"[green]{stats['repositories_accepted']:,}[/green]"
    )
    table.add_row(
        "",
        "Rejected",
        f"[red]{stats['repositories_rejected']:,}[/red]"
    )
    
    # PR stats
    table.add_row(
        "📝 Pull Requests",
        "Processed",
        f"{stats['pull_requests_processed']:,}"
    )
    table.add_row(
        "",
        "Accepted",
        f"[green]{stats['pull_requests_accepted']:,}[/green]"
    )
    table.add_row(
        "",
        "Rejected",
        f"[red]{stats['pull_requests_rejected']:,}[/red]"
    )
    
    # Issue stats
    table.add_row(
        "🐛 Issues",
        "Processed",
        f"{stats['issues_processed']:,}"
    )
    table.add_row(
        "",
        "Accepted",
        f"[green]{stats['issues_accepted']:,}[/green]"
    )
    
    # Valid pairs
    table.add_row(
        "✅ Valid Pairs",
        "PR-Issue Pairs",
        f"[bold green]{stats['valid_pr_issue_pairs']:,}[/bold green]"
    )
    
    console.print("\n")
    console.print(table)
    
    # Top rejection reasons
    if stats['rejection_reasons']:
        console.print("\n[bold cyan]Top Rejection Reasons:[/bold cyan]")
        sorted_reasons = sorted(
            stats['rejection_reasons'].items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        reasons_table = Table(show_header=False, box=None)
        reasons_table.add_column("Reason", style="yellow")
        reasons_table.add_column("Count", justify="right", style="red")
        
        for reason, count in sorted_reasons[:10]:
            reasons_table.add_row(f"  • {reason}", f"{count:,}")
        
        console.print(reasons_table)
    
    # Database stats
    console.print(f"\n[bold cyan]Database Statistics:[/bold cyan]")
    console.print(f"  • Total repositories: [green]{db_stats['total_repositories']:,}[/green]")
    console.print(f"  • Maven repositories: [green]{db_stats['maven_repositories']:,}[/green]")
    console.print(f"  • Gradle repositories: [green]{db_stats['gradle_repositories']:,}[/green]")
    console.print(f"  • Valid PR-issue pairs: [bold green]{db_stats['valid_pr_issue_pairs']:,}[/bold green]")


if __name__ == "__main__":
    main()
