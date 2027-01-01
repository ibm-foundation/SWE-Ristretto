"""
Main data collection pipeline for Stage 1.
"""

import logging
import json
from typing import Dict, Any, Optional
from datetime import datetime
from tqdm import tqdm

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeRemainingColumn
from rich.live import Live
from rich.table import Table

from .github_client import GitHubClient
from .database import Database
from .filters import (
    filter_repository,
    filter_pull_request,
    filter_issue,
    analyze_file_changes,
    validate_pr_issue_pair,
    is_bot_pr,
)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
console = Console()


class DataCollector:
    """Main data collection pipeline."""

    def __init__(self, data_path: str):
        """Initialize collector with data store and GitHub client."""
        self.db = Database(data_path)
        self.client = GitHubClient()
        self.stats = {
            "repositories_processed": 0,
            "repositories_accepted": 0,
            "repositories_rejected": 0,
            "pull_requests_processed": 0,
            "pull_requests_accepted": 0,
            "pull_requests_rejected": 0,
            "issues_processed": 0,
            "issues_accepted": 0,
            "valid_pr_issue_pairs": 0,
            "rejection_reasons": {},
        }
    
    def _update_rejection_stats(self, reasons: list):
        """Update rejection reason statistics."""
        for reason in reasons:
            self.stats["rejection_reasons"][reason] = \
                self.stats["rejection_reasons"].get(reason, 0) + 1
    
    def collect_repositories(
        self,
        min_stars: int,
        min_java_percentage: float,
        max_repos: Optional[int] = None
    ):
        """
        Collect Java repositories meeting criteria.

        Args:
            min_stars: Minimum star count
            min_java_percentage: Minimum required percentage of Java code
            max_repos: Maximum number of repositories to collect
        """
        logger.info(f"Starting repository collection (min_stars={min_stars})")

        repos_iterator = self.client.search_java_repositories(
            min_stars=min_stars,
            max_results=max_repos
        )

        for repo in tqdm(repos_iterator, desc="Collecting repositories"):
            self.stats["repositories_processed"] += 1

            try:
                # Get language statistics
                language_stats = self.client.get_language_stats(repo)

                # Check build files
                build_info = self.client.check_build_files(repo)

                # Filter repository
                filter_result = filter_repository(repo, language_stats, build_info, min_java_percentage)
                
                if not filter_result["passes"]:
                    self.stats["repositories_rejected"] += 1
                    self._update_rejection_stats(filter_result["reasons"])
                    logger.debug(f"Rejected {repo.full_name}: {filter_result['reasons']}")
                    continue
                
                # Store repository
                repo_data = {
                    "id": repo.id,
                    "full_name": repo.full_name,
                    "owner": repo.owner.login,
                    "name": repo.name,
                    "stars": repo.stargazers_count,
                    "language_stats": language_stats,
                    "license": filter_result["license"],
                    "has_maven": build_info.get("has_maven", False),
                    "has_gradle": build_info.get("has_gradle", False),
                    "created_at": repo.created_at.isoformat() if repo.created_at else None,
                    "updated_at": repo.updated_at.isoformat() if repo.updated_at else None,
                }
                
                self.db.insert_repository(repo_data)
                self.stats["repositories_accepted"] += 1
                
                logger.info(
                    f"Accepted {repo.full_name} "
                    f"({filter_result['java_percentage']:.1f}% Java, "
                    f"{repo.stargazers_count} stars)"
                )
                
            except Exception as e:
                logger.error(f"Error processing repository {repo.full_name}: {e}")
                continue
        
        logger.info(
            f"Repository collection complete: "
            f"{self.stats['repositories_accepted']} accepted, "
            f"{self.stats['repositories_rejected']} rejected"
        )
    
    def collect_repositories_from_list(self, repo_names: list, min_java_percentage: float):
        """
        Collect specific repositories from a list of names.

        Args:
            repo_names: List of repository names in 'owner/repo' format
            min_java_percentage: Minimum required percentage of Java code
        """
        logger.info(f"Starting collection for {len(repo_names)} specified repositories")

        for repo_name in tqdm(repo_names, desc="Collecting repositories"):
            self.stats["repositories_processed"] += 1

            try:
                # Get repository from GitHub
                repo = self.client.current_client.get_repo(repo_name)

                # Get language statistics
                language_stats = self.client.get_language_stats(repo)

                # Check build files
                build_info = self.client.check_build_files(repo)

                # Filter repository
                filter_result = filter_repository(repo, language_stats, build_info, min_java_percentage)
                
                if not filter_result["passes"]:
                    self.stats["repositories_rejected"] += 1
                    self._update_rejection_stats(filter_result["reasons"])
                    logger.debug(f"Rejected {repo.full_name}: {filter_result['reasons']}")
                    continue
                
                # Store repository
                repo_data = {
                    "id": repo.id,
                    "full_name": repo.full_name,
                    "owner": repo.owner.login,
                    "name": repo.name,
                    "stars": repo.stargazers_count,
                    "language_stats": language_stats,
                    "license": filter_result["license"],
                    "has_maven": build_info.get("has_maven", False),
                    "has_gradle": build_info.get("has_gradle", False),
                    "created_at": repo.created_at.isoformat() if repo.created_at else None,
                    "updated_at": repo.updated_at.isoformat() if repo.updated_at else None,
                }
                
                self.db.insert_repository(repo_data)
                self.stats["repositories_accepted"] += 1
                
                logger.info(
                    f"Accepted {repo.full_name} "
                    f"({filter_result['java_percentage']:.1f}% Java, "
                    f"{repo.stargazers_count} stars)"
                )
                
            except Exception as e:
                logger.error(f"Error processing repository {repo_name}: {e}")
                self.stats["repositories_rejected"] += 1
                continue
        
        logger.info(
            f"Repository collection complete: "
            f"{self.stats['repositories_accepted']} accepted, "
            f"{self.stats['repositories_rejected']} rejected"
        )
    
    def collect_pull_requests_for_repo(
        self,
        repo_full_name: str,
        year: int,
        min_file_changes: int,
        max_file_changes: int
    ) -> int:
        """
        Collect pull requests for a specific repository.

        Args:
            repo_full_name: Repository full name (owner/repo)
            year: Year to filter PRs
            min_file_changes: Minimum number of changed files required
            max_file_changes: Maximum number of changed files allowed

        Returns:
            Number of valid PR-issue pairs collected
        """
        logger.info(f"Collecting PRs for {repo_full_name} (year={year})")
        
        # Get repository from database
        repo_data = self.db.get_repository_by_name(repo_full_name)
        if not repo_data:
            logger.error(f"Repository {repo_full_name} not found in database")
            return 0
        
        # Get repository from GitHub
        repo = self.client.get_repository(repo_full_name)
        
        valid_pairs = 0
        
        # Get merged PRs from target year
        prs = self.client.get_merged_pull_requests(repo, year)

        # print(f'FOUND {len(prs)} PRs! ----------------------------------------------')
        
        for pr in prs:
            self.stats["pull_requests_processed"] += 1
            
            try:
                # Skip bot PRs
                if is_bot_pr(pr):
                    self.stats["pull_requests_rejected"] += 1
                    self._update_rejection_stats(["Bot PR"])
                    continue
                
                # Get file changes
                files = self.client.get_pr_files(pr)
                file_analysis = analyze_file_changes(files)
                
                # Get linked issue
                linked_issue_number = self.client.get_linked_issue_number(pr)
                
                # Filter PR
                pr_filter = filter_pull_request(pr, file_analysis, min_file_changes, max_file_changes, linked_issue_number)
                
                if not pr_filter["passes"]:
                    self.stats["pull_requests_rejected"] += 1
                    self._update_rejection_stats(pr_filter["reasons"])
                    continue
                
                # Get and validate issue
                if linked_issue_number:
                    issue = self.client.get_issue(repo, linked_issue_number)
                    
                    if issue:
                        self.stats["issues_processed"] += 1
                        
                        # Validate PR-issue pair
                        validation = validate_pr_issue_pair(pr, issue, file_analysis, min_file_changes, max_file_changes)
                        
                        if validation["valid"]:
                            # Store PR
                            pr_data = {
                                "id": pr.id,
                                "repo_id": repo_data["id"],
                                "number": pr.number,
                                "title": pr.title,
                                "body": pr.body,
                                "author": pr.user.login if pr.user else None,
                                "merged_at": pr.merged_at.isoformat() if pr.merged_at else None,
                                "files_changed": file_analysis["total_files"],
                                "additions": pr.additions,
                                "deletions": pr.deletions,
                                "linked_issue_number": linked_issue_number,
                                "has_test_changes": file_analysis["has_test_changes"],
                                "has_non_test_changes": file_analysis["has_non_test_changes"],
                            }
                            
                            pr_id = self.db.insert_pull_request(pr_data)
                            
                            # Store file changes
                            all_files = file_analysis["test_files"] + file_analysis["non_test_files"]
                            self.db.insert_file_changes(pr_id, all_files)
                            
                            # Store issue
                            issue_data = {
                                "id": issue.id,
                                "repo_id": repo_data["id"],
                                "number": issue.number,
                                "title": issue.title,
                                "body": issue.body,
                                "created_at": issue.created_at.isoformat() if issue.created_at else None,
                                "closed_at": issue.closed_at.isoformat() if issue.closed_at else None,
                                "labels": [label.name for label in issue.labels],
                                "state": issue.state,
                            }
                            
                            self.db.insert_issue(issue_data)
                            
                            self.stats["pull_requests_accepted"] += 1
                            self.stats["issues_accepted"] += 1
                            self.stats["valid_pr_issue_pairs"] += 1
                            valid_pairs += 1
                            
                            logger.debug(
                                f"Accepted PR #{pr.number} -> Issue #{linked_issue_number}"
                            )
                        else:
                            self._update_rejection_stats(validation["reasons"])
                
            except Exception as e:
                logger.error(f"Error processing PR #{pr.number}: {e}")
                continue
        
        logger.info(
            f"Collected {valid_pairs} valid PR-issue pairs from {repo_full_name}"
        )
        
        return valid_pairs
    
    def collect_all_pull_requests(self, year: int, min_file_changes: int, max_file_changes: int):
        """
        Collect pull requests for all repositories in database.

        Args:
            year: Year to filter PRs
            min_file_changes: Minimum number of changed files required
            max_file_changes: Maximum number of changed files allowed
        """
        console.print(f"\n[bold cyan]Starting PR collection for all repositories (year={year})[/bold cyan]")

        repositories = self.db.get_repositories()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeRemainingColumn(),
            console=console
        ) as progress:
            
            overall_task = progress.add_task(
                "[cyan]Processing repositories...",
                total=len(repositories)
            )
            
            for repo_data in repositories:
                repo_name = repo_data["full_name"]
                progress.update(overall_task, description=f"[cyan]Processing {repo_name}")
                
                try:
                    valid_pairs = self.collect_pull_requests_for_repo(
                        repo_name,
                        year,
                        min_file_changes,
                        max_file_changes
                    )
                    
                    if valid_pairs > 0:
                        console.print(f"  [green]✓[/green] {repo_name}: {valid_pairs} valid pairs")
                    else:
                        console.print(f"  [dim]○[/dim] {repo_name}: no valid pairs")
                        
                except Exception as e:
                    console.print(f"  [red]✗[/red] {repo_name}: {str(e)}")
                    logger.error(f"Error collecting PRs for {repo_name}: {e}")
                
                progress.advance(overall_task)
        
        console.print(f"\n[bold green]✓ PR collection complete![/bold green]")
    
    def save_statistics(self, filepath: str):
        """Save collection statistics to JSON file."""
        # Get database statistics
        db_stats = self.db.get_statistics()
        
        # Combine with collection stats
        all_stats = {
            "collection_stats": self.stats,
            "database_stats": db_stats,
            "timestamp": datetime.now().isoformat(),
        }
        
        # Ensure directory exists
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, "w") as f:
            json.dump(all_stats, f, indent=2)
        
        logger.info(f"Statistics saved to {filepath}")
    
    def print_summary(self):
        """Print collection summary."""
        print("\n" + "="*60)
        print("COLLECTION SUMMARY")
        print("="*60)
        
        print(f"\nRepositories:")
        print(f"  Processed: {self.stats['repositories_processed']}")
        print(f"  Accepted:  {self.stats['repositories_accepted']}")
        print(f"  Rejected:  {self.stats['repositories_rejected']}")
        
        print(f"\nPull Requests:")
        print(f"  Processed: {self.stats['pull_requests_processed']}")
        print(f"  Accepted:  {self.stats['pull_requests_accepted']}")
        print(f"  Rejected:  {self.stats['pull_requests_rejected']}")
        
        print(f"\nIssues:")
        print(f"  Processed: {self.stats['issues_processed']}")
        print(f"  Accepted:  {self.stats['issues_accepted']}")
        
        print(f"\nValid PR-Issue Pairs: {self.stats['valid_pr_issue_pairs']}")
        
        print(f"\nTop Rejection Reasons:")
        sorted_reasons = sorted(
            self.stats['rejection_reasons'].items(),
            key=lambda x: x[1],
            reverse=True
        )
        for reason, count in sorted_reasons[:10]:
            print(f"  {reason}: {count}")
        
        # Database stats
        db_stats = self.db.get_statistics()
        print(f"\nDatabase Statistics:")
        print(f"  Total repositories: {db_stats['total_repositories']}")
        print(f"  Maven repositories: {db_stats['maven_repositories']}")
        print(f"  Gradle repositories: {db_stats['gradle_repositories']}")
        print(f"  Valid PR-issue pairs: {db_stats['valid_pr_issue_pairs']}")
        
        print("\n" + "="*60)
    
    def close(self):
        """Close database connection."""
        self.db.close()
