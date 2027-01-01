"""
Filtering logic for repositories, PRs, and issues.
"""

import re
from typing import Dict, List, Any
from github.Repository import Repository
from github.PullRequest import PullRequest
from github.Issue import Issue

from .config import (
    MIN_ISSUE_DESCRIPTION_LENGTH,
    TEST_FILE_PATTERNS,
    TEST_DIRECTORY_PATTERNS,
    BOT_AUTHORS,
    PERMISSIVE_LICENSES,
)


def is_test_file(filename: str) -> bool:
    """
    Check if a file is a test file based on patterns.
    
    Args:
        filename: File path
        
    Returns:
        True if file is a test file
    """
    # Check directory patterns first (more reliable)
    for pattern in TEST_DIRECTORY_PATTERNS:
        if pattern in filename:
            return True
    
    # Only check filename patterns if file is NOT in a main/production directory
    # This prevents false positives like "src/main/java/TestUtils.java"
    if "/main/" in filename or "\\main\\" in filename:
        return False
    
    # Check filename patterns
    for pattern in TEST_FILE_PATTERNS:
        # Convert glob pattern to regex
        regex_pattern = pattern.replace("*", ".*")
        if re.search(regex_pattern, filename):
            return True
    
    return False


def analyze_file_changes(files: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Analyze file changes to determine if they include tests and non-test code.
    
    Args:
        files: List of file change dicts
        
    Returns:
        Dict with analysis results
    """
    test_files = []
    non_test_files = []
    
    for file_info in files:
        filename = file_info["filename"]
        is_test = is_test_file(filename)
        
        # Add is_test flag to file info
        file_info["is_test"] = is_test
        
        if is_test:
            test_files.append(file_info)
        else:
            non_test_files.append(file_info)
    
    return {
        "test_files": test_files,
        "non_test_files": non_test_files,
        "has_test_changes": len(test_files) > 0,
        "has_non_test_changes": len(non_test_files) > 0,
        "total_files": len(files),
    }


def filter_repository(
    repo: Repository,
    language_stats: Dict[str, int],
    build_info: Dict[str, bool],
    min_java_percentage: float
) -> Dict[str, Any]:
    """
    Check if repository meets filtering criteria.

    Args:
        repo: Repository object
        language_stats: Language statistics
        build_info: Build system information
        min_java_percentage: Minimum required percentage of Java code

    Returns:
        Dict with 'passes' boolean and 'reasons' list
    """
    reasons = []

    # Check Java percentage (ensure all values are numeric)
    total_bytes = sum(int(v) for v in language_stats.values() if v is not None)
    java_bytes = int(language_stats.get("Java", 0))
    java_percentage = (java_bytes / total_bytes * 100) if total_bytes > 0 else 0

    if java_percentage < min_java_percentage:
        reasons.append(f"Java percentage too low: {java_percentage:.1f}%")
    
    # Check build system
    if not (build_info.get("has_maven") or build_info.get("has_gradle")):
        reasons.append("No Maven or Gradle build file found")
    
    # Check license
    license_key = repo.license.key if repo.license else None
    if license_key and license_key not in PERMISSIVE_LICENSES:
        reasons.append(f"Non-permissive license: {license_key}")
    elif not license_key:
        reasons.append("No license detected")
    
    return {
        "passes": len(reasons) == 0,
        "reasons": reasons,
        "java_percentage": java_percentage,
        "license": license_key,
    }


def filter_pull_request(
    pr: PullRequest,
    file_analysis: Dict[str, Any],
    min_file_changes: int,
    max_file_changes: int,
    linked_issue_number: int = None
) -> Dict[str, Any]:
    """
    Check if pull request meets filtering criteria.

    Args:
        pr: PullRequest object
        file_analysis: File change analysis
        min_file_changes: Minimum number of changed files required
        max_file_changes: Maximum number of changed files allowed
        linked_issue_number: Linked issue number (if any)

    Returns:
        Dict with 'passes' boolean and 'reasons' list
    """
    reasons = []

    # Check if merged
    if not pr.merged:
        reasons.append("PR not merged")

    # Check author (exclude bots)
    if pr.user and pr.user.login in BOT_AUTHORS:
        reasons.append(f"Bot author: {pr.user.login}")

    # Check file count
    file_count = file_analysis["total_files"]
    if file_count < min_file_changes:
        reasons.append(f"Too few files changed: {file_count}")
    elif file_count > max_file_changes:
        reasons.append(f"Too many files changed: {file_count}")
    
    # Check for test changes
    if not file_analysis["has_test_changes"]:
        reasons.append("No test file changes")
    
    # Check for non-test changes
    if not file_analysis["has_non_test_changes"]:
        reasons.append("No non-test file changes")
    
    # Check for linked issue
    if linked_issue_number is None:
        reasons.append("No linked issue found")
    
    return {
        "passes": len(reasons) == 0,
        "reasons": reasons,
    }


def filter_issue(issue: Issue) -> Dict[str, Any]:
    """
    Check if issue meets filtering criteria.
    
    Args:
        issue: Issue object
        
    Returns:
        Dict with 'passes' boolean and 'reasons' list
    """
    reasons = []
    
    # Check if closed/resolved
    if issue.state != "closed":
        reasons.append(f"Issue not closed: {issue.state}")
    
    # Check description length
    body_length = len(issue.body) if issue.body else 0
    if body_length < MIN_ISSUE_DESCRIPTION_LENGTH:
        reasons.append(f"Issue description too short: {body_length} chars")
    
    return {
        "passes": len(reasons) == 0,
        "reasons": reasons,
        "body_length": body_length,
    }


def is_bot_pr(pr: PullRequest) -> bool:
    """
    Check if PR is likely created by a bot.
    
    Args:
        pr: PullRequest object
        
    Returns:
        True if PR appears to be from a bot
    """
    # Check author
    if pr.user and pr.user.login in BOT_AUTHORS:
        return True
    
    # Check title patterns
    bot_title_patterns = [
        r"^bump\s+",
        r"^update\s+dependencies",
        r"^\[dependabot\]",
        r"^\[renovate\]",
        r"^chore\(deps\)",
    ]
    
    if pr.title:
        for pattern in bot_title_patterns:
            if re.search(pattern, pr.title, re.IGNORECASE):
                return True
    
    return False


def extract_issue_references(text: str) -> List[int]:
    """
    Extract issue numbers from text (PR body, commit messages, etc.).
    
    Args:
        text: Text to search for issue references
        
    Returns:
        List of issue numbers found
    """
    if not text:
        return []
    
    # Patterns for issue references
    patterns = [
        # "Fixes #123", "Closes #123", etc.
        r'(?:fix|fixes|fixed|close|closes|closed|resolve|resolves|resolved)\s+#(\d+)',
        # Just "#123"
        r'#(\d+)',
    ]
    
    issue_numbers = []
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        issue_numbers.extend([int(m) for m in matches])
    
    # Return unique issue numbers, preserving order
    seen = set()
    unique_numbers = []
    for num in issue_numbers:
        if num not in seen:
            seen.add(num)
            unique_numbers.append(num)
    
    return unique_numbers


def validate_pr_issue_pair(
    pr: PullRequest,
    issue: Issue,
    file_analysis: Dict[str, Any],
    min_file_changes: int,
    max_file_changes: int
) -> Dict[str, Any]:
    """
    Validate that a PR-issue pair meets all criteria.

    Args:
        pr: PullRequest object
        issue: Issue object
        file_analysis: File change analysis
        min_file_changes: Minimum number of changed files required
        max_file_changes: Maximum number of changed files allowed

    Returns:
        Dict with 'valid' boolean and 'reasons' list
    """
    reasons = []

    # Check PR criteria
    pr_filter = filter_pull_request(pr, file_analysis, min_file_changes, max_file_changes, issue.number)
    if not pr_filter["passes"]:
        reasons.extend([f"PR: {r}" for r in pr_filter["reasons"]])
    
    # Check issue criteria
    issue_filter = filter_issue(issue)
    if not issue_filter["passes"]:
        reasons.extend([f"Issue: {r}" for r in issue_filter["reasons"]])
    
    # Check that they're from the same repo
    if pr.base.repo.id != issue.repository.id:
        reasons.append("PR and issue from different repositories")
    
    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
    }
