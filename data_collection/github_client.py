"""
GitHub API client with rate limiting and caching.
"""

import re
import time
import logging
from typing import List, Dict, Any, Optional, Iterator
from datetime import datetime
from github import Github, GithubException, RateLimitExceededException
from github.Repository import Repository
from github.PullRequest import PullRequest
from github.Issue import Issue

from .config import (
    GITHUB_TOKEN,
    GITHUB_TOKENS,
    API_RATE_LIMIT_BUFFER,
    RETRY_DELAY,
    PERMISSIVE_LICENSES,
    BUILD_FILES,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Linked-issue extraction helpers 
# ---------------------------------------------------------------------------
_ISSUE_KW = r'(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)'
# strong, unambiguous PR-template instruction fingerprints -> the nearby #N is an example
_TEMPLATE_FINGERPRINTS = (
    'present in the pr description',
    'referenced-using-a-keyword',
    'linking-a-pull-request-to-an-issue',
    'otherwise, add a reference',
    'for example, fix',
    'having `"fixes', 'having "fixes', 'having `fixes',
)

def _looks_like_template_example(pre: str) -> bool:
    """pre = up to 80 chars immediately before the matched closing keyword."""
    low = pre.lower()
    if any(fp in low for fp in _TEMPLATE_FINGERPRINTS):
        return True
    # a bare "e.g." / "example" only counts when it hugs the keyword (<=15 chars),
    # so an unrelated earlier "e.g., `org.pf4j...`" does not nuke a real "Fixes #632".
    tail = low[-15:]
    return ('e.g' in tail) or ('example' in tail)

def _strip_boilerplate(body: str) -> str:
    body = re.sub(r'<!--.*?-->', ' ', body, flags=re.S)   # HTML comments (template guidance)
    body = re.sub(r'```.*?```', ' ', body, flags=re.S)     # fenced code / command blocks
    return body

def _linked_issue_from_body(body, repo_full=None):
    """First CLOSING-KEYWORD issue reference in the body (``fixes #123`` or the
    full issue URL), skipping template-example spans. None if no keyword link."""
    if not body:
        return None
    text = _strip_boilerplate(body)
    # Tier 1: a CLOSING-KEYWORD reference (``fixes #123`` / ``closes <issue-url>``).
    url_kw = re.compile(_ISSUE_KW + r'\s*:?\s+https?://github\.com/[^/\s]+/[^/\s]+/issues/(\d+)', re.I)
    hash_kw = re.compile(_ISSUE_KW + r'\s*:?\s+(?:[\w.-]+/[\w.-]+)?#(\d+)', re.I)
    tier1 = []
    for m in list(url_kw.finditer(text)) + list(hash_kw.finditer(text)):
        if _looks_like_template_example(text[max(0, m.start() - 80):m.start()]):
            continue
        tier1.append((m.start(), int(m.group(1))))
    if tier1:
        tier1.sort(); return tier1[0][1]
    # Tier 2: no closing keyword -> fall back to the first NON-template issue
    # reference (plain ``#123`` or an issue URL). This preserves the real issue that
    # most PRs reference without a keyword, while still rejecting template examples
    # (``having `fixes #123` ``) and the bare-first-#N behaviour that caused the bug.
    url_any = re.compile(r'https?://github\.com/[^/\s]+/[^/\s]+/issues/(\d+)', re.I)
    hash_any = re.compile(r'(?:^|[^\w/])#(\d+)\b')
    tier2 = []
    for m in list(url_any.finditer(text)) + list(hash_any.finditer(text)):
        if _looks_like_template_example(text[max(0, m.start() - 80):m.start()]):
            continue
        tier2.append((m.start(), int(m.group(1))))
    if not tier2:
        return None
    tier2.sort()
    return tier2[0][1]


class GitHubClient:
    """GitHub API client with rate limiting and token rotation."""
    
    def __init__(self, tokens: Optional[List[str]] = None):
        """Initialize GitHub client with token(s)."""
        if tokens is None:
            tokens = [GITHUB_TOKEN] if GITHUB_TOKEN else []
            if GITHUB_TOKENS:
                tokens.extend(GITHUB_TOKENS)
        
        if not tokens:
            raise ValueError("No GitHub tokens provided. Set GITHUB_TOKEN in .env file.")
        
        self.tokens = tokens
        self.current_token_idx = 0
        self.clients = [Github(token) for token in tokens]
        self.current_client = self.clients[0]
        
        logger.info(f"Initialized GitHub client with {len(self.tokens)} token(s)")
    
    def _rotate_token(self):
        """Rotate to the next available token."""
        if len(self.clients) > 1:
            self.current_token_idx = (self.current_token_idx + 1) % len(self.clients)
            self.current_client = self.clients[self.current_token_idx]
            logger.info(f"Rotated to token {self.current_token_idx + 1}/{len(self.clients)}")
    
    def _check_rate_limit(self):
        """Check rate limit and wait if necessary."""
        rate_limit = self.current_client.get_rate_limit()
        
        # Handle both old and new PyGithub API
        if hasattr(rate_limit, 'core'):
            remaining = rate_limit.core.remaining
            reset_time = rate_limit.core.reset
        else:
            remaining = rate_limit.rate.remaining
            reset_time = rate_limit.rate.reset
        
        if remaining < API_RATE_LIMIT_BUFFER:
            # Try rotating to another token
            if len(self.clients) > 1:
                self._rotate_token()
                rate_limit = self.current_client.get_rate_limit()
                if hasattr(rate_limit, 'core'):
                    remaining = rate_limit.core.remaining
                    reset_time = rate_limit.core.reset
                else:
                    remaining = rate_limit.rate.remaining
                    reset_time = rate_limit.rate.reset
            
            # If still low, wait
            if remaining < API_RATE_LIMIT_BUFFER:
                wait_time = (reset_time - datetime.now()).total_seconds() + 10
                logger.warning(f"Rate limit low ({remaining} remaining). Waiting {wait_time:.0f}s")
                time.sleep(max(wait_time, 0))
    
    def _api_call(self, func, *args, **kwargs):
        """Execute API call with rate limit handling and retries."""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                self._check_rate_limit()
                return func(*args, **kwargs)
            except RateLimitExceededException:
                logger.warning(f"Rate limit exceeded on attempt {attempt + 1}")
                if attempt < max_retries - 1:
                    self._rotate_token()
                    time.sleep(RETRY_DELAY)
                else:
                    raise
            except GithubException as e:
                if e.status == 403 and "rate limit" in str(e).lower():
                    logger.warning(f"Rate limit error on attempt {attempt + 1}")
                    if attempt < max_retries - 1:
                        time.sleep(RETRY_DELAY)
                    else:
                        raise
                else:
                    raise
        
        raise Exception("Max retries exceeded")
    
    def search_java_repositories(
        self,
        min_stars: int,
        max_results: Optional[int] = None
    ) -> Iterator[Repository]:
        """
        Search for Java repositories with specified criteria.
        
        Args:
            min_stars: Minimum number of stars
            max_results: Maximum number of results to return
            
        Yields:
            Repository objects matching criteria
        """
        # Build search query
        query_parts = [
            "language:Java",
            f"stars:>={min_stars}",
        ]
        
        # Add license filter
        if PERMISSIVE_LICENSES:
            # license_query = " OR ".join([f"license:{lic}" for lic in PERMISSIVE_LICENSES])
            license_query = " ".join([f"license:{lic}" for lic in PERMISSIVE_LICENSES])
            query_parts.append(f"{license_query}")
        
        query = " ".join(query_parts)
        logger.info(f"Searching repositories with query: {query}")
        
        # Execute search
        repositories = self._api_call(
            self.current_client.search_repositories,
            query=query,
            sort="stars",
            order="desc"
        )
        
        count = 0
        for repo in repositories:
            if max_results and count >= max_results:
                break
            
            yield repo
            count += 1
            
            if count % 100 == 0:
                logger.info(f"Processed {count} repositories")
    
    def get_repository(self, full_name: str) -> Repository:
        """Get a repository by full name (owner/repo)."""
        return self._api_call(self.current_client.get_repo, full_name)
    
    def check_build_files(self, repo: Repository) -> Dict[str, bool]:
        """
        Check if repository has Maven or Gradle build files.
        
        Args:
            repo: Repository object
            
        Returns:
            Dict with has_maven and has_gradle flags
        """
        result = {"has_maven": False, "has_gradle": False}
        
        try:
            contents = self._api_call(repo.get_contents, "")
            filenames = [item.name for item in contents if not item.type == "dir"]
            
            # Check for Maven
            for maven_file in BUILD_FILES["maven"]:
                if maven_file in filenames:
                    result["has_maven"] = True
                    break
            
            # Check for Gradle
            for gradle_file in BUILD_FILES["gradle"]:
                if gradle_file in filenames:
                    result["has_gradle"] = True
                    break
                    
        except GithubException as e:
            logger.warning(f"Error checking build files for {repo.full_name}: {e}")
        
        return result
    
    def get_language_stats(self, repo: Repository) -> Dict[str, int]:
        """Get language statistics for a repository."""
        try:
            return self._api_call(repo.get_languages)
        except GithubException as e:
            logger.warning(f"Error getting language stats for {repo.full_name}: {e}")
            return {}
    
    def check_java_percentage(self, language_stats: Dict[str, int]) -> float:
        """
        Calculate percentage of Java code in repository.
        
        Args:
            language_stats: Dict of language -> bytes
            
        Returns:
            Percentage of Java code (0-100)
        """
        if not language_stats:
            return 0.0
        
        total_bytes = sum(language_stats.values())
        java_bytes = language_stats.get("Java", 0)
        
        if total_bytes == 0:
            return 0.0
        
        return (java_bytes / total_bytes) * 100
    
    def get_merged_pull_requests(
        self,
        repo: Repository,
        year: int
    ) -> Iterator[PullRequest]:
        """
        Get merged pull requests from a specific year using GitHub search API.
        
        Uses the search API with `is:merged merged:YYYY-01-01..YYYY-12-31` qualifier
        to efficiently find only PRs merged in the target year, avoiding the need
        to paginate through all closed PRs.
        
        Args:
            repo: Repository object
            year: Year to filter PRs (e.g., 2026)
            
        Yields:
            Merged PullRequest objects from the specified year
        """
        try:
            # Use GitHub search API to find merged PRs in the target year
            query = (
                f"repo:{repo.full_name} is:pr is:merged "
                f"merged:{year}-01-01..{year}-12-31"
            )

            logger.info(f"Searching merged PRs for {repo.full_name} in {year}")
            logger.debug(f"Search query: {query}")

            # Use the underlying Github client to search issues
            github_client = self.current_client
            issues = github_client.search_issues(query=query)

            yielded_count = 0

            for issue in issues:
                try:
                    pr = issue.as_pull_request()
                    yielded_count += 1
                    logger.debug(
                        f"  PR #{pr.number} merged {pr.merged_at.date() if pr.merged_at else '?'} → YIELDING"
                    )
                    yield pr
                except Exception as e:
                    logger.debug(f"  Could not convert issue #{issue.number} to PR: {e}")
                    continue

            logger.info(
                f"PR search for {repo.full_name}: "
                f"found {yielded_count} merged PRs in {year}"
            )

        except GithubException as e:
            logger.warning(f"Error searching PRs for {repo.full_name}: {e}")
    
    def get_linked_issue_number(self, pr: PullRequest) -> Optional[int]:
        """Return the number of the issue this PR closes, or None.

        Resolution order:
          1. GitHub's authoritative ``closingIssuesReferences`` (GraphQL) -- the
             exact set of issues GitHub links from the PR's closing keywords. It
             never returns a pull request and never a template example.
          2. A conservative parse of the PR body (:func:`_linked_issue_from_body`):
             HTML comments / fenced blocks / template-example spans stripped, and
             only CLOSING-KEYWORD references accepted (never a bare ``#123``).
        """
        try:
            n = self._closing_issue_via_graphql(pr)
            if n is not None:
                return n
        except Exception as e:  # network / perms / shape -> fall back to body parse
            logger.debug(f"closingIssuesReferences failed for PR #{getattr(pr, 'number', '?')}: {e}")
        try:
            repo_full = pr.base.repo.full_name
        except Exception:
            repo_full = None
        return _linked_issue_from_body(getattr(pr, "body", None), repo_full)

    def _closing_issue_via_graphql(self, pr: PullRequest) -> Optional[int]:
        """Authoritative linked issue via GraphQL closingIssuesReferences."""
        import json as _json
        import urllib.request as _urlreq
        owner, name = pr.base.repo.full_name.split("/", 1)
        token = self.tokens[self.current_token_idx]
        query = ("query($owner:String!,$name:String!,$pr:Int!){"
                 "repository(owner:$owner,name:$name){pullRequest(number:$pr){"
                 "closingIssuesReferences(first:10){nodes{number}}}}}")
        payload = _json.dumps({"query": query,
                               "variables": {"owner": owner, "name": name, "pr": pr.number}}).encode()
        req = _urlreq.Request("https://api.github.com/graphql", data=payload,
                              headers={"Authorization": f"bearer {token}",
                                       "Content-Type": "application/json",
                                       "User-Agent": "multi-swe-rebench"})
        with _urlreq.urlopen(req, timeout=30) as resp:
            data = _json.loads(resp.read())
        nodes = ((((data.get("data") or {}).get("repository") or {}).get("pullRequest") or {})
                 .get("closingIssuesReferences", {}) or {}).get("nodes") or []
        return int(nodes[0]["number"]) if nodes else None

    def get_issue(self, repo: Repository, issue_number: int) -> Optional[Issue]:
        """Get an issue by number."""
        try:
            return self._api_call(repo.get_issue, issue_number)
        except GithubException as e:
            logger.warning(f"Error getting issue #{issue_number} for {repo.full_name}: {e}")
            return None
    
    def get_pr_files(self, pr: PullRequest) -> List[Dict[str, Any]]:
        """
        Get files changed in a pull request.
        
        Args:
            pr: PullRequest object
            
        Returns:
            List of file change dicts with filename, status, additions, deletions
        """
        try:
            files = self._api_call(lambda: list(pr.get_files()))
            return [
                {
                    "filename": f.filename,
                    "status": f.status,
                    "additions": f.additions,
                    "deletions": f.deletions,
                }
                for f in files
            ]
        except GithubException as e:
            logger.warning(f"Error getting files for PR #{pr.number}: {e}")
            return []
    
    def get_rate_limit_status(self) -> Dict[str, Any]:
        """Get current rate limit status."""
        rate_limit = self.current_client.get_rate_limit()
        
        # Handle both old and new PyGithub API
        if hasattr(rate_limit, 'core'):
            # New API
            return {
                "core": {
                    "remaining": rate_limit.core.remaining,
                    "limit": rate_limit.core.limit,
                    "reset": rate_limit.core.reset,
                },
                "search": {
                    "remaining": rate_limit.search.remaining,
                    "limit": rate_limit.search.limit,
                    "reset": rate_limit.search.reset,
                },
            }
        else:
            # Old API - rate_limit is a dict-like object
            return {
                "core": {
                    "remaining": rate_limit.rate.remaining,
                    "limit": rate_limit.rate.limit,
                    "reset": rate_limit.rate.reset,
                },
                "search": {
                    "remaining": getattr(rate_limit, 'search', {}).get('remaining', 0),
                    "limit": getattr(rate_limit, 'search', {}).get('limit', 0),
                    "reset": getattr(rate_limit, 'search', {}).get('reset', None),
                },
            }
