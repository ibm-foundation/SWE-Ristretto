"""
JSONL-backed storage for Stage 1 data collection.
"""

import json
from typing import Dict, List, Optional, Any
from pathlib import Path


class Database:
    """JSONL-backed store for repository, PR, and issue data."""

    def __init__(self, data_path: str):
        """Initialize storage and load any existing records."""
        Path(data_path).parent.mkdir(parents=True, exist_ok=True)
        self.data_path = data_path

        self.repositories: Dict[int, Dict[str, Any]] = {}
        self.pull_requests: Dict[int, Dict[str, Any]] = {}
        self.issues: Dict[int, Dict[str, Any]] = {}
        self.file_changes: List[Dict[str, Any]] = []

        self._load()

    def _load(self):
        """Load existing records from the JSONL file, if any."""
        path = Path(self.data_path)
        if not path.exists():
            return

        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                record_type = record.pop("type")
                if record_type == "repository":
                    self.repositories[record["id"]] = record
                elif record_type == "pull_request":
                    self.pull_requests[record["id"]] = record
                elif record_type == "issue":
                    self.issues[record["id"]] = record
                elif record_type == "file_change":
                    self.file_changes.append(record)

    def _rewrite(self):
        """Rewrite the JSONL file from the current in-memory state."""
        with open(self.data_path, "w") as f:
            for repo in self.repositories.values():
                f.write(json.dumps({"type": "repository", **repo}) + "\n")
            for pr in self.pull_requests.values():
                f.write(json.dumps({"type": "pull_request", **pr}) + "\n")
            for issue in self.issues.values():
                f.write(json.dumps({"type": "issue", **issue}) + "\n")
            for file_change in self.file_changes:
                f.write(json.dumps({"type": "file_change", **file_change}) + "\n")

    def insert_repository(self, repo_data: Dict[str, Any]) -> int:
        """Insert a repository record."""
        record = {
            "id": repo_data["id"],
            "full_name": repo_data["full_name"],
            "owner": repo_data["owner"],
            "name": repo_data["name"],
            "stars": repo_data["stars"],
            "language_stats": repo_data.get("language_stats", {}),
            "license": repo_data.get("license"),
            "has_maven": repo_data.get("has_maven", False),
            "has_gradle": repo_data.get("has_gradle", False),
            "created_at": repo_data.get("created_at"),
            "updated_at": repo_data.get("updated_at"),
        }
        self.repositories[record["id"]] = record
        self._rewrite()
        return record["id"]

    def insert_pull_request(self, pr_data: Dict[str, Any]) -> int:
        """Insert a pull request record."""
        record = {
            "id": pr_data["id"],
            "repo_id": pr_data["repo_id"],
            "number": pr_data["number"],
            "title": pr_data.get("title"),
            "body": pr_data.get("body"),
            "author": pr_data.get("author"),
            "merged_at": pr_data.get("merged_at"),
            "files_changed": pr_data.get("files_changed", 0),
            "additions": pr_data.get("additions", 0),
            "deletions": pr_data.get("deletions", 0),
            "linked_issue_number": pr_data.get("linked_issue_number"),
            "has_test_changes": pr_data.get("has_test_changes", False),
            "has_non_test_changes": pr_data.get("has_non_test_changes", False),
        }
        self.pull_requests[record["id"]] = record
        self._rewrite()
        return record["id"]

    def insert_issue(self, issue_data: Dict[str, Any]) -> int:
        """Insert an issue record."""
        record = {
            "id": issue_data["id"],
            "repo_id": issue_data["repo_id"],
            "number": issue_data["number"],
            "title": issue_data.get("title"),
            "body": issue_data.get("body"),
            "created_at": issue_data.get("created_at"),
            "closed_at": issue_data.get("closed_at"),
            "labels": issue_data.get("labels", []),
            "state": issue_data.get("state"),
        }
        self.issues[record["id"]] = record
        self._rewrite()
        return record["id"]

    def insert_file_changes(self, pr_id: int, file_changes: List[Dict[str, Any]]):
        """Insert file change records for a PR."""
        for file_change in file_changes:
            self.file_changes.append({
                "pr_id": pr_id,
                "filename": file_change["filename"],
                "status": file_change.get("status"),
                "is_test": file_change.get("is_test", False),
                "additions": file_change.get("additions", 0),
                "deletions": file_change.get("deletions", 0),
            })
        self._rewrite()

    def get_repository(self, repo_id: int) -> Optional[Dict[str, Any]]:
        """Get repository by ID."""
        return self.repositories.get(repo_id)

    def get_repository_by_name(self, full_name: str) -> Optional[Dict[str, Any]]:
        """Get repository by full name (owner/repo)."""
        for repo in self.repositories.values():
            if repo["full_name"] == full_name:
                return repo
        return None

    def get_repositories(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Get all repositories, optionally limited, sorted by stars descending."""
        repos = sorted(self.repositories.values(), key=lambda r: r["stars"], reverse=True)
        return repos[:limit] if limit else repos

    def get_pull_requests_for_repo(self, repo_id: int) -> List[Dict[str, Any]]:
        """Get all pull requests for a repository, sorted by merged_at descending."""
        prs = [pr for pr in self.pull_requests.values() if pr["repo_id"] == repo_id]
        return sorted(prs, key=lambda pr: pr.get("merged_at") or "", reverse=True)

    def get_issue(self, repo_id: int, issue_number: int) -> Optional[Dict[str, Any]]:
        """Get issue by repository and issue number."""
        for issue in self.issues.values():
            if issue["repo_id"] == repo_id and issue["number"] == issue_number:
                return issue
        return None

    def get_file_changes(self, pr_id: int) -> List[Dict[str, Any]]:
        """Get file changes for a pull request."""
        return [fc for fc in self.file_changes if fc["pr_id"] == pr_id]

    def get_statistics(self) -> Dict[str, Any]:
        """Get collection statistics."""
        stats = {}

        stats["total_repositories"] = len(self.repositories)
        stats["maven_repositories"] = sum(1 for r in self.repositories.values() if r.get("has_maven"))
        stats["gradle_repositories"] = sum(1 for r in self.repositories.values() if r.get("has_gradle"))

        stats["total_pull_requests"] = len(self.pull_requests)
        stats["valid_pull_requests"] = sum(
            1 for pr in self.pull_requests.values()
            if pr.get("has_test_changes") and pr.get("has_non_test_changes")
        )

        stats["total_issues"] = len(self.issues)
        stats["closed_issues"] = sum(1 for i in self.issues.values() if i.get("state") == "closed")

        valid_pairs = 0
        issues_by_repo_number = {(i["repo_id"], i["number"]): i for i in self.issues.values()}
        for pr in self.pull_requests.values():
            if not (pr.get("has_test_changes") and pr.get("has_non_test_changes")):
                continue
            issue = issues_by_repo_number.get((pr["repo_id"], pr.get("linked_issue_number")))
            if issue and issue.get("state") == "closed":
                valid_pairs += 1
        stats["valid_pr_issue_pairs"] = valid_pairs

        return stats

    def close(self):
        """No-op; JSONL writes are flushed on every insert."""
        pass
