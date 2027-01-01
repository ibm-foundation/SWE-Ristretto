"""
Configuration settings for Stage 1 data collection.
"""

import os
from typing import List
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# GitHub API Configuration
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_TOKENS = os.getenv("GITHUB_TOKENS", "").split(",") if os.getenv("GITHUB_TOKENS") else []

# Permissive Licenses
PERMISSIVE_LICENSES: List[str] = [
    "mit",
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "isc",
    "0bsd",
]

# Build System Files
BUILD_FILES = {
    "maven": ["pom.xml"],
    "gradle": ["build.gradle", "build.gradle.kts"],
}

# PR/Issue Filtering Criteria
MIN_ISSUE_DESCRIPTION_LENGTH = 10

# Test File Patterns
TEST_FILE_PATTERNS = [
    "*Test.java",
    "*Tests.java",
    "*TestCase.java",
    "Test*.java",
]

TEST_DIRECTORY_PATTERNS = [
    "src/test/",
    "test/",
    "tests/",
    "__tests__/",
]

# Bot Authors to Exclude
BOT_AUTHORS = [
    "dependabot[bot]",
    "renovate[bot]",
    "github-actions[bot]",
    "dependabot-preview[bot]",
    "greenkeeper[bot]",
]

# Rate Limiting
API_RATE_LIMIT_BUFFER = 100  # Keep this many requests in reserve
RETRY_DELAY = 60  # Seconds to wait on rate limit
