"""
Configuration settings for Java repository analysis
"""

# Framework detection settings
FRAMEWORK_CONFIDENCE_WEIGHTS = {
    "dependency": 0.4,
    "annotation": 0.3,
    "config_file": 0.2,
    "code_pattern": 0.1
}

# Pattern detection settings
PATTERN_MIN_CONFIDENCE = 0.7

