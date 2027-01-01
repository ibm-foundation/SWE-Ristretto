"""
Classify PRs in a SWE-Ristretto-format dataset (instances.jsonl schema) into
task categories (Bug fix, Feature addition, Refactoring, Testing, Security,
Performance, Documentation) using an LLM.

Input dataset is a local .jsonl file matching the format of
huggingface_release/data/instances.jsonl (fields used: instance_id, repo,
patch, problem_statement, pr_description, meta.pr_title).

Output is written to output.jsonl with one record per analyzed instance:
    {"instance_id": ..., "model_pr_tags": {...}, "model": ...}
"""
import json
import re
import sys
import time
import argparse
import os
from pathlib import Path
from typing import Optional, Dict, Any, List

from dotenv import load_dotenv
from openai import OpenAI


def load_environment(env_path: str) -> None:
    """Load BASE_URL / API_KEY from the given .env file."""
    env_file = Path(env_path)
    if not env_file.exists():
        raise FileNotFoundError(f".env file not found: {env_path}")

    load_dotenv(env_file)

    if not os.getenv("API_KEY"):
        print("Warning: API_KEY not found in environment", file=sys.stderr)
    if not os.getenv("BASE_URL"):
        print("Warning: BASE_URL not found in environment", file=sys.stderr)


def load_instances(dataset_name: str) -> List[Dict[str, Any]]:
    """
    Load instances from a local .jsonl file in the instances.jsonl schema
    (instance_id, repo, patch, problem_statement, pr_description, meta,
    metadata, ...).
    """
    path = Path(dataset_name)
    if not path.exists() or path.suffix != ".jsonl":
        sys.exit(f"Dataset file not found or not a .jsonl file: {dataset_name}")
    instances = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                instances.append(json.loads(line))
    print(f"Loaded {len(instances)} instances from local file {path}")
    return instances


def strip_json_fence(text):
    thinking = ""
    pattern = r"<think>(.*?)</think>"
    matches = re.findall(pattern, text, re.DOTALL)

    for match in matches:
        thinking += match.strip() + " "

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip(), thinking


# Categories the LLM is allowed to emit — used by the regex fallback.
_VALID_CATEGORIES = (
    "Bug fix", "Feature addition", "Refactoring", "Testing",
    "Security", "Performance", "Documentation",
)


def safe_json_parse(text: str) -> dict:
    """Parse JSON returned by an LLM, with progressively more aggressive
    fallbacks for the common ways models malform their output.

    Strategy:
      1. Strict json.loads
      2. raw_decode — handles trailing commentary like "{...} Note: ..."
      3. Re-quote unescaped double quotes inside string values, then retry
      4. Extract just the JSON object by balanced-brace matching, then 1-3 again
      5. Last resort: regex-extract `category` and `reasoning` fields directly

    Always returns a dict with at least 'category' and 'reasoning' keys, or
    raises ValueError if even the regex fallback can't find a category.
    """
    try:
        out = json.loads(text)
        return out[0] if isinstance(out, list) else out
    except json.JSONDecodeError:
        pass

    try:
        decoder = json.JSONDecoder()
        out, _ = decoder.raw_decode(text)
        return out[0] if isinstance(out, list) else out
    except json.JSONDecodeError:
        pass

    obj_text = _extract_balanced_object(text)
    if obj_text and obj_text != text:
        try:
            out = json.loads(obj_text)
            return out[0] if isinstance(out, list) else out
        except json.JSONDecodeError:
            pass
        repaired = _repair_unescaped_quotes(obj_text)
        if repaired != obj_text:
            try:
                out = json.loads(repaired)
                return out[0] if isinstance(out, list) else out
            except json.JSONDecodeError:
                pass

    repaired = _repair_unescaped_quotes(text)
    if repaired != text:
        try:
            out = json.loads(repaired)
            return out[0] if isinstance(out, list) else out
        except json.JSONDecodeError:
            pass

    cat_match = re.search(
        r'"category"\s*:\s*"([^"]+)"', text, re.IGNORECASE) or re.search(
        r"'category'\s*:\s*'([^']+)'", text, re.IGNORECASE)
    rea_match = re.search(
        r'"reasoning"\s*:\s*"((?:[^"\\]|\\.)*)"', text, re.IGNORECASE | re.DOTALL)
    if cat_match:
        cat = cat_match.group(1).strip()
        for canon in _VALID_CATEGORIES:
            if cat.lower() == canon.lower():
                cat = canon
                break
        return {
            "category": cat,
            "reasoning": (rea_match.group(1) if rea_match else "")[:500],
        }

    head = (text or "").replace("\n", " ")[:240]
    raise ValueError(f"could not parse JSON; response head: {head!r}")


def _extract_balanced_object(text: str) -> str:
    """Return the substring of `text` covering the first balanced {..}. Empty
    string if no object is found. Quote-aware so braces inside strings don't
    confuse the matcher."""
    start = text.find("{")
    if start < 0:
        return ""
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if esc:
            esc = False
            continue
        if c == "\\":
            esc = True
            continue
        if c == '"' and not esc:
            in_str = not in_str
            continue
        if in_str:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return ""


_QUOTE_REPAIR_RE = re.compile(
    r'("(?:reasoning|category|explanation|justification|summary)"\s*:\s*")'
    r'(.*?)'
    r'("\s*[,}\]])',
    re.DOTALL | re.IGNORECASE,
)


def _repair_unescaped_quotes(text: str) -> str:
    """Most common LLM failure: an unescaped " inside the `reasoning`
    string. We locate the value between the opening and closing quote of that
    field, escape any internal " characters that aren't already escaped, and
    rebuild the JSON.

    Conservative: only applies to known string-valued fields and only escapes
    quotes that aren't already preceded by a backslash. Unaltered if nothing
    matches."""
    def fix(m: "re.Match") -> str:
        lead, body, tail = m.group(1), m.group(2), m.group(3)
        body_fixed = re.sub(r'(?<!\\)"', r'\\"', body)
        body_fixed = body_fixed.replace("\n", "\\n").replace("\r", "\\r")
        return lead + body_fixed + tail
    return _QUOTE_REPAIR_RE.sub(fix, text)


def _create_with_retry(client, kwargs, instance_id, model,
                       max_attempts: int = 5, base_delay: float = 2.0):
    """Call client.chat.completions.create with exponential backoff on
    transient gateway errors (504, 502, 503, connection drops, rate limits).

    Returns the response on success, None if all attempts are exhausted.
    Non-retryable errors (auth, bad request, model-not-found) re-raise.
    """
    try:
        from openai import (APIConnectionError, APITimeoutError,
                            InternalServerError, RateLimitError)
        retryable = (APIConnectionError, APITimeoutError,
                     InternalServerError, RateLimitError)
    except ImportError:
        retryable = (Exception,)

    last_err = None
    for attempt in range(1, max_attempts + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except retryable as e:
            last_err = e
            if attempt == max_attempts:
                break
            delay = base_delay * (2 ** (attempt - 1))
            short = str(e).splitlines()[0] if str(e) else type(e).__name__
            print(f"[label_pr] {instance_id} ({model}): "
                  f"transient API error on attempt {attempt}/{max_attempts}: "
                  f"{short[:160]} — retrying in {delay:.0f}s",
                  file=sys.stderr)
            time.sleep(delay)
    print(f"[label_pr] {instance_id} ({model}): "
          f"giving up after {max_attempts} attempts; "
          f"last error: {type(last_err).__name__}: {str(last_err)[:200]}",
          file=sys.stderr)
    return None


def classify_pr(instance: Dict[str, Any], client, model: str) -> Optional[Dict[str, Any]]:
    """
    Classify a single instance (instances.jsonl schema) into a PR task
    category. Returns the parsed {"category": ..., "reasoning": ...} dict,
    or None if the API call/parse ultimately failed.
    """
    instance_id = instance.get("instance_id")
    meta = instance.get("meta") or {}
    metadata = instance.get("metadata") or {}

    pr_title = meta.get("pr_title", "")
    pr_description = instance.get("pr_description", "") or ""
    problem_statement = instance.get("problem_statement", "") or ""
    issue_numbers = metadata.get("issues_numbers", [])
    patch = instance.get("patch", "") or ""

    prompt = f"""
    Classify this GitHub Pull Request into one of these categories:
    - Bug fix: Resolves incorrect code behavior, crashes, or unintended software defects.
    - Feature addition: Introduces new functionality or capabilities to the existing codebase.
    - Refactoring: Restructures existing code to improve internal quality without changing behavior.
    - Testing: Adds, updates, or improves automated test suites and coverage.
    - Security: Addresses vulnerabilities, authentication flaws, or data protection concerns.
    - Performance: Optimizes execution speed, memory usage, or general resource efficiency.
    - Documentation: Updates README files, code comments, or external technical guides.

    PR Title: {pr_title}
    PR Description: {pr_description}

    Linked Issue Numbers: {issue_numbers}

    Problem Statement:
    {problem_statement}

    Code Diff:
    {patch[:1500]}
    """

    common_kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are an expert developer. Categorize PRs based on intent. Return JSON with 'category' and 'reasoning' keys. No other text"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
    }
    if "claude" not in model:
        common_kwargs["response_format"] = {"type": "json_object"}

    response = _create_with_retry(client, common_kwargs, instance_id, model)
    if response is None:
        return None

    answer, thinking = strip_json_fence(response.choices[0].message.content)

    try:
        res = safe_json_parse(answer)
    except (ValueError, json.JSONDecodeError) as e:
        head = (answer or "").replace("\n", " ")[:240]
        print(f"[label_pr] {instance_id}: parse failed ({e}); response head: {head!r}",
              file=sys.stderr)
        return None

    reasoning = res.get("reasoning") or ""
    return {
        "category": res.get("category"),
        "reasoning": reasoning if len(reasoning) > 1 else thinking,
    }


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Classify PRs in an instances.jsonl-format dataset into task categories.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--dataset-name",
        type=str,
        required=True,
        help="Path to a local .jsonl file in the instances.jsonl format",
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model identifier to use for classification",
    )

    parser.add_argument(
        "--env",
        type=str,
        required=True,
        help="Path to .env file providing BASE_URL and API_KEY",
    )

    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Start index (inclusive) of instances to analyze (default: 0)",
    )

    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help="End index (exclusive) of instances to analyze (default: all)",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="output.jsonl",
        help="Path to output .jsonl file (default: output.jsonl)",
    )

    return parser.parse_args()


def main():
    args = parse_arguments()

    load_environment(args.env)

    client = OpenAI(
        api_key=os.getenv("API_KEY"),
        base_url=os.getenv("BASE_URL"),
    )

    instances = load_instances(args.dataset_name)

    start = args.start
    end = args.end if args.end is not None else len(instances)
    subset = instances[start:end]
    print(f"Analyzing instances [{start}:{end}] ({len(subset)} instances)")

    with open(args.output, "w", encoding="utf-8") as out_f:
        for instance in subset:
            instance_id = instance.get("instance_id")
            tags = classify_pr(instance, client, args.model)

            record = {
                "instance_id": instance_id,
                "model_pr_tags": tags,
                "model": args.model,
            }
            out_f.write(json.dumps(record) + "\n")
            out_f.flush()
            print(f"[label_pr] {instance_id}: {tags.get('category') if tags else None}")

    print(f"Wrote results to {args.output}")


if __name__ == "__main__":
    main()
