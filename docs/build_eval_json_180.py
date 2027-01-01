#!/usr/bin/env python3
"""
Build docs/swe-ristretto-eval.json from docs/cost_table_180.xlsx.

cost_table_180.xlsx is a per-run summary table (one row per completed run,
schema: model, harness, effort, run_label, report_key, resolved, total,
resolve_rate, mean_turns[_n], mean_tokens[_n], tokens_estimated,
mean_cost_usd[_n], cost_file, note) computed over the 180-task set in
huggingface_release/data/instances_2026_test_v1.jsonl. Rows that share the
same (model, harness, effort) after normalization are repeated runs of the
same configuration (e.g. "v2base rep1/rep2/rep3", or a cold-clone run plus
several ":v2 image" reruns) -- those are averaged into one entry, with a std
across the member rows' rates for index.html's +/- band.

Usage:
    python3 build_eval_json_180.py --xlsx cost_table_180.xlsx \\
        --task-set ../huggingface_release/data/instances_2026_test_v1.jsonl \\
        --dataset ../huggingface_release/data/instances.jsonl \\
        --out swe-ristretto-eval.json
"""
import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import openpyxl

HARNESS_LABELS = {
    "claude-code": "claude code",
    "codex-cli": "codex",
    "gemini-cli": "gemini-cli",
    "mini-swe-agent": "mini-swe",
}

# Hosting-origin prefixes stripped from the model name, matching the
# convention already used in docs/swe-ristretto-eval.json.
STRIP_MODEL_PREFIXES = ("aws/", "azure/", "fw-")

# Models excluded entirely from the output, by normalized name. Excluded on
# request: kimi-k2.7-code.
EXCLUDE_MODELS = {"kimi-k2.7-code"}

# The sheet's "effort" column uses a few shorthand/annotation conventions:
#   - a real or mojibake right-arrow ("unset\u2192high", "unset‚Üíhigh" -- the
#     mojibake form is UTF-8 "\xe2\x86\x92" re-decoded as Latin-1) means the
#     run didn't pass an explicit effort flag, but the model's actual
#     behavior corresponds to the level after the arrow -- use that level.
#   - a trailing "*" ("medium*", "minimal*") flags an inferred/assumed level
#     the same way -- strip the marker and use the base word.
#   - plain "unset" (no arrow) only occurs for mini-swe-agent rows, which has
#     no reasoning-effort concept at all -- normalize to "default", matching
#     every other mini-swe-agent entry already in this JSON.
def normalize_effort(raw):
    e = raw.strip()
    for marker in ("\u2192", "‚Üí"):
        if marker in e:
            e = e.split(marker)[-1]
            break
    e = e.strip().rstrip("*").strip().lower()
    return "default" if e == "unset" else e


def normalize_model(raw):
    m = raw.strip()
    for prefix in STRIP_MODEL_PREFIXES:
        if m.lower().startswith(prefix):
            m = m[len(prefix):]
            break
    return m.lower()


# When a run's effort normalizes to "default" (no reasoning_effort/thinking
# param was passed by mini-swe-agent at all), resolve it to the actual level
# that model runs at when the param is omitted, per each provider's own API
# docs as of 2026-12-31 (platform.claude.com, developers.openai.com,
# docs.z.ai, platform.kimi.ai). LiteLLM itself does not inject a default
# when the caller passes none -- it only translates a caller-supplied value
# -- so the provider's own bare-call default applies directly.
#
# Left unmapped (stays "default") where no real default level could be
# confirmed from a primary source:
#   - minimax-m2.5: officially retired (platform.minimax.io FAQ lists it
#     under "Retired & Closed-Enrollment Models", retired 2026-11-18); its
#     own default reasoning_effort page no longer exists, and the only
#     surviving pointer is its successor model's (M3.1-Flash) documented
#     default -- that's an inferred-from-successor value, not a sourced one
#     for M2.5 itself, so it's left as "default" rather than borrowed.
DEFAULT_EFFORT_BY_MODEL_HARNESS = {
    ("claude-opus-4-8", "mini-swe"): "high",
    ("claude-opus-5", "mini-swe"): "high",
    ("claude-opus-5.5", "mini-swe"): "medium",
    ("gpt-5.5", "mini-swe"): "medium",
    ("glm-5.2", "mini-swe"): "max",
    ("glm-5.3", "mini-swe"): "max",
    ("glm-5.3-flash", "mini-swe"): "max",
    ("kimi-k3", "mini-swe"): "max",
    ("deepseek-v4-flash", "mini-swe"): "high",
    ("deepseek-v4-pro", "mini-swe"): "high",
}


def resolve_default_effort(model, harness, effort):
    if effort != "default":
        return effort
    return DEFAULT_EFFORT_BY_MODEL_HARNESS.get((model, harness), effort)


# --- Provider guessing, mirroring index.html's PROVIDER_RULES exactly -----
PROVIDER_RULES = [
    (re.compile(r"^o[1-9](?![0-9])", re.I), "OpenAI"),
    (re.compile(r"gpt|chatgpt|codex", re.I), "OpenAI"),
    (re.compile(r"claude|\bopus\b|\bsonnet\b|\bhaiku\b|\bfable\b|\bmythos\b", re.I), "Anthropic"),
    (re.compile(r"gemini|gemma", re.I), "Google"),
    (re.compile(r"deepseek", re.I), "DeepSeek"),
    (re.compile(r"kimi|moonshot", re.I), "Moonshot AI"),
    (re.compile(r"\bglm\b|chatglm|zhipu", re.I), "Z.ai"),
    (re.compile(r"minimax", re.I), "MiniMax"),
    (re.compile(r"qwen|qwq", re.I), "Qwen"),
    (re.compile(r"grok", re.I), "xAI"),
    (re.compile(r"llama|\bmuse\b", re.I), "Meta"),
    (re.compile(r"mistral|mixtral|devstral|codestral|magistral|ministral", re.I), "Mistral"),
    (re.compile(r"\bmimo\b", re.I), "Xiaomi"),
    (re.compile(r"\bphi-?\d", re.I), "Microsoft"),
    (re.compile(r"doubao|\bseed-", re.I), "ByteDance"),
]


def guess_provider(model):
    for rx, name in PROVIDER_RULES:
        if rx.search(model):
            return name
    return ""


def load_rows(xlsx_path):
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    header = rows[0]
    return [dict(zip(header, r)) for r in rows[1:] if r[0] is not None]


def build_entries(rows):
    groups = defaultdict(list)
    for r in rows:
        model = normalize_model(r["model"])
        if model in EXCLUDE_MODELS:
            continue
        harness = HARNESS_LABELS[r["harness"]]
        effort = resolve_default_effort(model, harness, normalize_effort(r["effort"]))
        groups[(model, harness, effort)].append(r)

    entries = []
    for (model, harness, effort), members in sorted(groups.items()):
        resolve_rates = [m["resolve_rate"] * 100 for m in members]
        turns = [m["mean_turns"] for m in members if m["mean_turns"] is not None]
        tokens = [m["mean_tokens"] for m in members if m["mean_tokens"] is not None]
        costs = [m["mean_cost_usd"] for m in members if m["mean_cost_usd"] is not None]

        entry = {
            "model": model,
            "provider": guess_provider(model),
            "harness": harness,
            "effort": effort,
            "resolve": round(statistics.fmean(resolve_rates), 2),
        }
        if len(resolve_rates) > 1:
            entry["resolve_std"] = round(statistics.pstdev(resolve_rates), 2)
        if turns:
            entry["turns"] = round(statistics.fmean(turns), 2)
            if len(turns) > 1:
                entry["turns_std"] = round(statistics.pstdev(turns), 2)
        if tokens:
            entry["tokens"] = round(statistics.fmean(tokens), 1)
        if costs:
            entry["cost"] = round(statistics.fmean(costs), 4)

        entries.append(entry)
    return entries


def load_task_set(task_set_path):
    ids = set()
    with open(task_set_path) as f:
        for line in f:
            line = line.strip()
            if line:
                ids.add(json.loads(line)["instance_id"])
    return ids


def load_dataset_rows(dataset_path):
    rows_by_id = {}
    if not dataset_path:
        return rows_by_id
    p = Path(dataset_path)
    if not p.exists():
        print(f"[warn] --dataset {dataset_path} not found; task date/repo enrichment skipped", file=sys.stderr)
        return rows_by_id
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                rows_by_id[d["instance_id"]] = d
    return rows_by_id


def build_tasks(task_ids, dataset_rows_by_id):
    tasks = []
    for tid in sorted(task_ids):
        row = dataset_rows_by_id.get(tid)
        if row is not None:
            date = row.get("merged_at") or row.get("created_at")
            repo = row.get("repo") or ""
        else:
            date = None
            m = re.match(r"^(.+)__(.+)-(\d+)$", tid)
            repo = f"{m.group(1)}/{m.group(2)}" if m else ""
        task = {"id": tid, "repo": repo}
        if date:
            task["date"] = date[:10]
        tasks.append(task)
    return tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xlsx", required=True, help="Path to cost_table_180.xlsx")
    ap.add_argument("--task-set", required=True,
                    help="Path to instances_2026_test_v1.jsonl (180 rows) -- defines the task universe")
    ap.add_argument("--dataset", default=None,
                    help="Path to instances.jsonl, used to enrich tasks[] with date/repo "
                         "where a task_id matches an instance_id (optional)")
    ap.add_argument("--out", default="swe-ristretto-eval.json",
                    help="Output path (default: swe-ristretto-eval.json)")
    ap.add_argument("--existing", default="swe-ristretto-eval.json",
                    help="Existing eval json to reuse benchmark/description/providers/news from")
    args = ap.parse_args()

    existing = {}
    existing_path = Path(args.existing)
    if existing_path.exists():
        existing = json.loads(existing_path.read_text())

    rows = load_rows(args.xlsx)
    entries = build_entries(rows)

    task_ids = load_task_set(args.task_set)
    dataset_rows_by_id = load_dataset_rows(args.dataset)
    tasks = build_tasks(task_ids, dataset_rows_by_id)

    out = {
        "benchmark": existing.get("benchmark", "SWE-ristretto"),
        "description": existing.get(
            "description",
            "A short, concentrated set of real-world Enterprise Java software engineering tasks for coding agents. "
            "Each configuration pairs a model with an agent harness and a reasoning-effort setting."),
        "last_updated": __import__("datetime").date.today().isoformat(),
        "news": [{
            "date": __import__("datetime").date.today().isoformat(),
            "text": "Rebuilt from the 180-task cost/performance table (resolve rate, turns, tokens, cost).",
        }],
        "providers": existing.get("providers", {}),
        "tasks": tasks,
        "entries": entries,
    }

    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {len(entries)} entries, {len(tasks)} tasks -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
