#!/usr/bin/env python3
"""
Build docs/swe-ristretto-eval.json from the canonical 185-task 2026 results.

Resolve rate (and its run-to-run std) comes from results_all_runs_2026.csv —
the hand-audited, already-pruned-to-185 summary table for this task set. That
CSV only carries aggregate resolved counts per run, so turns (num_steps) is
filled in separately from the matching per-run JSONL files under the
Multi-SWE-Rebench experiments (per TURNS_SOURCES below), restricted to the
same 185-task set, where such a file exists; otherwise turns is simply
omitted for that entry.

Only resolve rate and turns are carried over — cost/token fields are
intentionally omitted at this stage.

Usage:
    python3 build_eval_json.py --csv ../results_all_runs_2026.csv \\
        --per-run-dir /path/to/experiments/analysis/cost/per_run \\
        --task-set ../huggingface_release/data/instances_2026_test.jsonl \\
        --dataset ../huggingface_release/data/instances.jsonl \\
        --out swe-ristretto-eval.json
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys
from pathlib import Path

HARNESS_LABELS = {
    "claude-code": "claude code",
    "codex-cli": "codex",
    "gemini-cli": "gemini-cli",
    "mini-swe-agent": "mini-swe",
}

# Hosting-origin prefixes stripped from the model name (verified: stripping
# these does not collide with any other model name already present).
STRIP_MODEL_PREFIXES = ("aws/", "aws-", "fw-")

# lowercased-and-prefix-stripped CSV model string -> normalized model name,
# for names that differ beyond case/prefix (confirmed same underlying model
# across harnesses by identical task universes in the per_run data).
MODEL_ALIASES = {
    "opus-4-8": "claude-opus-4-8",
    "sonnet-5": "claude-sonnet-5",
}


def normalize_model(raw):
    key = raw.strip().lower()
    for prefix in STRIP_MODEL_PREFIXES:
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    return MODEL_ALIASES.get(key, key)


# CSV "Effort" strings that denote the same effort level as "default" but a
# different cohort/image (the real distinguishing info lives in "Run").
def normalize_effort(raw):
    base = re.sub(r"\s*\(.*\)\s*$", "", raw.strip())
    return base or "default"


# (normalized_model, harness_label, effort, run_label) -> list of per-run
# JSONL filenames (basenames, under --per-run-dir) to source turns from.
# Built by hand-matching the CSV's own "Generation file" column against the
# per_run directory's actual filenames (see the commit this was introduced
# in) — no per_run file exists for several rows (opus-5/gpt-5.6-sol low/xhigh,
# the :v2-image run2/run3 pairs, gpt-6-astra); those entries simply have no
# turns figure.
TURNS_SOURCES = {
    ("claude-opus-4-8", "claude code", "default", "—"): ["claude-opus-4-8-claude-code-default-run1.jsonl"],
    ("claude-opus-5", "claude code", "default", "—"): ["aws-claude-opus-5-claude-code-default-run1.jsonl"],
    ("claude-sonnet-5", "claude code", "default", "—"): ["claude-sonnet-5-claude-code-default-run1.jsonl"],
    ("gpt-5.5", "codex", "default", "—"): ["gpt-5.5-codex-cli-default-run1.jsonl"],
    ("gpt-5.6-sol", "codex", "default", "—"): ["gpt-5.6-sol-codex-cli-default-run1.jsonl"],
    ("deepseek-v4-flash", "mini-swe", "default", "—"): ["deepseek-v4-flash-mini-swe-agent-default-run1.jsonl"],
    ("glm-5.2", "mini-swe", "default", "—"): ["fw-glm-5.2-mini-swe-agent-default-run1.jsonl"],
    ("gemini-3.1-pro-preview", "mini-swe", "default", "—"): ["gemini-3.1-pro-preview-mini-swe-agent-default-run1.jsonl"],
    ("gemini-3.5-flash-lite", "mini-swe", "default", "—"): ["gemini-3.5-flash-lite-mini-swe-agent-default-run1.jsonl"],
    ("gemini-3.6-flash", "mini-swe", "default", "—"): ["gemini-3.6-flash-mini-swe-agent-default-run1.jsonl"],
    ("gpt-5.5", "mini-swe", "default", "—"): ["gpt-5.5-mini-swe-agent-default-full942-run1.jsonl"],
    ("gpt-5.6-luna", "mini-swe", "default", "—"): ["gpt-5.6-luna-mini-swe-agent-default-run1.jsonl"],
    ("gpt-5.6-sol", "mini-swe", "default", "—"): ["gpt-5.6-sol-mini-swe-agent-default-run1.jsonl"],
    ("gpt-5.6-terra", "mini-swe", "default", "—"): ["gpt-5.6-terra-mini-swe-agent-default-run1.jsonl"],
    ("kimi-k2.7-code", "mini-swe", "default", "—"): ["kimi-k2.7-code-mini-swe-agent-default-run1.jsonl"],
    ("minimax-m2.5", "mini-swe", "default", "—"): ["minimax-m2.5-mini-swe-agent-default-run1.jsonl"],
    ("claude-opus-4-8", "mini-swe", "default", "—"): ["claude-opus-4-8-mini-swe-agent-default-full942-run1.jsonl"],
    ("claude-sonnet-5", "mini-swe", "default", "—"): ["sonnet-5-mini-swe-agent-default-run1.jsonl"],
    ("claude-opus-5", "mini-swe", "default", "—"): ["aws-claude-opus-5-5-mini-swe-agent-default-run1.jsonl"],
    ("gemini-3.1-pro-preview", "gemini-cli", "default", "—"): ["gemini-3.1-pro-preview-gemini-cli-default-run1.jsonl"],
    ("gemini-3.5-flash-lite", "gemini-cli", "default", "—"): ["gemini-3.5-flash-lite-gemini-cli-default-run1.jsonl"],
    ("gemini-3.6-flash", "gemini-cli", "default", "—"): ["gemini-3.6-flash-gemini-cli-default-run1.jsonl"],
    ("deepseek-v4-pro", "mini-swe", "default", "v2-base (3-rep mean)"): [
        "deepseek-v4-pro-mini-swe-agent-default-run1.jsonl",
        "deepseek-v4-pro-mini-swe-agent-default-run2.jsonl",
        "deepseek-v4-pro-mini-swe-agent-default-run3.jsonl",
    ],
    ("deepseek-v4-flash", "mini-swe", "default", "v2-base (3-rep mean)"): [
        "deepseek-v4-flash-mini-swe-agent-default-v2base-run1.jsonl",
        "deepseek-v4-flash-mini-swe-agent-default-v2base-run2.jsonl",
        "deepseek-v4-flash-mini-swe-agent-default-v2base-run3.jsonl",
    ],
    ("kimi-k3", "mini-swe", "default", "v2-base (3-rep mean)"): [
        "fw-kimi-k3-mini-swe-agent-default-run1.jsonl",
        "fw-kimi-k3-mini-swe-agent-default-run2.jsonl",
        "fw-kimi-k3-mini-swe-agent-default-run3.jsonl",
    ],
    ("gemini-3.6-flash", "gemini-cli", "high", "v2-base (2-rep mean)"): [
        "gemini-3.6-flash-gemini-cli-HIGH-v2base-run1.jsonl",
        "gemini-3.6-flash-gemini-cli-HIGH-v2base-run2.jsonl",
    ],
}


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


def load_csv_rows(csv_path):
    """Group results_all_runs_2026.csv rows by (model, harness, effort).
    Returns {key: [{run_label, rate, effort_raw}, ...]}. Uses the CSV's own
    "Resolve rate (/185, pruned) %" column directly (rather than recomputing
    from the resolved count) since that's the number the CSV itself reports
    as authoritative, including its own rounding for rows that are already a
    multi-rep mean."""
    groups = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            model = normalize_model(row["Model"])
            harness = HARNESS_LABELS[row["Harness"]]
            effort_raw = row["Effort"]
            effort = normalize_effort(effort_raw)
            run_label = row["Run"]
            rate = float(row["Resolve rate (/185, pruned) %"])
            key = (model, harness, effort)
            groups.setdefault(key, []).append({
                "run_label": run_label,
                "rate": rate,
                "effort_raw": effort_raw,
            })
    return groups


def load_turns(per_run_dir, filenames, task_ids):
    """task_id -> list of num_steps values (one per file/run) for the given
    per-run files, restricted to task_ids. Missing files are skipped with a
    warning (shouldn't happen; TURNS_SOURCES is hand-verified against the
    directory listing)."""
    per_task_turns = {}
    for fname in filenames:
        path = os.path.join(per_run_dir, fname)
        if not os.path.exists(path):
            print(f"[warn] turns source {fname} not found under --per-run-dir, skipping", file=sys.stderr)
            continue
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                tid = row["task_id"]
                if tid not in task_ids:
                    continue
                steps = row.get("num_steps")
                if steps is not None:
                    per_task_turns.setdefault(tid, []).append(steps)
    return per_task_turns


def build_entry(model, harness, effort, runs, per_run_dir, task_ids):
    """runs: list of CSV row-dicts for this (model, harness, effort) group,
    one per distinct run_label. Resolve rate/std come from the CSV's own
    percentages; turns comes from TURNS_SOURCES when a mapping exists for a
    given run."""
    run_rates = [r["rate"] for r in runs]
    resolve = statistics.fmean(run_rates)
    resolve_std = round(statistics.pstdev(run_rates), 2) if len(run_rates) > 1 else None

    # Per-task results[] rows are NOT emitted here: index.html treats any
    # results[] entry's absent `resolved` key as "attempted, not resolved"
    # (parseBool(undefined) -> false), so a turns-only row would silently
    # drag the computed resolve rate toward 0% and override the CSV-sourced
    # summary numbers below. Turns-only data has no business implying
    # anything about resolve rate, so this stays a summary-only entry
    # (index.html's `base.*` fallback path) with no per-task breakdown.
    per_task_turns = {}
    for r in runs:
        key = (model, harness, effort, r["run_label"])
        filenames = TURNS_SOURCES.get(key)
        if not filenames:
            continue
        for tid, vals in load_turns(per_run_dir, filenames, task_ids).items():
            per_task_turns.setdefault(tid, []).extend(vals)

    per_task_turns_mean = [statistics.fmean(vals) for vals in per_task_turns.values()]
    turns = round(statistics.fmean(per_task_turns_mean), 2) if per_task_turns_mean else None

    entry = {
        "model": model,
        "provider": guess_provider(model),
        "harness": harness,
        "effort": effort,
        "resolve": round(resolve, 2),
    }
    if resolve_std is not None:
        entry["resolve_std"] = resolve_std
    if turns is not None:
        entry["turns"] = turns
    if len(per_task_turns_mean) > 1:
        entry["turns_std"] = round(statistics.pstdev(per_task_turns_mean), 2)

    cohorts = sorted(set(r["effort_raw"] for r in runs))
    if len(cohorts) > 1 or (len(cohorts) == 1 and cohorts[0] != effort):
        entry["_suffix"] = "v2" if any("v2" in c for c in cohorts) else ""

    return entry


def build_tasks(task_ids, dataset_rows_by_id):
    seen = {}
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
        seen[tid] = task
    return list(seen.values())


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


def load_task_set(task_set_path):
    ids = set()
    with open(task_set_path) as f:
        for line in f:
            line = line.strip()
            if line:
                ids.add(json.loads(line)["instance_id"])
    return ids


def disambiguate_suffixed_entries(entries):
    """When two entries share (model, harness, effort) but come from
    different cohorts (e.g. the y2026 base run vs. the :v2-image reruns),
    index.html has no field to show that distinction, so the two rows would
    otherwise look identical except for their numbers. Append a marker to
    the model name (only for entries actually in collision)."""
    from collections import Counter
    keys = Counter((e["model"], e["harness"], e["effort"]) for e in entries)
    for e in entries:
        key = (e["model"], e["harness"], e["effort"])
        suffix = e.get("_suffix")
        if keys[key] > 1 and suffix:
            e["model"] = f"{e['model']} ({suffix})"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True,
                    help="Path to results_all_runs_2026.csv, the authoritative resolve-rate "
                         "source for the 185-task 2026 set")
    ap.add_argument("--per-run-dir", required=True,
                    help="Path to the Multi-SWE-Rebench experiments/analysis/cost/per_run "
                         "directory, used only to source turns/num_steps")
    ap.add_argument("--task-set", required=True,
                    help="Path to instances_2026_test.jsonl (185 rows) — defines the task "
                         "universe and restricts turns computation to this set")
    ap.add_argument("--dataset", default=None,
                    help="Path to instances.jsonl, used to enrich tasks[] with date/repo "
                         "where a task_id matches an instance_id (optional)")
    ap.add_argument("--out", default="swe-ristretto-eval.json",
                    help="Output path (default: swe-ristretto-eval.json)")
    ap.add_argument("--existing", default="swe-ristretto-eval.json",
                    help="Existing eval json to reuse benchmark/description/providers/news "
                         "from (default: swe-ristretto-eval.json)")
    args = ap.parse_args()

    existing = {}
    existing_path = Path(args.existing)
    if existing_path.exists():
        existing = json.loads(existing_path.read_text())

    dataset_rows_by_id = load_dataset_rows(args.dataset)
    task_ids = load_task_set(args.task_set)

    groups = load_csv_rows(args.csv)
    entries = []
    for (model, harness, effort), runs in sorted(groups.items()):
        entry = build_entry(model, harness, effort, runs, args.per_run_dir, task_ids)
        entries.append(entry)

    disambiguate_suffixed_entries(entries)
    for e in entries:
        e.pop("_suffix", None)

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
            "text": "Rebuilt from the canonical 185-task 2026 results (resolve rate and turns only).",
        }],
        "providers": existing.get("providers", {}),
        "tasks": tasks,
        "entries": entries,
    }

    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {len(entries)} entries, {len(tasks)} tasks -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
