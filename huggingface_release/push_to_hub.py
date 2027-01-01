#!/usr/bin/env python3
"""
Upload the SWE-Rebench-EJ release (this folder) to the Hugging Face Hub.

Prerequisites:
    pip install huggingface_hub
    huggingface-cli login          # or: export HF_TOKEN=...

Usage:
    python push_to_hub.py --repo-id <your-org>/SWE-Ristretto
    python push_to_hub.py --repo-id <your-org>/SWE-Ristretto --private
    python push_to_hub.py --repo-id <your-org>/SWE-Ristretto --dry-run

The HF dataset card lives in this folder's README.md (with the YAML frontmatter
required by the Hub: license, task_categories, configs pointing at
data/instances.jsonl). `huggingface_hub` reads it automatically.
"""

import argparse
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True,
                    help="Target HF dataset repo, e.g. 'your-org/SWE-Ristretto'")
    ap.add_argument("--private", action="store_true",
                    help="Create as a private dataset (default: public)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Validate the folder + show what would be pushed; don't upload")
    ap.add_argument("--commit-message", default="Initial SWE-Rebench-EJ release")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    jsonl = here / "data" / "instances.jsonl"
    card = here / "README.md"

    if not jsonl.exists():
        sys.exit(f"missing dataset file: {jsonl}")
    if not card.exists():
        sys.exit(f"missing dataset card: {card}")

    n_rows = sum(1 for line in jsonl.open() if line.strip())
    size_mb = jsonl.stat().st_size / (1024 * 1024)
    print(f"folder      : {here}")
    print(f"dataset     : {jsonl.name} ({n_rows} rows, {size_mb:.1f} MB)")
    print(f"card        : {card.name} ({card.stat().st_size} bytes)")
    print(f"target repo : {args.repo_id} ({'private' if args.private else 'public'})")

    if args.dry_run:
        print("\n[dry-run] not uploading.")
        return

    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError:
        sys.exit("Install huggingface_hub:  pip install huggingface_hub")

    api = HfApi()
    create_repo(args.repo_id, repo_type="dataset", private=args.private,
                exist_ok=True)
    print(f"\nuploading {here} -> {args.repo_id} ...")
    api.upload_folder(folder_path=str(here), repo_id=args.repo_id,
                      repo_type="dataset", commit_message=args.commit_message,
                      ignore_patterns=["push_to_hub.py", "__pycache__", ".DS_Store"])
    print(f"done: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
