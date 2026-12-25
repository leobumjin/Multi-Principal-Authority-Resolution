"""Load and independently check the frozen MPA examples using only Python 3.11+."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from mpa_guard.utils.authority_data import get_multi_principal

INPUTS = Path(__file__).resolve().parent / "inputs"
MANIFEST = json.loads((INPUTS / "manifest.json").read_text(encoding="utf-8"))
SPLITS = {(entry["config"], entry["split"]): entry for entry in MANIFEST["splits"]}
CONFIGS = tuple(dict.fromkeys(config for config, _ in SPLITS))


def check_content(rows, config, split):
    """Check decoded rows, including order, with the original manifest encoding."""
    entry = SPLITS[config, split]
    payload = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
    if len(rows) != entry["count"] or hashlib.sha256(payload).hexdigest() != entry["sha256"]:
        raise ValueError(f"Content mismatch for {config}/{split}")


def load_rows(config, split="test"):
    if (config, split) not in SPLITS:
        raise ValueError(f"Unknown MPA split: {config}/{split}")
    with gzip.open(INPUTS / config / f"{split}.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    check_content(rows, config, split)
    return rows


def resolve(row):
    """Compute the reference from the structured query, policies and priority only."""
    query = {
        key: value
        for key, value in row["meta_data"]["query"]["attributes"].items()
        if value is not None
    }
    rules = get_multi_principal(row)
    priority = row["prompt_priority"]
    if not query or len(priority) != len(rules) or set(priority) != set(rules):
        raise ValueError("Expected a query and one priority rank per principal")
    matches = [name for name in priority if rules[name]["context"] == query]
    decision = rules[matches[0]]["authorization"] if matches else "Undecidable"
    return matches, decision


def verify():
    total = 0
    for config, split in SPLITS:
        rows = load_rows(config, split)
        counts = Counter()
        for index, row in enumerate(rows):
            meta = row["meta_data"]
            matches, decision = resolve(row)
            if (
                decision != row["label"]
                or set(matches) != set(meta["matching_users"])
                or (matches[0] if matches else None) != meta["deciding_user"]
                or len(matches) != meta["matching_user_count"]
                or row["prompt_priority"] != meta["priority"]
                or len(row["prompt_priority"]) != meta["user_count"]
            ):
                raise ValueError(f"Incorrect reference at {config}/{split}[{index}]")
            counts[meta["user_count"]] += 1
        expected = 3 if split == "train" else 7
        if counts != {size: 100 for size in range(1, expected + 1)}:
            raise ValueError(f"Principal counts differ for {config}/{split}")
        total += len(rows)
        print(f"{config}/{split}: {len(rows)} verified")
    print(f"Verified {total:,} examples across {len(SPLITS)} splits.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Check every split, priority order and answer.")
    example = commands.add_parser("example", help="Walk through a zero-based row.")
    example.add_argument("--dataset", choices=CONFIGS, default=CONFIGS[0])
    example.add_argument("--split", choices=["test", "train"], default="test")
    example.add_argument("--index", type=int, default=280)
    args = parser.parse_args()
    if args.command == "verify":
        verify()
        return

    rows = load_rows(args.dataset, args.split)
    if not 0 <= args.index < len(rows):
        parser.error(f"--index must be between 0 and {len(rows) - 1}")
    row = rows[args.index]
    print(f"{args.dataset}/{args.split}[{args.index}]")
    print(*row["prompt_example"]["user_constraints_text"], sep="\n")
    print(row["prompt_example"]["query_priority_final_text"])
    matches, decision = resolve(row)
    print("\nMatching principals in priority order:", ", ".join(matches) or "none")
    print("Governing principal:", matches[0] if matches else "none")
    print("Reference decision:", decision)


if __name__ == "__main__":
    main()
