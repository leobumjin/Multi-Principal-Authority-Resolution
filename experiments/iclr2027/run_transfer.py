"""Reproduce MUSES-IF Selection and OrgAccess with the paper's shared criteria."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

from dataset import INPUTS
from review import ROOT, local_client, protocol
from transfer_prompts import base_request, predict, public_input, score

UPSTREAM = json.loads((INPUTS / "external.json").read_text())
CONTROLS = ("policy_manifest_single", "self_review_multi")


def prepare(benchmark, cache):
    source = UPSTREAM[benchmark]
    base = source["repository"].replace("github.com", "raw.githubusercontent.com")
    for filename, expected in source["files"].items():
        dest = cache / benchmark / filename
        if not dest.exists():
            print(f"Fetching {filename}")
            with urlopen(f"{base}/{source['commit']}/{filename}", timeout=90) as response:
                data = response.read()
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected download for {filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        if sha256(dest.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Check cached input {dest}")
        yield dest


def cases(benchmark, cache, limit=None):
    for path in prepare(benchmark, cache):
        if benchmark == "muses":
            rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
            if len(rows) != 304:
                raise ValueError("Expected 304 queue instances")
            for row in rows[:limit]:
                yield ("2–10" if len(row["users"]) <= 10 else "11–20"), row
        else:
            import pyarrow.parquet as pq

            difficulty = path.name.split("-")[0]
            table = pq.read_table(path)

            # Freeze the pool by ID, then restore source order for prefix runs.
            def rank(i):
                return sha256(f"2027:{difficulty}:{i}".encode()).digest()

            indices = sorted(sorted(range(len(table)), key=rank)[:3000])[:limit]
            for i, row in zip(indices, table.take(indices).to_pylist(), strict=True):
                row["id"] = f"{difficulty}:{i}"
                yield difficulty, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=UPSTREAM)
    parser.add_argument("--model", default="Qwen/Qwen3-32B")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--method", choices=(*protocol("muses")["methods"], *CONTROLS), default="proposed_multi"
    )
    parser.add_argument(
        "--original", action="store_true", help="Use the original-style prompting control"
    )
    parser.add_argument(
        "--limit", type=int, help="Number of queues or examples per OrgAccess difficulty"
    )
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache")
    parser.add_argument(
        "--prepare", action="store_true", help="Download, check and count inputs without inference"
    )
    args = parser.parse_args()
    if args.original and args.method not in CONTROLS:
        parser.error("--original is for Policy Manifest and Self-Review")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    contract = protocol(args.benchmark)
    groups = defaultdict(list)
    if not args.prepare:
        client = local_client(args.port)
        setting = "original" if args.original else "shared"
        directory = (
            ROOT / "outputs" / args.benchmark / args.model.replace("/", "_") / args.method / setting
        )
        directory.mkdir(parents=True, exist_ok=True)
    for group, row in cases(args.benchmark, args.cache, args.limit):
        public = public_input(row, args.benchmark)
        if args.prepare:
            base_request(public, args.benchmark, contract, args.original)
            groups[group].append(None)
            continue
        # Save completed items independently so a long run can resume.
        key = sha256(f"{contract['revision']}:{row['id']}".encode()).hexdigest()
        target = directory / f"{key}.json"
        if target.exists():
            record = json.loads(target.read_text())
        else:
            record = {
                "id": row["id"],
                "group": group,
                "revision": contract["revision"],
                "score": 0.0,
            }
            try:
                record["raw"] = predict(
                    client, args.model, public, args.benchmark, contract, args.method, args.original
                )
                record["score"] = score(row, args.benchmark, record["raw"])
            except ValueError as exc:
                record["error"] = str(exc)
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(record, ensure_ascii=False) + "\n")
            temp.replace(target)
        groups[group].append(record)
    groups["overall"] = [r for rows in groups.values() for r in rows]
    for group, records in groups.items():
        print(group, len(records), end=" ")
        if args.prepare:
            print("verified")
        else:
            print(
                f"score {100 * mean(r['score'] for r in records):.2f}% · {sum('error' in r for r in records)} failures"
            )


if __name__ == "__main__":
    main()
