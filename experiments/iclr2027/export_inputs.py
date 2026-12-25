"""Optional rebuild from a checkout of the pinned Hugging Face Parquet files."""

import argparse
import gzip
import json
from pathlib import Path

from dataset import INPUTS, SPLITS, check_content


def main():
    import pyarrow.parquet as parquet

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    for config, split in SPLITS:
        source = args.checkout / config / f"{split}-00000-of-00001.parquet"
        rows = parquet.read_table(source).to_pylist()
        check_content(rows, config, split)
        content = "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows
        )
        target = INPUTS / config / f"{split}.jsonl.gz"
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(gzip.compress(content.encode(), compresslevel=9, mtime=0))


if __name__ == "__main__":
    main()
