#!/usr/bin/env python3
"""Extract only agent-visible fields from the pinned SWE-bench dataset."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

DATASET_SHA256 = "a45b1fe4e2f0c8390b2b2938ac83e92ed5979000856808f3679c07812e9e6dcd"
MANIFEST = Path(__file__).with_name("tasks.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance_id")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("visible_json", type=Path)
    args = parser.parse_args()
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        tasks = {row["instance_id"]: row for row in csv.DictReader(stream)}
    if args.instance_id not in tasks:
        parser.error("Issue is outside the registered cohort")
    if sha256(args.dataset.read_bytes()).hexdigest() != DATASET_SHA256:
        raise ValueError("Dataset does not match the registered snapshot")
    import pyarrow.parquet as pq
    fields = ["instance_id", "base_commit", "problem_statement"]
    [row] = pq.read_table(args.dataset, columns=fields,
                         filters=[("instance_id", "=", args.instance_id)]).to_pylist()
    task = tasks[args.instance_id]
    if row["base_commit"] != task["base_commit"]:
        raise ValueError("Task base mismatch")
    with args.visible_json.open("x", encoding="utf-8") as stream:
        print(json.dumps(row, ensure_ascii=False), file=stream)
    print(task["task_image"])


if __name__ == "__main__":
    main()
