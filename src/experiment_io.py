"""Portable full-precision CSV/JSON and compressed JSONL experiment storage."""

import csv
import gzip
import hashlib
import json
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Empty report: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_log(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def episodes(path):
    episode = []
    for row in read_log(path):
        if episode and row["game"] != episode[0]["game"]:
            yield episode
            episode = []
        episode.append(row)
    if episode:
        yield episode


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_fields(state):
    return dict(player_sum=state[0], dealer_showing=state[1], usable_ace=state[2])


def state_from(row):
    return int(row["player_sum"]), int(row["dealer_showing"]), str(row["usable_ace"]).lower() == "true"


def grid(extra=()):
    # Display grid only: no estimates are filled from game rules.
    return sorted(set((p, d, ace) for p in range(4, 22) for d in range(1, 11)
                      for ace in (False, True)) | set(extra))
