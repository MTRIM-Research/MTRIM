import argparse
import csv
import itertools
import json
from pathlib import Path
import sys

from replication.real.inputs import CAMERAS, GOALS, MODES, schedule

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
from pointing import maps
from readout import point
from reference import VAL


def label(r):
    status, xy, _ = point(r["model"], r["prefix"] + r["continuation"], r["width"], r["height"])
    if status != "point":
        return status
    mask, _, _ = maps(r["layout"], r["camera"], r["goal"])
    if mask.shape != (r["height"], r["width"]):
        raise ValueError("Orientation or frame size differs")
    x, y = xy
    value = mask[y, x]
    return "hit" if value == VAL[r["goal"]] else "other" if value else "background"


def score(source, output):
    records = {}
    model = None
    for line in source.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if model is None:
            model = r["model"]
        k = r["method"], r["observation"], r["goal"], r["camera"]
        if model != r["model"] or k in records or r["layout"] != r["observation"][0]:
            raise ValueError(k)
        records[k] = label(r)
    keys = set(itertools.product(MODES, schedule(), GOALS, CAMERAS))
    if keys != set(records):
        raise ValueError("Expected exactly one prediction per model input")
    with output.open("x", encoding="utf-8", newline="") as f:
        dest = csv.writer(f, lineterminator="\n")
        dest.writerow(["model", "method", "observation", "goal", "front", "wrist", "decision"])
        for method, tag, goal in itertools.product(MODES, schedule(), GOALS):
            labels = [records[method, tag, goal, c] for c in CAMERAS]
            if set(labels) - {"hit", "other", "background"}:
                decision = "invalid"
            elif labels == ["hit", "hit"]:
                decision = "both"
            elif "other" in labels:
                decision = "wrong"
            else:
                decision = "background_only"
            dest.writerow([model, method, tag, goal, *labels, decision])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score(args.input, args.output)
