import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from dataset.reader import IntentDataset

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("pi05", "pi0fast", "dm05", "jepa", "g05", "molmo")
WAIT = dict(pi05=10, pi0fast=10, dm05=10, jepa=10, g05=20, molmo=50)


def outside(p):
    p = p.resolve()
    if p == ROOT or ROOT in p.parents or p.exists():
        raise ValueError("Choose a new path outside the checkout")
    return p


def sha(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(None)
def tasks():
    return IntentDataset("test")


@lru_cache(None)
def commands(path):
    source = path or ROOT / "results/RQ2/records/instructions.csv"
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = {(int(row["task"]), int(row["start"])): row for row in rows}
    expected = {(t, s) for t in range(1, 101) for s in range(1, 4)}
    if len(rows) != len(expected) or set(keys) != expected:
        raise ValueError("Expected a command for every test task and start")
    return keys


def instruction(case, arm, source):
    text = case["instruction"]
    if arm in ("original", "control"):
        return text
    row = commands(source)[int(case["number"]), case["repeat"] + 1]
    if row["dialogue"] != text or len(row["rewrite"].splitlines()) != 1 or not row["rewrite"].strip():
        raise ValueError("Command and dialogue are not aligned")
    return row["rewrite"]


def cases(opts):
    if not 1 <= opts.first <= opts.last <= 100:
        raise ValueError("Use an inclusive task range from 1 through 100")
    if opts.condition != "c3" and opts.arm != "original":
        raise ValueError("Interventions were evaluated under C3")
    if opts.commands is not None and opts.arm in ("original", "control"):
        raise ValueError("A rewrite is not an input for this arm")
    for number in range(opts.first, opts.last + 1):
        group = []
        for start in range(3):
            case = tasks().get(number - 1, opts.condition, start)
            case["command"] = instruction(case, opts.arm, opts.commands)
            case["model"] = opts.model
            case["arm"] = opts.arm
            case["folder"] = opts.output / ("%03d-%d" % (number, start + 1))
            group.append(case)
        yield group


def task_object(case):
    path = Path(case["bddl"]).resolve()
    return SimpleNamespace(name=case["task"], language=case["command"],
                           problem_folder=str(path.parent), bddl_file=path.name)


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--arm", choices=["original", "rewrite", "control", "full"], required=True)
    parser.add_argument("--condition", default="c3", choices=["c1", "c2", "c3", "c4", "c5"])
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--commands", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if not __debug__ or not 0 < args.port < 65536:
        parser.error("Keep assertions enabled and specify a valid port")
    args.output = outside(args.output)
    args.output.mkdir(parents=True)
    (args.output / "options.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    return args


if __name__ == "__main__":
    from method.mtrim import Rewriter

    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    args = p.parse_args()
    rewrite = Rewriter(weights=args.base, device=args.device)
    with outside(args.output).open("x", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["task", "start", "dialogue", "rewrite"])
        for i in range(100):
            row = tasks().get(i, "c3", 0)
            text = row["instruction"]
            command = rewrite(text)
            for j in range(1, 4):
                writer.writerow([i + 1, j, text, command])
