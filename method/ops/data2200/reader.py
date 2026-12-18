import hashlib, json, math, struct
from pathlib import Path

SIZES = {"train": 2000, "val": 100, "test": 100}
C = ("c1", "c2", "c3", "c4", "c5")


def load_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def file_sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def state_sha(v):
    if not v or not all((math.isfinite(x) for x in v)):
        raise ValueError("invalid physical state")
    return hashlib.sha256(struct.pack("<%dd" % len(v), *v)).hexdigest()


def unique(rows, *names):
    table = {tuple((a[k] for k in names)): a for a in rows}
    if len(rows) != len(table):
        raise ValueError("duplicate row identifier")
    return table


class IntentDataset:

    def __init__(self, split, root=None):
        if split not in SIZES:
            raise ValueError("unknown split")
        self.root = Path(root or Path(__file__).resolve().parent)
        self.split = split
        self.home = self.root / split
        self.tasks = load_rows(self.home / "tasks.jsonl")
        self.cases = unique(load_rows(self.home / "conditions.jsonl"), "task", "condition")
        self.states = unique(load_rows(self.home / "states.jsonl"), "task", "repeat")
        self.checks = unique(load_rows(self.root / "audit" / (split + ".jsonl")), "task")
        n = SIZES[split]
        if (len(self.tasks), len(self.cases), len(self.states), len(self.checks)) != (
            n,
            5 * n,
            3 * n,
            n,
        ):
            raise ValueError("incomplete split")

    def __len__(self):
        return len(self.tasks)

    def get(self, idx, condition="c3", repeat=0):
        if not (0 <= idx < len(self.tasks) and condition in C and (repeat in (0, 1, 2))):
            raise IndexError("unknown case")
        item = self.tasks[idx]
        k = item["task"]
        case = self.cases[k, condition]
        spec = self.checks[k,]["preflight"][condition]
        s = self.states[k, repeat]
        vector = [s["state"][i] for i in spec["index"]]
        if state_sha(vector) != spec["checks"][repeat][0]:
            raise ValueError("state projection changed")
        f = self.home / case["bddl"]
        if file_sha(f) != case["sha256"]:
            raise ValueError("BDDL changed")
        live = case["present"]
        return dict(
            task=k,
            condition=condition,
            repeat=repeat,
            number=item["number"],
            instruction=case["utterance"],
            bddl=str(f),
            initial=vector,
            seed=s["seed"],
            reset=s["reset"],
            pose={k: p for (k, p) in item["physical"]["pose"].items() if k in live},
            horizon=item["horizon"],
            goals={a: g for (a, g) in zip("AB", item["goals"]) if g[1] in live},
            support=item["requires_support_test"],
            expected=case["expected"],
        )
