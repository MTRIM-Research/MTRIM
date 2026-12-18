import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
DATA = HOME / "dataset"
RECORDS = HOME / "results"
SOURCE = {
    "original.csv": "RQ1",
    "retries.csv": "RQ1",
    "incomplete_batch.csv": "RQ1",
    "instructions.csv": "RQ2",
    "language_validation.csv": "RQ2",
    "baselines.csv": "RQ2",
    "api_usage.csv": "RQ2",
    "ablation.csv": "RQ3",
    "episodes.csv": "RQ3",
    "points.csv": "RQ4",
    "point_cost.csv": "RQ4",
}
MODELS = ("pi05", "dm05", "g05", "molmo", "pi0fast", "jepa")
CONDITIONS = ("c1", "c2", "c3", "c4", "c5")
STATES = "ABXN"
BASES = ("recap", "rbya", "cag")


def text_digest(x):
    return hashlib.sha256(x.encode("utf-8")).hexdigest()


def rows(name):
    with (RECORDS / SOURCE[name] / "records" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def lines(p):
    with p.open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def key(r):
    return r["model"], int(r["task"]), int(r["start"])


def index(data, by=key):
    d = {by(r): r for r in data}
    if len(d) != len(data):
        raise ValueError("Duplicate key")
    return d


def lift(src, min_samples=3):
    return "".join(s for s in "AB" if int(src[s + "_consecutive"] or 0) >= min_samples) or "-"


def check_inputs():
    test = lines(DATA / "test" / "tasks.jsonl")
    instructions = index(
        lines(DATA / "test" / "conditions.jsonl"), lambda r: (int(r["number"]), r["condition"])
    )
    states = index(
        lines(DATA / "test" / "states.jsonl"), lambda r: (int(r["number"]), int(r["repeat"]) + 1)
    )
    text = index(rows("instructions.csv"), lambda r: (int(r["task"]), int(r["start"])))
    first = index(rows("original.csv"), lambda r: (*key(r), r["condition"]))
    arms = index(rows("ablation.csv"))
    ext = index(rows("baselines.csv"), lambda r: (*key(r), r["method"]))
    runs = index(rows("episodes.csv"), lambda r: (*key(r), r["arm"]))
    assert len(first) == 9000 and len(arms) == 1800 and len(ext) == 5400 and len(runs) == 3600
    assert len(test) == 100 and len(instructions) == 500 and len(text) == len(states) == 300
    cases = []
    for model in MODELS:
        for i, task in enumerate(test, 1):
            for start in range(1, 4):
                k = (model, i, start)
                a = arms[k]
                inp = text[i, start]
                c = {t: first[(*k, t)] for t in CONDITIONS}
                u = {t: r["actual"] for t, r in c.items()}
                assert all(v in STATES for v in u.values())
                for t, r in c.items():
                    ins = instructions[i, t]
                    assert (
                        r["instruction"] == ins["utterance"] and r["target"] == ins["expected"]
                    ), (k, t)
                    assert int(r["horizon"]) == task["horizon"] and r["original_id"] == task["task"]
                    assert lift(r) == r["lifted"] and len(r["trace_sha"]) == 64
                for h in ("ready_cam", "ready_wrist", "source", "ready_state"):
                    assert len({c[t][h] for t in ("c3", "c4", "c5")}) == 1, (k, h)
                assert c["c3"]["source"] == states[i, start]["initial_sha"] == a["initial"]
                assert a["original"] == u["c3"] and c["c3"]["trace_sha"] == a["original_trace"]
                assert inp["dialogue"] == c["c3"]["instruction"] == a["dialogue"]
                assert inp["rewrite"] == a["prediction"] == c["c4"]["instruction"]
                assert (
                    text_digest(a["dialogue"])
                    == a["dialogue_sha"]
                    == a["control_instruction_sha"]
                    == a["control_execution_sha"]
                )
                assert text_digest(a["prediction"]) == a["prediction_sha"]
                assert a["bddl_sha"] == instructions[i, "c3"]["sha256"]
                assert not any(
                    int(a[n])
                    for n in ("control_front_steps", "control_wrist_steps", "control_action_edits")
                )
                for arm in ("control", "full"):
                    t = runs[(*k, arm)]
                    assert (
                        t["instruction"]
                        == t["execution"]
                        == a["dialogue" if arm == "control" else "prediction"]
                    )
                    assert t["actual"] == a[arm] and t["trace"] == a[arm + "_trace"]
                for arm in BASES:
                    t = ext[(*k, arm)]
                    assert t["instruction"] == inp["dialogue" if arm == "cag" else arm]
                    assert t["first_c3"] == u["c3"] and t["first_trace"] == a["original_trace"]
                    assert t["start_hash"] == a["initial"]
                    u[arm] = t["actual"]
                u.update({k: a[k] for k in ("original", "rewrite", "full", "control")})
                assert all(v in STATES for v in u.values())
                cases.append(dict(model=model, task=i, start=start, raw=c, coverage=u["c3"], **u))
    return cases


def add_retries(cases):
    items = index(cases)
    counters = Counter()
    retries = rows("retries.csv")
    last = {}
    for r in sorted(retries, key=lambda x: (key(x), int(x["cycle"]))):
        k = key(r)
        case = items[k]
        assert case["model"] in ("pi0fast", "jepa") and case["coverage"] == "N"
        assert r["source"] == case["raw"]["c3"]["source"] and r["actual"] in STATES
        counters[k] += 1
        assert counters[k] == int(r["cycle"])
        case["coverage"] = r["actual"]
        if int(r["cycle"]) == 12:
            last[k[1:]] = r["trace_sha"]
    assert len(counters) == 484 and len(retries) == 2658
    interrupted = rows("incomplete_batch.csv")
    assert len(interrupted) == 192
    assert len(last) == 126 and last == {
        (int(r["task"]), int(r["start"])): r["trace_sha"]
        for r in interrupted
        if r["returned"] == "1"
    }
    return counters


def language():
    import sys

    sys.path.insert(0, str(HOME / "method" / "ops"))
    from mtrim100_data import dataset

    for split, n in [("train", 8000), ("val", 400)]:
        saved = lines(HOME / "method" / "language" / (split + ".jsonl"))
        actual = dataset(split)
        assert len(saved) == len(actual) == n
        assert [(r["input"], r["output"]) for r in actual] == [
            (r["input"], r["output"]) for r in saved
        ]
    validation = index(
        rows("language_validation.csv"), lambda r: (int(r["epoch"]), int(r["index"]))
    )
    assert len(validation) == 2000
    results = []
    for epoch in range(-1, 5):
        good = []
        for j, r in enumerate(saved):
            if epoch < 0:
                out = r["input"].splitlines()[0]
            else:
                rec = validation[epoch, j]
                assert rec["input_sha"] == text_digest(r["input"])
                assert rec["valid"] in {"0", "1"}
                out = rec["prediction"] if rec["valid"] == "1" else None
            good.append(int(out == r["output"]))
        results.append(
            {
                "model": (
                    "copy_first" if epoch == -1 else "unadapted" if epoch == 0 else f"epoch_{epoch}"
                ),
                "canonical_reject": sum(good[0::4]),
                "canonical_accept": sum(good[1::4]),
                "canonical_pairs": sum(a * b for a, b in zip(good[0::4], good[1::4])),
                "alternate_pairs": sum(a * b for a, b in zip(good[2::4], good[3::4])),
                "exact": sum(good),
                "inputs": len(good),
            }
        )
    return results
