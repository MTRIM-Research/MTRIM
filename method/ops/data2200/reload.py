import os, sys, hashlib, json, collections, multiprocessing as mp
from pathlib import Path
import numpy as np
import mujoco
import native
from items100_sim import make, columns
from direct_inputs import validate_start, qsha, exclusive

base = Path(__file__).resolve().parents[2]
data = base.parent / "dataset"
sys.path.insert(0, str(data))
from reader import IntentDataset, C, file_sha


def encoded(v):
    return hashlib.sha256(
        json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def test(row):
    (split, i) = row
    d = sets[split]
    t = d.tasks[i]
    k = t["task"]
    z = d.checks[k,]
    rec = []
    maximum = 0
    whole = None
    for c in ("c4", "c3", "c5", "c1", "c2"):
        cases = [d.get(i, c, j) for j in range(3)]
        r = d.cases[k, c]
        a = r["expected"]
        hold = r["removed"]
        e = make(cases[0]["bddl"], cases[0]["reset"])
        try:
            cols = columns(e)
            if whole is None:
                whole = cols
            check = z["preflight"][c]
            assert (
                encoded(cols) == check["joints"]
                and [whole.index(f) for f in cols] == check["index"]
            )
            assert set(e.env.objects_dict) | set(e.env.fixtures_dict) == set(r["present"])
            physical = dict(
                t["physical"],
                landmarks={n: v for (n, v) in t["physical"]["landmarks"].items() if n not in hold},
                pose=cases[0]["pose"],
            )
            sample = dict(
                initial=[dict(state=x["initial"], initial_sha=qsha(x["initial"])) for x in cases],
                inputs={a: dict(goal=r["goal"])},
                physical=physical,
                requires_support_test=t["requires_support_test"],
                goals=[r["goal"]] * 2 if hold else t["goals"],
            )
            for j, row in enumerate(cases):
                if j:
                    e.seed(row["reset"])
                    e.reset()
                native.setup(e, dict(fixture=row["pose"]))
                e.set_init_state(np.asarray(row["initial"], dtype=np.float64))
                result = validate_start(e, sample, a, j)
                assert [result["initial_sha"], result["landmarks_sha"]] == check["checks"][j], (
                    k,
                    c,
                    j,
                )
                maximum = max(maximum, result["max_displacement_m"])
                rec.append([c, j, result["initial_sha"], result["landmarks_sha"]])
        finally:
            e.close()
    return dict(split=split, task=k, n=len(rec), check=encoded(rec), max_distance_m=maximum)


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    sig = sys.argv[1]
    tag = sys.argv[2]
    assert tag.isalnum()
    assert file_sha(data / "release.json") == sig
    sets = {s: IntentDataset(s, data) for s in ("test", "train", "val")}
    tasks = []
    for split, d in sets.items():
        seen = set()
        for i, t in enumerate(d.tasks):
            if split == "test" or t["scene"] not in seen:
                tasks.append((split, i))
            seen.add(t["scene"])
    assert len(tasks) == 116
    out = []
    with mp.get_context("fork").Pool(3, maxtasksperchild=12) as pool:
        for i, v in enumerate(pool.imap_unordered(test, tasks)):
            out.append(v)
            if i % 10 == 0:
                print(i + 1, v["task"])
    assert sum((x["n"] for x in out if x["split"] == "test")) == 1500
    rec = dict(
        release=sig,
        tests=100,
        train_scenes=9,
        val_scenes=7,
        model_calls=0,
        engine=mujoco.__version__,
        program=file_sha(Path(__file__)),
        rows=sorted(out, key=lambda r: r["task"]),
    )
    exclusive(base / "receipts" / ("intent2200-reload-" + tag + ".json"), rec)
    print(
        "CPU only",
        len(out),
        sum((z["n"] for z in out)),
        "ok",
        max((x["max_distance_m"] for x in out)),
    )
