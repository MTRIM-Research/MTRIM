import collections, hashlib, os, sys, signal, traceback, time, multiprocessing as mp
from design import ROOT, WORK, cases, save, exact, digest, sha, json, canon, SPLITS, TEST_HASH
import physics3, native
import mujoco, numpy as np
from items100_sim import columns, make
from direct_inputs import qsha, validate_start
from spec import code

PLAN = "035dec08c4b1a3ae824f6eca81cf9a2899308b7793c19e251c11da7e814d348a"
CHECK = WORK / "checks"
AGENTS = ("A", "B", "A", "A", "B")


def validate(t):
    (w, cs) = cases(t)
    tag = t["task"]
    for spec, raw in cs:
        exact(WORK / spec["bddl"], raw.encode())
    exact(WORK / "scenes" / (tag + ".bddl"), cs[3][1].encode())
    body = physics3.make(w, t["seeds"], WORK)
    assert body["controls"] == [[True, False], [False, True]] and body["world"] == sha(w)
    assert [v["repeat"] for v in body["repetitions"]] == [0, 1, 2]
    seed = t["seeds"][0]["reset"]
    checks = {}
    master = None
    for off in (3, 4, 2, 0, 1):
        (r, text) = cs[off]
        c = r["condition"]
        a = r["expected"]
        assert a == AGENTS[off]
        e = make(WORK / r["bddl"], seed)
        try:
            names = columns(e)
            if master is None:
                master = names
            idx = [master.index(j) for j in names]
            if off >= 2:
                assert names == master
            inenv = set(e.env.objects_dict) | set(e.env.fixtures_dict)
            assert inenv == set(r["present"]) and len(inenv) == (2 if off < 2 else 3)
            assert set(r["removed"]) == set(w["objects"]) - inenv
            held = set(r["removed"])
            physical = dict(
                landmarks={n: p for (n, p) in body["landmarks"].items() if n not in held},
                pose=body["layout"]["fixture"],
                init=[],
                loads={},
                nearer=[],
            )
            goals = [r["goal"]] * 2 if off < 2 else w["goals"]
            initial = []
            for rep in body["repetitions"]:
                q = np.array(rep["settled"])[idx]
                initial.append(dict(state=q, initial_sha=qsha(q)))
            sample = dict(
                initial=initial,
                inputs={a: dict(goal=r["goal"])},
                goals=goals,
                physical=physical,
                requires_support_test=bool(w["zones"]),
            )
            controls = []
            for j, rep in enumerate(body["repetitions"]):
                if j:
                    e.seed(rep["reset"])
                    e.reset()
                native.setup(e, body["layout"])
                e.set_init_state(initial[j]["state"].copy())
                result = validate_start(e, sample, a, j)
                assert result["initial_sha"] == initial[j]["initial_sha"]
                assert not any(native.flags(e, native.goal_ids(sample)))
                controls.append([result["initial_sha"], result["landmarks_sha"]])
            checks[c] = dict(joints=sha(names), index=idx, checks=controls)
        finally:
            e.close()
    assert checks["c3"] == checks["c4"] == checks["c5"]
    return dict(
        layout=body["layout"]["fixture"],
        landmarks=body["landmarks"],
        starts=body["repetitions"],
        preflight=checks,
        layout_seed=body["layout_seed"],
        attempt=body["attempt"],
        controls=body["controls"],
        retries=body["rejected"],
    )


def alarms(signum, frame):
    raise TimeoutError("simulation timeout")


def one(t):
    key = t["task"]
    dest = CHECK / (key + ".json")
    if dest.exists():
        d = json.loads(dest.read_bytes())
        assert d["task"] == key and d["program"] == program and (d["plan"] == PLAN)
        return (key, d["valid"], d.get("reason", ""))
    record = dict(
        program=program,
        task=key,
        semantic_key=t["semantic_key"],
        plan=PLAN,
        engine=mujoco.__version__,
    )
    signal.signal(signal.SIGALRM, alarms)
    signal.alarm(160)
    try:
        record.update(data=validate(t), valid=True)
    except Exception as err:
        record.update(
            valid=False,
            reason=type(err).__name__ + ": " + str(err)[:430],
            trace=traceback.format_exc()[-1600:],
        )
    finally:
        signal.alarm(0)
    save(dest, record)
    return (key, record["valid"], record.get("reason", ""))


def fingerprint():
    return sha(
        {
            p.name: digest(p)
            for p in [
                ROOT / "ops/data2200" / f
                for f in [
                    "design.py",
                    "worlds.py",
                    "native.py",
                    "spec.py",
                    "physics3.py",
                    "preflight.py",
                ]
            ]
            + [ROOT / "ops/items100_sim.py", ROOT / "ops/direct_inputs.py"]
        }
    )


program = fingerprint()
if __name__ == "__main__":
    assert __debug__ and os.getenv("CUDA_VISIBLE_DEVICES") == ""
    assert digest(WORK / "plan.json") == PLAN
    t = json.loads((WORK / "plan.json").read_bytes())
    assert t["source"] == TEST_HASH and len(t["candidates"]) == 2220
    mode = sys.argv[1]
    width = int(sys.argv[2])
    assert 1 <= width <= 10
    tasks = t["candidates"]
    if mode == "pilot":
        tags = set()
        subset = []
        for a in tasks:
            key = (a["split"], tuple(a["A"]["target"][:2]))
            if key not in tags:
                subset.append(a)
                tags.add(key)
        tasks = subset
    elif mode == "primary":
        tasks = [a for a in tasks if a["rank"] <= SPLITS[a["split"]]]
    elif mode == "reserve":
        for s in ("train", "val"):
            assert all(
                (
                    (CHECK / (r["task"] + ".json")).is_file()
                    for r in tasks
                    if r["split"] == s and r["rank"] <= SPLITS[s]
                )
            )
        tasks = [a for a in tasks if a["rank"] > SPLITS[a["split"]]]
    else:
        raise ValueError(mode)
    print("CPU validation", mode, len(tasks), width, program, mujoco.__version__)
    good = 0
    with mp.get_context("fork").Pool(width, maxtasksperchild=20) as pool:
        for i, (k, ok, why) in enumerate(pool.imap_unordered(one, tasks), start=1):
            good += int(ok)
            if mode == "pilot" or not ok:
                print(i, k, ok, why[:170], flush=True)
            if i % 50 == 0:
                print("validated", i, "of", len(tasks), "pass", good, flush=True)
            if i >= 20 and good * 5 < i * 4:
                raise ValueError("Too many invalid scenes. Inspect before continuing.")
    print("completed", mode, len(tasks), "pass", good, flush=True)
