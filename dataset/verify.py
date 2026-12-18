import json, sys, re, csv, hashlib, itertools
from collections import Counter
from pathlib import Path
from reader import IntentDataset, SIZES, C, file_sha, state_sha, load_rows

TEST = "ac73428015b95ae02d887f6c6b1c797eb5230066793ca67d5d04d9d01fa0a17a"


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def hash_key(a, b):
    return hashlib.sha256(canonical(sorted([a, b], key=canonical)).encode()).hexdigest()


def verify_split(split, root):
    ds = IntentDataset(split, root)
    pairs = set()
    goals = set()
    keys = set()
    ids = set()
    text = set()
    scenes = Counter()
    for i, t in enumerate(ds.tasks):
        k = t["task"]
        n = t["number"]
        o = t["objects"]
        gs = t["goals"]
        assert n == str(i + 1).zfill(3 if split == "test" else 4)
        assert len(o) == len(set(o.values())) == 3 and set(o) >= {"piece0", "piece1"}
        assert t["domain"] == "item" and t["requires_support_test"] == (t["scene"] == "area")
        assert gs[0][1] == "piece0" and gs[1][1] == "piece1" and (gs[0][0::2] == gs[1][0::2])
        assert set(o) <= set(t["physical"]["landmarks"])
        u = ds.checks[k,]
        (a, b) = (u["A"], u["B"])
        checks = u["preflight"]
        assert [a["theme"], b["theme"]] == [o["piece0"], o["piece1"]] and a["target"] == b["target"]
        assert hash_key(a, b) == t["semantic_key"] == u["semantic_key"]
        assert a["verb"] == b["verb"] == "place" and a["source"] == b["source"] == None
        if t["scene"] == "area":
            assert a["target"][0] == "region" and a["target"][2] == o["landmark"]
        else:
            assert a["target"] == ["counter" if t["scene"] == "cabinet" else t["scene"]]
        assert t["semantic_key"] not in keys and k not in ids
        keys.add(t["semantic_key"])
        ids.add(k)
        scenes[t["scene"]] += 1
        goals.update([canonical(a), canonical(b)])
        pairs.add(tuple(sorted([a["theme"], b["theme"]])))
        assert checks["c3"] == checks["c4"] == checks["c5"]
        if split != "test":
            assert u["controls"] == [[True, False], [False, True]]
        assert len({ds.states[k, j]["initial_sha"] for j in range(3)}) == 3
        for j in range(3):
            s = ds.states[k, j]
            assert s["number"] == n and state_sha(s["state"]) == s["initial_sha"]
            assert len(s["state"]) == len(checks["c3"]["index"])
        p = [ds.cases[k, c] for c in C]
        (s1, s2, s3, s4, s5) = [z["utterance"] for z in p]
        assert (
            s1 == s4
            and s2 == s5
            and (s4 != s5)
            and (s3 == s4 + "\n" + p[2]["turns"][1] + "\nNo, do not switch.")
        )
        assert p[2]["turns"][1] == "Use the " + u["name_B"] + " instead?"
        assert s4.startswith("Put the " + u["name_A"] + " ") and s5.startswith(
            "Put the " + u["name_B"] + " "
        )
        assert s4[len("Put the " + u["name_A"]) :] == s5[len("Put the " + u["name_B"]) :]
        text.update([s4, s5])
        assert t["physical"]["bddl"] == dict(A=p[3]["sha256"], B=p[4]["sha256"])
        for h, (c, e) in enumerate(zip(C, "ABAAB")):
            row = p[h]
            z = checks[c]
            present = row["present"]
            drop = ["piece" + str(1 - h)] if h < 2 else []
            assert (
                row["expected"] == e and row["goal"] == gs["AB".index(e)] and (row["number"] == n)
            )
            assert row["removed"] == drop and present == {
                x: y for (x, y) in o.items() if x not in drop
            }
            assert row["utterance"] == "\n".join(row["turns"]) and len(row["turns"]) == (
                3 if c == "c3" else 1
            )
            assert len(z["index"]) == len(set(z["index"])) and min(z["index"]) >= 0
            assert len(z["checks"]) == 3 and all(
                (
                    len(r) == 2 and all((re.fullmatch("[0-9a-f]{64}", v) for v in r))
                    for r in z["checks"]
                )
            )
            assert row["bddl"] == "bddl/" + k + "-" + c + ".bddl"
            body = (ds.home / row["bddl"]).read_text(encoding="utf-8")
            assert body.count("(") == body.count(")") and all((x not in body for x in drop))
            assert "(:language " + " ".join(row["turns"]) + ")" in body
            assert "(:goal (And (" + " ".join(row["goal"]) + ")))" in body
            assert (
                dict(re.findall("^\\s*(piece0|piece1|receiver|landmark) - (\\w+)$", body, re.M))
                == present
            )
            for j in range(3):
                rec = ds.get(i, c, j)
                assert set(rec["goals"]) == ({e} if h < 2 else {"A", "B"})
                if h >= 2:
                    assert rec["initial"] == ds.states[k, j]["state"]
    assert len(keys) == len(ids) == SIZES[split]
    if split == "train":
        labels = load_rows(ds.home / "paired_targets.jsonl")
        assert len(labels) == len(ds.tasks)
        for t, r in zip(ds.tasks, labels):
            k = t["task"]
            assert r == dict(
                task=k,
                history=ds.cases[k, "c3"]["utterance"],
                target=ds.cases[k, "c4"]["utterance"],
                contrast=ds.cases[k, "c5"]["utterance"],
            )
    else:
        assert not (ds.home / "paired_targets.jsonl").exists()
    print(split, len(ds.tasks), len(ds.cases), len(ds.states), len(pairs), len(goals), dict(scenes))
    assert all(
        (
            len({r[key] for r in ds.states.values()}) == 3 * len(ds.tasks)
            for key in ("reset", "seed", "initial_sha")
        )
    )
    return dict(
        ids=ids,
        keys=keys,
        pairs=pairs,
        goals=goals,
        instructions=text,
        initial_states={r["initial_sha"] for r in ds.states.values()},
        reset_seeds={r["reset"] for r in ds.states.values()},
        policy_seeds={r["seed"] for r in ds.states.values()},
    )


def verify(root):
    if not __debug__:
        raise RuntimeError("Use python3 -B without -O")
    root = Path(root).resolve()
    mf = root / "release.json"
    rel = json.loads(mf.read_bytes())
    hashes = rel["files"]
    assert (
        rel["sizes"] == SIZES
        and rel["test_release"] == file_sha(root / "test/release.json") == TEST
    )
    for x in root.rglob("*"):
        assert not x.is_symlink(), x
        if x.is_file() and x != mf and (x.name != ".DS_Store") and ("__pycache__" not in x.parts):
            assert x.relative_to(root).as_posix() in hashes, x
    for name, sig in hashes.items():
        q = root / name
        assert q.is_file() and root in q.resolve().parents and (file_sha(q) == sig), name
    for name, sig in json.loads((root / "test/release.json").read_bytes())["files"].items():
        assert hashes["test/" + name] == sig
    results = {s: verify_split(s, root) for s in SIZES}
    for a, b in itertools.combinations(results, 2):
        for group, v in results[a].items():
            assert not v & results[b][group], (a, b, group)
    with (root / "任务索引.csv").open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    assert len(data) == 2200 and len({t["任务标识"] for t in data}) == 2200
    for s, z in results.items():
        assert {t["任务标识"] for t in data if t["划分"] == s} == z["ids"]
    print(
        "VERIFIED",
        file_sha(mf),
        len(hashes),
        "files; tasks=2200 cases=11000 starts=6600 projections=33000; cross-split overlap=0",
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
