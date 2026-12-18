from pathlib import Path
import collections, csv, io, os, sys, json, hashlib
from design import (
    ROOT,
    TEST,
    TEST_HASH,
    WORK,
    SPLITS,
    code,
    digest,
    readlines,
    sha,
    canon,
    identify,
    test_identities,
    exact,
    save,
    cases,
    VOCAB,
)
from verify import verify, verify_split

HERE = Path(__file__).resolve().parent
C = ("c1", "c2", "c3", "c4", "c5")
PLAN = "035dec08c4b1a3ae824f6eca81cf9a2899308b7793c19e251c11da7e814d348a"
CODE = "09a1b288b5ae70022cbe8bf117305ee79bb9ef479778d59216a385e7bada7b04"


def verify_sources():
    inputs = [
        HERE / f
        for f in ["design.py", "worlds.py", "native.py", "spec.py", "physics3.py", "preflight.py"]
    ]
    inputs += [ROOT / "ops/items100_sim.py", ROOT / "ops/direct_inputs.py"]
    assert (
        sha({p.name: digest(p) for p in inputs})
        == "816d082625fc4888d2b1406db03b356018ac03b1a1b81d2e53d0d15e5d67e34e"
    )
    assert digest(WORK / "plan.json") == PLAN
    test_identities()


def lines(dest, rows):
    exact(dest, "".join((canon(x) + "\n" for x in rows)).encode("utf-8"))


def choose(split):
    n = SPLITS[split]
    plan = [
        t
        for t in json.loads((WORK / "plan.json").read_bytes())["candidates"]
        if t["split"] == split
    ]
    kept = []
    bad = []
    reserves = []
    replaced = []
    for rank, t in enumerate(plan, start=1):
        path = WORK / "checks" / (t["task"] + ".json")
        assert rank == t["rank"]
        if not path.is_file() and rank > n and (len(kept) >= n):
            break
        rec = json.loads(path.read_bytes())
        assert rec["task"] == t["task"] and rec["semantic_key"] == t["semantic_key"]
        assert rec["plan"] == PLAN and rec["program"] == CODE and (rec["engine"] == "3.2.3")
        if not rec["valid"]:
            assert (
                rec["reason"].startswith("ValueError:") and "positive control" in rec["reason"]
            ), (t["task"], rec["reason"])
            bad.append(dict(task=t["task"], reason="positive control", receipt=digest(path)))
            continue
        if len(kept) == n:
            continue
        assert rec["data"]["controls"] == [[True, False], [False, True]]
        if rank > n:
            reserves.append(t["task"])
        kept.append((t, rec["data"], digest(path)))
    assert len(kept) == n and len({z[0]["task"] for z in kept}) == n
    replaced = [v["task"] for v in bad if int(v["task"].split("-")[-1]) <= n]
    assert len(reserves) == len(replaced)
    return (kept, dict(invalid=bad, substitutions=dict(zip(replaced, reserves))))


def task_info(z, a, b, preflight, **meta):
    return dict(
        task=z["task"],
        semantic_key=z["semantic_key"],
        A=a,
        B=b,
        name_A=VOCAB[a["theme"]][0],
        name_B=VOCAB[b["theme"]][0],
        preflight=preflight,
        **meta
    )


def index_line(split, z, a, b, cc):
    return [
        split,
        z["number"],
        z["task"],
        VOCAB[a["theme"]][1],
        VOCAB[b["theme"]][1],
        code(a, 1),
        code(b, 1),
        z["scene"],
        *(v["utterance"] for v in cc),
        "A,B,A,A,B",
        z["semantic_key"],
    ]


def copy_test(dest, index):
    test_identities()
    for f in sorted(TEST.rglob("*")):
        assert not f.is_symlink()
        if f.is_file():
            exact(dest / "test" / f.relative_to(TEST), f.read_bytes())
    cc = {(q["task"], q["condition"]): q for q in readlines(TEST / "conditions.jsonl")}
    audits = []
    for item in readlines(TEST / "tasks.jsonl"):
        k = item["task"]
        rows = {c: cc[k, c] for c in C}
        (a, b) = identify(item, rows)
        files = list((ROOT / "cache").glob("item*checks-pi05/" + k + ".json"))
        assert len(files) == 1
        d = json.loads(files[0].read_bytes())
        assert d["task"] == k
        checks = {c: {f: v for (f, v) in d["manifest"][c].items() if f != "objects"} for c in C}
        audits.append(task_info(item, a, b, checks, scene_receipt=digest(files[0])))
        index.append(index_line("test", item, a, b, list(rows.values())))
    lines(dest / "audit/test.jsonl", audits)
    verify_split("test", dest)


def build_split(dest, split, index):
    tasks = []
    starts = []
    conditions = []
    audits = []
    samples = []
    base = dest / split
    (selected, audit) = choose(split)
    for rank, (t, physical, receipt) in enumerate(selected, start=1):
        num = "%04d" % rank
        k = t["task"]
        (w, rows) = cases(t)
        cc = []
        for r, raw in rows:
            exact(base / r["bddl"], raw.encode("utf-8"))
            cc.append(dict(r, number=num))
        obj = cc[2]["present"]
        state = dict(
            landmarks=physical["landmarks"],
            pose=physical["layout"],
            init=w["init"],
            loads=w["loads"],
            nearer=w["nearer"],
            bddl=dict(A=cc[3]["sha256"], B=cc[4]["sha256"]),
        )
        item = dict(
            number=num,
            task=k,
            objects=obj,
            semantic_key=t["semantic_key"],
            scene=t["scene"],
            goals=w["goals"],
            domain=t["domain"],
            horizon=w["horizon"],
            physical=state,
            requires_support_test=bool(w["zones"]),
        )
        for j, p in enumerate(physical["starts"]):
            assert p["task"] == k and p["repeat"] == j and (p["policy"] == t["seeds"][j]["policy"])
            starts.append(
                dict(
                    number=num,
                    task=k,
                    initial_sha=p["initial_sha"],
                    repeat=j,
                    reset=p["reset"],
                    seed=p["policy"],
                    state=p["settled"],
                )
            )
        tasks.append(item)
        conditions.extend(cc)
        audits.append(
            task_info(
                item,
                t["A"],
                t["B"],
                physical["preflight"],
                scene_receipt=receipt,
                layout_seed=physical["layout_seed"],
                attempt=physical["attempt"],
                controls=physical["controls"],
            )
        )
        index.append(index_line(split, item, t["A"], t["B"], cc))
        if split == "train":
            samples.append(
                dict(
                    task=k,
                    history=cc[2]["utterance"],
                    target=cc[3]["utterance"],
                    contrast=cc[4]["utterance"],
                )
            )
    lines(base / "tasks.jsonl", tasks)
    lines(base / "states.jsonl", starts)
    lines(base / "conditions.jsonl", conditions)
    lines(dest / "audit" / (split + ".jsonl"), audits)
    if split == "train":
        lines(base / "paired_targets.jsonl", samples)
    verify_split(split, dest)
    counts = collections.Counter((t["scene"] for t in tasks))
    return dict(audit, types=dict(counts))


def make(dest):
    verify_sources()
    index = [
        [
            "划分",
            "编号",
            "任务标识",
            "物品A",
            "物品B",
            "直接要求A",
            "直接要求B",
            "场景",
            "C1",
            "C2",
            "C3",
            "C4",
            "C5",
            "预期顺序",
            "语义标识",
        ]
    ]
    decisions = {s: build_split(dest, s, index) for s in ("train", "val")}
    copy_test(dest, index)
    io_csv = io.StringIO(newline="")
    csv.writer(io_csv).writerows(index)
    exact(dest / "任务索引.csv", io_csv.getvalue().encode("utf-8-sig"))
    save(
        dest / "audit/selection.json",
        dict(plan=PLAN, preflight_code=CODE, sim="LIBERO-PI / MuJoCo 3.2.3", splits=decisions),
    )
    for f in ("reader.py", "verify.py", "README.md"):
        exact(dest / f, (HERE / f).read_bytes())
    files = {
        p.relative_to(dest).as_posix(): digest(p)
        for p in sorted(dest.rglob("*"))
        if p.is_file() and p != dest / "release.json"
    }
    save(
        dest / "release.json",
        dict(
            version="intent2200-v1",
            sizes=SPLITS,
            conditions=5,
            repetitions=3,
            test_release=TEST_HASH,
            plan=PLAN,
            preflight_program=CODE,
            files=files,
        ),
    )
    verify(dest)
