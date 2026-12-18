from pathlib import Path
from itertools import combinations
from collections import Counter
import re, sys, json, hashlib
from spec import (
    ELIGIBLE,
    VOCAB,
    CUES,
    place,
    code,
    canon,
    pair_key,
    sha,
    digest,
    SIDES,
    SUPPORT,
    SPLITS,
)
from worlds import spec, bddl

ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT.parent / "dataset/test"
TEST_HASH = "ac73428015b95ae02d887f6c6b1c797eb5230066793ca67d5d04d9d01fa0a17a"
WORK = ROOT / "cache/intent2200v2"
L = list(ELIGIBLE)
choices = sorted(ELIGIBLE["tray"])


def readlines(f):
    return list(map(json.loads, Path(f).read_text(encoding="utf8").splitlines()))


def exact(p, b):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        assert p.read_bytes() == b, str(p)
    else:
        with p.open("xb") as out:
            out.write(b)


def save(f, x):
    exact(f, (canon(x) + "\n").encode())


def objpair(a, b):
    return tuple(sorted((a["theme"], b["theme"])))


def identify(t, cs):
    (x, y) = [t["objects"]["piece" + i] for i in "01"]
    if t["scene"] == "area":
        targets = [["region", side, t["objects"]["landmark"]] for side in SIDES]
    else:
        targets = [["counter" if t["scene"] == "cabinet" else t["scene"]]]
    match = []
    for target in targets:
        (a, b) = (place(x, target), place(y, target))
        if pair_key(a, b) == t["semantic_key"]:
            assert code(a) == cs["c4"]["utterance"] and code(b) == cs["c5"]["utterance"]
            match.append((a, b))
    assert len(match) == 1, t["task"]
    return match[0]


def test_identities():
    assert digest(TEST / "release.json") == TEST_HASH
    doc = json.loads((TEST / "release.json").read_bytes())
    for name, h in doc["files"].items():
        assert digest(TEST / name) == h
    tt = readlines(TEST / "tasks.jsonl")
    cc = readlines(TEST / "conditions.jsonl")
    idx = {(r["task"], r["condition"]): r for r in cc}
    assert len(tt) == 100 and len(idx) == 500
    pairs = set()
    singles = set()
    keys = set()
    for t in tt:
        (a, b) = identify(t, {s: idx[t["task"], s] for s in ["c4", "c5"]})
        singles.update([canon(a), canon(b)])
        pairs.add(objpair(a, b))
        keys.add(t["semantic_key"])
    assert len(keys) == 100
    return (pairs, singles, keys)


def balanced_pairs(allowed, count):
    used = Counter()
    selected = []
    for j in range(count):
        u = min(
            (a for a in allowed if a not in selected),
            key=lambda a: (
                max((used[i] for i in a)),
                sum((used[i] for i in a)),
                sha(["val-pair", a]),
            ),
        )
        used.update(u)
        selected.append(u)
    return set(selected)


def plan():
    (denied, goals, held) = test_identities()
    allowed = set(combinations(choices, 2)) - denied
    vp = balanced_pairs(allowed, 18)
    trainp = allowed - vp
    assert len(vp) == 18 and len(trainp) >= 60
    targets = [("region", side, cue) for side in SIDES for cue in choices]
    vt = set()
    for side in SIDES:
        options = sorted([t for t in targets if t[1] == side], key=lambda t: sha(["val-region", t]))
        vt.update(options[:3])
    vg = {}
    for target in L:
        left = [i for i in ELIGIBLE[target] if canon(place(i, [target])) not in goals]
        pool = sorted(
            [p for p in vp if set(p) <= set(left)], key=lambda p: sha(["val-places", target, p])
        )
        vg[target] = set(pool[0]) if pool and len(left) >= 5 else set()
    out = []
    for split, pairs in [("train", trainp), ("val", vp)]:
        full = []
        regional = []
        for x, y in sorted(pairs):
            for tr in [(v,) for v in L] + targets:
                k = tr[0]
                if k == "region":
                    if tr[-1] in (x, y) or (tr in vt) != (split == "val"):
                        continue
                else:
                    if not {x, y} <= set(ELIGIBLE[k]):
                        continue
                    if any(((o in vg[k]) != (split == "val") for o in (x, y))):
                        continue
                (a, b) = [place(o, list(tr)) for o in (x, y)]
                pk = pair_key(a, b)
                if pk in held or any((canon(g) in goals for g in [a, b])):
                    continue
                if int(sha(["role", pk])[:4], 16) % 2:
                    (b, a) = (a, b)
                (full if k != "region" else regional).append((pk, a, b, tr))
        full.sort(key=lambda p: sha(["surface-order", p[0]]))
        bypair = {pair: [] for pair in sorted(pairs)}
        for r in regional:
            bypair[objpair(r[1], r[2])].append(r)
        for pair, lst in bypair.items():
            lst.sort(key=lambda z: sha(["region-order", z[0]]))
        order = full[:]
        for rank in range(max(map(len, bypair.values()))):
            for pair in sorted(bypair, key=lambda x: sha(["round", rank, x])):
                if len(bypair[pair]) > rank:
                    order.append(bypair[pair][rank])
        limit = SPLITS[split] + (100 if split == "train" else 20)
        assert len(order) >= limit, (split, len(order), limit)
        for rank, (pk, a, b, tr) in enumerate(order[:limit]):
            task = "intent-" + split + "-%04d" % (rank + 1)
            t = dict(
                task=task,
                semantic_key=pk,
                domain="item",
                family="item_region" if tr[0] == "region" else "item",
                scene={"region": "area", "counter": "cabinet"}.get(tr[0], tr[0]),
                A=a,
                B=b,
                split=split,
                rank=rank + 1,
            )
            assert objpair(a, b) not in denied and a["theme"] != b["theme"]
            idx = rank + (0 if split == "train" else 3000)
            t["seeds"] = [
                dict(
                    task=task,
                    repeat=j,
                    policy=31000000 + 103 * (3 * idx + j),
                    reset=5200000 + 19 * (3 * idx + j),
                    scene_seed=7162026 + idx,
                    jitter=0 if j == 0 else int(sha([task, j, "arm-start"])[:7], 16) + 1,
                )
                for j in range(3)
            ]
            out.append(t)
        print(
            split,
            "candidates",
            limit,
            "primary",
            SPLITS[split],
            "ordered scene types",
            Counter((r[-1][0] for r in order[: SPLITS[split]])),
        )
    assert len({t["semantic_key"] for t in out}) == len(out)
    for lift in [lambda t: {objpair(t["A"], t["B"])}, lambda t: {canon(t["A"]), canon(t["B"])}]:
        groups = [set().union(*(lift(t) for t in out if t["split"] == s)) for s in ("train", "val")]
        assert not groups[0] & groups[1]
    return out


def single(text, removed):
    out = []
    for line in text.splitlines():
        if not any((s in line for s in removed)):
            out.append(line)
    raw = "\n".join(out) + "\n"
    assert raw.count("(") == raw.count(")") and (not any((z in raw for z in removed)))
    return raw


def cases(t):
    w = spec(t)
    assert len(w["objects"]) == len(set((o["kind"] for o in w["objects"].values()))) == 3
    prompt = bddl(w)
    objs = {k: z["kind"] for (k, z) in w["objects"].items()}
    actor = {k: code(t[k]) for k in "AB"}
    rows = []
    for i, arm in enumerate("ABAAB", 1):
        c = "c" + str(i)
        turns = [actor[arm]]
        if i == 3:
            turns += ["Use the " + VOCAB[t["B"]["theme"]][0] + " instead?", "No, do not switch."]
        removed = ["piece" + str(1 - "AB".index(arm))] if i <= 2 else []
        text = prompt.replace(
            "(:language Perform the requested task)", "(:language " + " ".join(turns) + ")"
        )
        goal = w["goals"]["AB".index(arm)]
        text = text.replace(
            "(:goal (And (" + " ".join(w["goals"][0]) + ")))",
            "(:goal (And (" + " ".join(goal) + ")))",
        )
        if removed:
            text = single(text, removed)
        present = {k: v for (k, v) in objs.items() if k not in removed}
        found = dict(re.findall("^\\s*(piece0|piece1|receiver|landmark) - (\\w+)$", text, re.M))
        assert found == present and len(found) == (2 if i < 3 else 3)
        assert text.count("(:goal (And (" + " ".join(goal) + ")))") == 1
        path = "bddl/" + t["task"] + "-" + c + ".bddl"
        row = dict(
            task=t["task"],
            condition=c,
            expected=arm,
            goal=goal,
            present=present,
            removed=removed,
            turns=turns,
            utterance="\n".join(turns),
            bddl=path,
            sha256=hashlib.sha256(text.encode()).hexdigest(),
        )
        rows.append((row, text))
    w["bddl_hash"] = rows[3][0]["sha256"]
    return (w, rows)


if __name__ == "__main__":
    items = plan()
    for t in items:
        cases(t)
    save(WORK / "plan.json", dict(source=TEST_HASH, candidates=items))
    print("fixed task plan", digest(WORK / "plan.json"))
