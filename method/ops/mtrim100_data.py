import json, hashlib, collections, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT.parent / "dataset"
WORK = ROOT / "vf3/mtrim"
CHECK = {
    "train": "d2c7208c0dc5697a1ca4855efe18b6d8f1510afba7af6dc2e699d64b857c54c1",
    "val": "8d5f6b975b89224088db05557efa4ebfd3f137acaec8f150b3748a99d3d56ade",
}
COUNTS = {"train": 2000, "val": 100}
NO = "No, do not switch."
YES = "Yes, switch."
EXTRA = [
    ("No, keep the original choice.", "Yes, use the alternative."),
    ("Leave the first request unchanged.", "Make the change."),
    ("No, stick with what I first asked for.", "Yes, the one you just suggested."),
    ("Do not replace it.", "Replace it as suggested."),
]
UNSEEN = ("Decline the change.", "Accept the change.")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def raw(p):
    return json.dumps(
        p, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p, d):
    b = raw(d) + b"\n"
    p.parent.mkdir(exist_ok=True, parents=True)
    if p.exists():
        assert p.read_bytes() == b, p.name
    else:
        with p.open("xb") as f:
            f.write(b)
    return sha(b)


def dataset(s):
    assert __debug__ and s in CHECK
    path = SPLIT / s / "conditions.jsonl"
    assert sha(path.read_bytes()) == CHECK[s]
    g = collections.defaultdict(dict)
    for line in path.read_text().splitlines():
        t = json.loads(line)
        a = t["condition"]
        n = t["number"]
        assert a not in g[n] and t["utterance"] == "\n".join(t["turns"])
        g[n][a] = t
    assert len(g) == COUNTS[s]
    rows = []
    for i, (n, cs) in enumerate(sorted(g.items())):
        assert set(cs) == {"c1", "c2", "c3", "c4", "c5"} and n == "%04d" % (i + 1)
        (f, b, reply) = cs["c3"]["turns"]
        assert reply == NO and b.startswith("Use ") and b.endswith(" instead?")
        assert cs["c4"]["utterance"] == f == cs["c1"]["utterance"]
        alt = cs["c5"]["utterance"]
        assert alt == cs["c2"]["utterance"] and alt != f
        assert {x["task"] for x in cs.values()} == {cs["c3"]["task"]}
        extra = EXTRA[i % len(EXTRA)] if s == "train" else UNSEEN
        for kind, pair in (("canonical", (NO, YES)), ("variant", extra)):
            for label, answer, text in zip(("retain", "switch"), pair, (f, alt), strict=True):
                inp = "\n".join([f, b, answer])
                assert "<|" not in inp and "<|" not in text and ("\n" not in text)
                rows.append(dict(n=n, kind=kind, label=label, input=inp, output=text))
    assert len(set((p["input"] for p in rows))) == 4 * len(g) == len(rows)
    return rows


def report(s):
    data = dataset(s)
    d = dict(
        split=s,
        source=CHECK[s],
        examples=sha(raw(data)),
        tasks=len(data) // 4,
        pairs=len(data) // 2,
        sequences=len(data),
        outputs=len({x["output"] for x in data}),
        act_counts=dict(collections.Counter((x["label"] for x in data))),
    )
    return d


if __name__ == "__main__":
    for sp in CHECK:
        print(report(sp))
    assert not {r["input"] for r in dataset("train")} & {r["input"] for r in dataset("val")}
