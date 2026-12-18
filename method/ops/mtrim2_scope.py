from pathlib import Path
import hashlib, os, sys, json
from mtrim100_data import ROOT, WORK, SPLIT, read, save, CHECK, raw, sha

OUT = WORK / "round2"
VIS = OUT / "vision"
RGB = ROOT / "cache/mtrim2-images"


def guard(split):
    assert __debug__ and split in ("train", "val")
    other = "val" if split == "train" else "train"
    blocked = [
        SPLIT / "test",
        SPLIT / other,
        SPLIT / "audit" / "test.jsonl",
        SPLIT / "audit" / (other + ".jsonl"),
        SPLIT / "任务索引.csv",
        SPLIT / "release.json",
        ROOT / "records",
        ROOT / "results",
        ROOT / "items100",
        ROOT / "suite100",
        ROOT / "items25" / "records",
        ROOT / "vf3/refs",
        ROOT / "vf3/work",
        ROOT / "vf3/prompts",
        ROOT / "vf3/view",
        ROOT / "vf3/raw",
        ROOT / "vf3/completed",
        WORK / "inputs",
        WORK / "comparisons",
        WORK / "direct100/heldout.json",
        WORK / "text-results.json",
        RGB / other,
    ]
    own = None
    if "NATIVE_OUT" in os.environ:
        own = Path(os.environ["NATIVE_OUT"]).resolve()
        assert own.parent == ROOT / "results/pi05" and own.name.startswith(
            "mtrim2-dev-" + split + "-"
        )

    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        f = Path(os.path.abspath(os.fsdecode(args[0])))
        if ROOT.parent not in f.parents:
            return
        if ROOT.parent / "results" in f.parents:
            raise PermissionError("Evaluation outputs unavailable during fitting")
        if own is not None and own in f.parents:
            return
        if any((z == f or z in f.parents for z in blocked)):
            raise PermissionError("unavailable development source: " + f.name)

    sys.addaudithook(audit)
    for p in (
        SPLIT / "test" / "conditions.jsonl",
        SPLIT / other / "conditions.jsonl",
        WORK / "direct100/heldout.json",
        ROOT / "vf3/prompts/mtrim.json",
    ):
        try:
            p.open("rb")
        except PermissionError:
            pass
        else:
            raise AssertionError("split guard")
    assert sha((SPLIT / split / "conditions.jsonl").read_bytes()) == CHECK[split]


def data(split):
    guard(split)
    sys.path.insert(0, str(SPLIT))
    from reader import IntentDataset

    return IntentDataset(split)


def vocab(d):
    assert d.split == "train"
    phrases = {}
    for t in d.tasks:
        msg = d.cases[t["task"], "c3"]["turns"][1]
        assert msg.startswith("Use ") and msg.endswith(" instead?")
        noun = msg[4:-9].strip().lower()
        assert noun.startswith("the ")
        obj = t["objects"]["piece1"]
        assert phrases.setdefault(obj, noun) == noun
    assert len(phrases) == len(set(phrases.values())) == 19
    labels = sorted(phrases)
    return dict(objects=labels, phrases=[phrases[k] for k in labels], source=CHECK["train"])


def as_case(d, i, cmd):
    item = d.tasks[i]
    key = item["task"]
    c = d.cases[key, "c3"]
    case = dict(c, key=key + "-c3", arm="A", kind="dual", text=cmd, scene=item["scene"])
    initial = []
    for j in range(3):
        a = d.get(i, "c3", j)
        meta = d.states[key, j]
        ck = d.checks[key,]["preflight"]["c3"]["checks"][j]
        assert ck[0] == meta["initial_sha"] and a["instruction"] == case["utterance"]
        initial.append(dict(meta, landmarks_sha=ck[1], source_sha=ck[0], state=a["initial"]))
    z = dict(instruction=cmd, condition="c3", goal=c["goal"], bddl=str(d.home / c["bddl"]))
    return dict(
        task=case["key"],
        case=case,
        inputs={"A": z},
        goals=item["goals"],
        physical=item["physical"],
        initial=initial,
        history_horizon=item["horizon"],
        requires_support_test=item["requires_support_test"],
        domain="item",
    )


if __name__ == "__main__":
    split = sys.argv[1]
    d = data(split)
    if split == "train":
        print(vocab(d)["phrases"])
    for i in range(len(d)):
        x = as_case(d, i, d.cases[d.tasks[i]["task"], "c3"]["turns"][0])
    print(split, len(d), "triples checked, other split blocked")
