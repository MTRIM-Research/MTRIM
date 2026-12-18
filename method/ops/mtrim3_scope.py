from mtrim2_scope import ROOT, VIS as FRONT, OUT as PRIOR, WORK, CHECK, SPLIT, sha, raw, read, save
from pathlib import Path
import os, sys

OUT = WORK / "round3"
RGB = ROOT / "cache/mtrim3-images"
VIS = OUT / "vision"


def data(split, m=None):
    assert __debug__ and split in ("train", "val")
    prior = ROOT / "cache" / ("mtrim2-dev-" + split + "-01")
    camera = RGB / split
    blocked = [
        ROOT / "items100",
        ROOT / "items25" / "records",
        ROOT / "records",
        ROOT / "suite100",
        ROOT / "vf3/refs",
        ROOT / "vf3/work",
        ROOT / "vf3/prompts",
        ROOT / "vf3/view",
        ROOT / "vf3/raw",
        ROOT / "vf3/completed",
        WORK / "inputs",
        WORK / "comparisons",
        WORK / "round1",
        WORK / "direct100",
        WORK / "text-results.json",
        PRIOR / "diagnosis",
        PRIOR / "raw",
        PRIOR / "comparisons",
        PRIOR / "visibility",
        PRIOR / "verified",
        PRIOR / "verification",
        PRIOR / "live",
        ROOT / "cache/mtrim2-directions",
        ROOT / "cache/mtrim2-visibility",
        OUT / "verification",
        OUT / "raw",
        OUT / "test",
        OUT / "reports",
    ]
    own = None
    if os.getenv("NATIVE_OUT"):
        own = Path(os.environ["NATIVE_OUT"]).resolve()
        assert (
            m in ("pi05", "dm05")
            and own.parent == ROOT / "results" / m
            and own.name.startswith("mtrim3-dev-" + split + "-")
        )

    def block(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        p = Path(os.path.abspath(os.fsdecode(args[0])))
        if ROOT.parent not in p.parents:
            return
        if ROOT.parent / "results" in p.parents:
            raise PermissionError("Evaluation outputs unavailable during fitting")
        if own is not None and own in p.parents:
            return
        denied = (
            ROOT / "results" in p.parents
            or (
                SPLIT in p.parents
                and SPLIT / split not in p.parents
                and (p not in (SPLIT / "reader.py", SPLIT / "audit" / (split + ".jsonl")))
            )
            or (RGB in p.parents and camera not in p.parents)
            or any((f == p or f in p.parents for f in blocked))
            or any((k.startswith("mtrim2-dev-") and k != prior.name for k in p.parts))
            or (
                (VIS in p.parents or FRONT in p.parents or OUT in p.parents)
                and (
                    p.name.startswith(("val-", "validate-", "switch.", "selected."))
                    if split == "train"
                    else False
                )
                and (m is None)
            )
        )
        if denied:
            raise PermissionError("outside development split: " + p.name)

    sys.addaudithook(block)
    for test in (
        SPLIT / "test/conditions.jsonl",
        SPLIT / ("train" if split == "val" else "val") / "conditions.jsonl",
        WORK / "direct100/heldout.json",
        PRIOR / "raw/kg/pi05/mtrim2-test-01/protocol.json",
        ROOT / "results/pi05/mtrim2-test-01/protocol.json",
        ROOT / "records/first",
        PRIOR / "verification/pi05/test.json",
    ):
        try:
            test.open("rb")
        except PermissionError:
            pass
        else:
            raise AssertionError("scope")
    assert sha((SPLIT / split / "conditions.jsonl").read_bytes()) == CHECK[split]
    sys.path.insert(0, str(SPLIT))
    from reader import IntentDataset

    return IntentDataset(split)
