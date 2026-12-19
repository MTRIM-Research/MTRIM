import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent


def load(model, task, start, condition, method, cycle=0):
    if model not in {"dm05", "g05", "jepa", "molmo", "pi05", "pi0fast"}:
        raise KeyError(model)
    base = ROOT / model
    with (base / "trials.csv").open(encoding="utf-8", newline="") as stream:
        matches = [
            r for r in csv.DictReader(stream)
            if (r["model"], int(r["task"]), int(r["start"]), r["condition"],
                r["method"], int(r["cycle"])) == (model, task, start, condition, method, cycle)
        ]
    if len(matches) != 1:
        raise KeyError((model, task, start, condition, method, cycle))
    row = matches[0]
    package = (base / row["package"]).resolve()
    if package.parent != base:
        raise ValueError("Unexpected package path")
    with ZipFile(package) as archive:
        data = archive.read(row["trace_sha"] + ".npz")
    if sha256(data).hexdigest() != row["trace_sha"]:
        raise ValueError("Trajectory checksum mismatch")
    with np.load(BytesIO(data), allow_pickle=False) as arrays:
        return row, {k: arrays[k] for k in ("state", "action", "flags", "done")}
