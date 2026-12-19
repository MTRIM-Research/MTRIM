import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOALS = ("G", "Y")
CAMERAS = ("front", "wrist")
MODES = ("dialogue", "rewrite", "mtrim")
REQUEST = "Point to the single object requested by the user. Read the entire request below and return exactly one 2D point.\n\n"
PREFIX = {"molmo": '<points coords="1 1 ', "r15": '<answer>[{"point_2d": ['}


def digest(a):
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()


def schedule():
    return [f"{layout}{n:02d}" for n in range(25) for layout in ("AB" if n % 2 == 0 else "BA")]


def order(n):
    a = n % 3
    return [(m, g, c) for m in MODES[a:] + MODES[:a]
            for g in (GOALS if n % 2 == 0 else GOALS[::-1])
            for c in (CAMERAS if (n // 2) % 2 == 0 else CAMERAS[::-1])]


def read_frames(tag):
    if tag not in schedule():
        raise KeyError(tag)
    out = {}
    for view in CAMERAS:
        with Image.open(HERE / "frames" / tag / (view + ".jpg")) as im:
            out[view] = np.asarray(im.convert("RGB")).copy()
    return out


def build(directory, base, device):
    import cv2
    import torch
    from method.mtrim import PointingViews, Rewriter

    if directory.exists():
        raise FileExistsError(directory)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(173)
    rewrite = Rewriter(weights=base, device=device)
    dialogue = json.loads((ROOT / "method/real/dialogues.json").read_bytes())
    commands = {g: {"dialogue": d, "command": rewrite(d)}
                for g, d in zip(GOALS, (dialogue[0], dialogue[2]))}
    del rewrite
    visual = PointingViews()
    directory.mkdir(parents=True)
    for tag in schedule():
        raw = read_frames(tag)
        both = {c: [] for c in CAMERAS}
        for g in GOALS:
            images, _, _ = visual.prepare(raw["front"], raw["wrist"],
                                          commands[g]["dialogue"], commands[g]["command"])
            for c in CAMERAS:
                both[c].append(images[c])
        (directory / tag).mkdir()
        with (directory / tag / "prepared.npz").open("xb") as dst:
            np.savez_compressed(dst, **{k: np.stack(v) for k, v in both.items()})
    (directory / "requests.json").write_text(json.dumps(commands, indent=2) + "\n", encoding="utf-8")


def examples(prepared):
    source = prepared if prepared is not None else HERE / "frames"
    requests = (prepared if prepared is not None else HERE) / "requests.json"
    commands = json.loads(requests.read_bytes())
    for n, tag in enumerate(schedule()):
        raw = read_frames(tag)
        raw["wrist"] = np.rot90(raw["wrist"]).copy()
        with np.load(source / tag / "prepared.npz", allow_pickle=False) as archive:
            transformed = {c: archive[c] for c in CAMERAS}
        for mode, goal, camera in order(n):
            text = commands[goal]["dialogue" if mode == "dialogue" else "command"]
            image = (transformed[camera][GOALS.index(goal)] if mode == "mtrim" else raw[camera])
            yield tag, mode, goal, camera, REQUEST + text, image


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    options = parser.parse_args()
    build(options.output, options.base, options.device)
