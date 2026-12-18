from pathlib import Path
import hashlib, sys, os
from PIL import Image
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent
ARCH = ROOT / "sources"
OLD = "dualbox-20261216-1514/"
WALL = "cameras-20261202T"
YF = [[351, 383], [406, 378], [421, 421], [399, 479], [335, 479], [346, 418]]
GF = [[328, 325], [375, 327], [378, 353], [374, 382], [351, 383], [345, 418], [322, 417]]


def entry(path, sha, cam, y=(), g=()):
    return dict(path=path, sha=sha, cam=cam, y=y, g=g)


TRAIN = {
    "f3": entry(
        OLD + "survey1/observe3-fixed.jpg",
        "6193d0b73c8e1ae45df49113e8df596894c26474628f04d557f4f7ba1f027de5",
        "front",
        YF,
        GF,
    ),
    "f5": entry(
        OLD + "survey1/observe5-fixed.jpg",
        "48ed75081e5e2109b388c67668811f4737d53b29345887c411fea1f5b6063d90",
        "front",
        YF,
        [
            [328, 348],
            [355, 363],
            [364, 359],
            [367, 344],
            [365, 326],
            [375, 327],
            [378, 354],
            [374, 382],
            [351, 383],
            [345, 418],
            [322, 417],
        ],
    ),
    "wa": entry(
        OLD + "actual1/input-handeye.jpg",
        "93622baf3db86fdbed8546fda8765b0ff504c5095ddbe6b6a54e5565ceba0b7d",
        "wrist",
        [[339, 358], [390, 335], [552, 479], [448, 479], [370, 374]],
        [[180, 0], [609, 0], [618, 89], [601, 233], [364, 325], [352, 322], [193, 168]],
    ),
    "w3": entry(
        OLD + "survey1/observe3-handeye.jpg",
        "37a52445c7ba6835456bb74258ae789e279173343d5d07c3a61d4d5b0d10b329",
        "wrist",
        [[[95, 402], [171, 375], [108, 445]], [[233, 420], [308, 479], [231, 479]]],
        [[50, 97], [136, 88], [200, 83], [262, 88], [316, 102], [297, 283], [133, 316], [44, 221]],
    ),
    "w5": entry(
        OLD + "survey1/observe5-handeye.jpg",
        "a5a29ca09598e925e27accf1c4e16fe82dd77b1c411defc121d3eb27e079b111",
        "wrist",
        [
            [0, 198],
            [31, 145],
            [209, 135],
            [226, 140],
            [226, 163],
            [236, 147],
            [301, 232],
            [258, 330],
            [247, 325],
            [235, 326],
            [194, 355],
            [74, 307],
            [0, 254],
        ],
    ),
    "w6": entry(
        OLD + "survey1/observe6-handeye.jpg",
        "6e1a9a213461e11d1145ccbf2d0aa875aa6a0470222422ae6c424f81c43cf3e7",
        "wrist",
        [
            [0, 100],
            [86, 60],
            [182, 45],
            [196, 56],
            [190, 79],
            [202, 60],
            [294, 136],
            [232, 298],
            [0, 214],
        ],
    ),
    "bf": entry(
        WALL + "004701Z/video2.jpg",
        "2cc934133b6b452cf0dc32c916ffc234c6798d37eb9682e866e3127ec56ee1ad",
        "front",
    ),
    "bw": entry(
        WALL + "004701Z/video0.jpg",
        "74bb2e01434a05bca0d95d981f437bb12f1b520e1c55ef9fcc184b2bf6fd283b",
        "wrist",
    ),
}
VAL = {
    "f1": entry(
        OLD + "survey1/observe1-fixed.jpg",
        "846498ee9136ddc0f5573a21c6883e1a5dc3da90d9c8ea18f9eba009642250ec",
        "front",
        YF,
        GF,
    ),
    "f7": entry(
        OLD + "survey1/observe7-fixed.jpg",
        "314a31b39a1d025fcd6f74a37c5f9e6a177c10df830144b77746dbb236703ac2",
        "front",
        YF,
        [
            [336, 328],
            [345, 320],
            [375, 327],
            [378, 353],
            [374, 382],
            [351, 383],
            [345, 418],
            [322, 417],
            [323, 390],
            [331, 385],
            [333, 358],
        ],
    ),
    "w1": entry(
        OLD + "survey1/observe1-handeye.jpg",
        "2329494b4f98ac795a59a7862bf14280b63f724c3e1a43de234d135107132282",
        "wrist",
        [
            [[35, 410], [102, 374], [146, 405], [79, 479], [68, 479]],
            [[233, 459], [268, 479], [231, 479]],
        ],
        [
            [0, 108],
            [20, 103],
            [24, 100],
            [59, 86],
            [110, 77],
            [158, 78],
            [189, 85],
            [187, 267],
            [36, 313],
            [0, 276],
        ],
    ),
    "w2": entry(
        OLD + "survey1/observe2-handeye.jpg",
        "0571aadc761da651749f494553c1cc67ba4a7db56884a8038aadee480451a9cb",
        "wrist",
        [[58, 447], [114, 434], [77, 479], [65, 479]],
        [
            [46, 152],
            [144, 175],
            [200, 183],
            [255, 191],
            [296, 209],
            [273, 332],
            [238, 328],
            [215, 339],
            [167, 383],
            [118, 386],
            [28, 282],
        ],
    ),
    "w7": entry(
        OLD + "survey1/observe7-handeye.jpg",
        "9a510a3045512bc0af6aeb9c647c90b38fc4b2af27c7bcaa5d11d5bddef08e80",
        "wrist",
        [[23, 0], [213, 0], [264, 42], [213, 213], [0, 183], [0, 26]],
    ),
    "bfv": entry(
        WALL + "004259Z/video2.jpg",
        "743e9e8c4e50a2a5289f5c5670d0c8dae8f1c793b601c69d585fd49495924fb7",
        "front",
    ),
    "bwv": entry(
        WALL + "004259Z/video0.jpg",
        "3e9dddd018cd2a78b6400eab2cbc32ac797e24b98baabbcc04190d78f5a4338c",
        "wrist",
    ),
}
EXTRA = {
    "f_only_green": entry(
        "cameras-20261201T014137Z/video2.jpg",
        "7e1eab5448439489709197df9c0ecef9b4e0d877bb484f858c40dc135a6b29fb",
        "front",
        (),
        [[253, 359], [294, 342], [327, 366], [321, 433], [285, 452], [254, 428]],
    ),
    "w_only_green": entry(
        "cameras-20261201T014137Z/video0.jpg",
        "485f09d25f3d5b5c28f1111c89c611df019dd410da5fc06bcd2ff4437e001c42",
        "wrist",
        (),
        [[0, 142], [39, 79], [76, 70], [137, 98], [192, 141], [126, 280], [0, 223]],
    ),
}
assert len({e["sha"] for s in [TRAIN, VAL, EXTRA] for e in s.values()}) == len(TRAIN) + len(
    VAL
) + len(EXTRA)


def guard(split):
    ok = {"train": TRAIN, "val": VAL, "extra": EXTRA}[split]
    allow = {ARCH / e["path"] for e in ok.values()}

    def protect(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        p = Path(os.path.abspath(os.fsdecode(args[0])))
        if ARCH not in p.parents:
            return
        if (
            p.suffix.lower() in (".jpg", ".png", ".jpeg")
            and p not in allow
            or p not in allow
        ):
            raise PermissionError("Non-development evidence denied")

    sys.addaudithook(protect)
    for x in (
        ARCH / "layout1/00/observation.json",
        ARCH / "layout1b/01/input-handeye.jpg",
        ARCH / "degrees01/config.json",
        ARCH / "dualbox-20261216-1514/actual6/input-fixed.jpg",
    ):
        try:
            x.open("rb")
        except PermissionError:
            continue
        raise RuntimeError("read guard failed")


def labels(y, g):
    a = np.zeros((480, 640), np.uint8)
    for c, v in ((2, g), (1, y)):
        if not v:
            continue
        for poly in v if isinstance(v[0][0], list) else [v]:
            cv2.fillPoly(a, [np.asarray(poly, np.int32)], c)
    return a


def load(split):
    q = {"train": TRAIN, "val": VAL, "extra": EXTRA}[split]
    guard(split)
    out = {}
    for name, row in q.items():
        p = ARCH / row["path"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == row["sha"], p
        im = np.asarray(Image.open(p).convert("RGB"))
        assert im.shape == (480, 640, 3)
        m = labels(row["y"], row["g"])
        if row["cam"] == "wrist":
            (im, m) = (np.rot90(im).copy(), np.rot90(m).copy())
        out[name] = (row["cam"], im, m)
    return out


if __name__ == "__main__":
    for k, (c, x, y) in load(sys.argv[1]).items():
        print(k, c, x.shape, np.bincount(y.ravel(), minlength=3))
