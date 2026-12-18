import os, time, sys, json, hashlib
from pathlib import Path
import cv2
import numpy as np
import labels21 as meta

BASE = Path(__file__).resolve().parent
cv2.setNumThreads(1)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def raw(z):
    return hashlib.sha256(z.tobytes()).hexdigest()


def forward(x, y):
    return (
        cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA),
        cv2.resize(y, (256, 256), interpolation=cv2.INTER_NEAREST),
    )


def get_objects(frames):
    out = {1: [], 2: []}
    for name, (cam, x, m) in frames.items():
        for c in [1, 2]:
            (n, ids, stats, _) = cv2.connectedComponentsWithStats((m == c).astype("uint8"))
            if n == 1:
                continue
            j = 1 + stats[1:, -1].argmax()
            (a, b, w, h, area) = stats[j]
            if area < 2300:
                continue
            out[c].append(
                (cam, x[b : b + h, a : a + w], (ids[b : b + h, a : a + w] == j).astype("uint8"))
            )
    return out


def overlay(back, old, cut, label, scale, angle, where, flip):
    (_, im, mask) = cut
    if flip:
        im = im[:, ::-1]
        mask = mask[:, ::-1]
    (h, w) = im.shape[:2]
    T = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale / max(w, h))
    T[:, 2] += np.asarray(where) - [w / 2, h / 2]
    s = cv2.warpAffine(mask, T, (256, 256), flags=cv2.INTER_NEAREST) > 0
    z = cv2.warpAffine(im, T, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    back[s] = z[s]
    old[s] = label


def make(split, frames, cam):
    dev = split == "train"
    seed = 173 + (0 if cam == "front" else 100) + int(not dev) * 1300
    rng = np.random.default_rng(seed)
    candidates = [(i, *forward(x, y)) for (i, (c, x, y)) in frames.items() if c == cam]
    pos = [a for a in candidates if a[-1].any()]
    (base,) = [a[1] for a in candidates if not a[-1].any()]
    cut = get_objects(frames)

    def choose(seq):
        return seq[rng.integers(len(seq))]

    def sample(c):
        local = [a for a in cut[c] if a[0] == cam]
        return choose(local if local and rng.random() < 0.72 else cut[c])

    def jitter(x, y):
        u = cv2.getRotationMatrix2D((127.5, 127.5), rng.uniform(-22, 22), rng.uniform(0.74, 1.19))
        u[:, 2] += rng.uniform(-26, 26, size=2)
        if rng.random() < 0.5:
            u[0, :] = -u[0, :]
            u[0, 2] += 255
        out = cv2.warpAffine(
            x, u, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        m = cv2.warpAffine(
            y, u, (256, 256), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101
        )
        return (out, m)

    def rgb(x):
        contrast = rng.uniform(0.78, 1.15)
        channel = rng.uniform(0.94, 1.06, (1, 1, 3))
        b = rng.uniform(-15, 20)
        x = (x.astype("float32") * contrast * channel + b).clip(0, 255).astype("uint8")
        if rng.random() < 0.26:
            x = cv2.GaussianBlur(x, (3, 3), sigmaX=0.95)
        return x

    def tile(n):
        frame = base.copy()
        if dev:
            (frame, _) = jitter(frame, np.zeros((256, 256), np.uint8))
            if rng.random() < 0.27:
                col = np.float32(
                    choose(
                        [
                            [104, 53, 35],
                            [172, 146, 126],
                            [206, 202, 190],
                            [125, 87, 58],
                            [235, 232, 225],
                        ]
                    )
                )
                frame = np.broadcast_to(col, (256, 256, 3)).astype("uint8").copy()
        m = np.zeros((256, 256), np.uint8)
        if dev:
            count = 0 if n % 12 == 0 else 1 if n % 12 in (1, 2) else 2
            labels = rng.permutation([1, 2])[:count]
            prev = None
            for j, c in enumerate(labels):
                width = rng.uniform(31, 79) if cam == "front" else rng.uniform(46, 160)
                xy = rng.uniform(1, 255, 2)
                if j and rng.random() < 0.4:
                    alpha = rng.uniform(-np.pi, np.pi)
                    xy = np.clip(
                        prev
                        + width
                        * rng.uniform(0.65, 1.45)
                        * np.array([np.cos(alpha), np.sin(alpha)]),
                        2,
                        253,
                    )
                prev = xy
                overlay(
                    frame,
                    m,
                    sample(c),
                    int(c),
                    width,
                    rng.uniform(-180.0, 180.0),
                    xy,
                    rng.random() < 0.5,
                )
        return (frame, m)

    def pack(i, x, y):
        if dev:
            x = rgb(x)
            x = cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA)
            y = cv2.resize(y, (128, 128), interpolation=cv2.INTER_NEAREST)
        names.append(i)
        a.append(x)
        b.append(y)

    a = []
    b = []
    names = []
    if dev:
        for n in range(1600):
            if n % 5 in (0, 1):
                (k, x, y) = choose(pos)
                if n % 20 != 0:
                    (x, y) = jitter(x, y)
                pack("affine-" + k, x, y)
            else:
                pack("composite", *tile(n))
    else:
        for k, x, y in candidates:
            pack("real-" + k, x, y)
        for i in range(32):
            u = rng.uniform(-np.pi, np.pi)
            v = np.array([np.cos(u), np.sin(u)])
            a0 = 127.5 + rng.uniform(49, 63) * v
            b0 = 255.0 - a0
            specs = [
                (
                    sample(c),
                    rng.uniform(38, 65) if cam == "front" else rng.uniform(53, 87),
                    rng.uniform(-70, 70),
                    rng.random() < 0.5,
                )
                for c in [1, 2]
            ]
            for j, (loc1, loc2) in enumerate([(a0, b0), (b0, a0)]):
                frame = base.copy()
                m = np.zeros((256, 256), np.uint8)
                for c, pos, spec in [(1, loc1, specs[0]), (2, loc2, specs[1])]:
                    (obj, size, angle, flip) = spec
                    overlay(frame, m, obj, c, size, angle, pos, flip)
                assert np.bincount(m.ravel(), minlength=3).min() > 300
                pack("swap-%02d-%d" % (i, j), frame, m)
        for j in range(20):
            frame = base.copy()
            m = np.zeros((256, 256), np.uint8)
            c = 1 + j % 2
            overlay(
                frame,
                m,
                sample(c),
                int(c),
                rng.uniform(50, 112),
                rng.uniform(-150, 150),
                rng.uniform(57, 199, 2),
                False,
            )
            pack("single-%d-%02d" % (c, j), frame, m)
    return (np.stack(a), np.stack(b), np.array(names), seed)


def main(mode):
    assert __debug__ and mode in ["train", "val"]
    out = BASE / ("examples_" + mode)
    out.mkdir(mode=448)
    frames = meta.load(mode)
    ids = meta.TRAIN if mode == "train" else meta.VAL
    rec = dict(
        split=mode,
        code=sha(__file__),
        labels=sha(meta.__file__),
        plan=sha(BASE / "plan.md"),
        sources={k: d["sha"] for (k, d) in ids.items()},
        cameras={},
        computer_time=time.time(),
        opencv=cv2.__version__,
    )
    for cam in ["front", "wrist"]:
        (x, y, n, s) = make(mode, frames, cam)
        assert set(np.unique(y)) == {0, 1, 2}
        f = out / (cam + ".npz")
        with f.open("xb") as fp:
            np.savez(fp, x=x, y=y, names=n)
        rec["cameras"][cam] = dict(
            seed=s,
            samples=len(x),
            shape=x.shape,
            counts=np.bincount(y.ravel()).tolist(),
            input=raw(x),
            label=raw(y),
            names=raw(n),
            sha=sha(f),
        )
        print(mode, cam, len(x), rec["cameras"][cam]["counts"], flush=True)
    with (BASE / (mode + "_sources.json")).open("x") as f:
        json.dump(rec, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main(sys.argv[1])
