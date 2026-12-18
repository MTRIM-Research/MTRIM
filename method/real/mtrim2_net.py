import hashlib, re
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SIDE = 128


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(),
    )


class Segment(nn.Module):

    def __init__(self, k=19):
        super().__init__()
        self.e0 = block(3, 24)
        self.e1 = block(24, 48)
        self.e2 = block(48, 80)
        self.e3 = block(80, 112)
        self.up2 = block(192, 80)
        self.up1 = block(128, 48)
        self.up0 = block(72, 24)
        self.final = nn.Conv2d(24, k + 1, 1)

    def forward(self, x):

        def fuse(a, b, m):
            return m(
                torch.cat(
                    [F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b],
                    dim=1,
                )
            )

        a = self.e0(x)
        b = self.e1(F.max_pool2d(a, 2))
        c = self.e2(F.max_pool2d(b, 2))
        d = self.e3(F.max_pool2d(c, 2))
        return self.final(fuse(fuse(fuse(d, c, self.up2), b, self.up1), a, self.up0))


def parse(text, command, phrases):

    def noun(line):
        hits = []
        for n, name in enumerate(phrases, 1):
            match = re.search("(?<!\\w)" + re.escape(name) + "(?!\\w)", line.casefold())
            if match:
                hits.append((match.start(), -len(name), n))
        return min(hits)[-1] if hits else None

    lines = text.splitlines()
    if len(lines) != 3 or len(command.splitlines()) != 1:
        return None
    (a, b, c) = (noun(lines[0]), noun(lines[1]), noun(command))
    if not a or not b or a == b or (c not in (a, b)):
        return None
    return (c, b if a == c else a)


def image_input(frame):
    assert frame.dtype == np.uint8 and frame.ndim == 3 and (frame.shape[-1] == 3)
    return cv2.resize(frame, (SIDE, SIDE), interpolation=cv2.INTER_AREA)


def normalize(x):
    return x.permute(0, 3, 1, 2).float().div(127.5).sub(1.0)


def load(path, n):
    net = Segment(n)
    with np.load(str(path), allow_pickle=False) as z:
        assert set(z.files) == set(net.state_dict())
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    return net.eval().requires_grad_(False)


def probability(net, img):
    with torch.no_grad():
        x = torch.from_numpy(image_input(img)[None])
        return net(normalize(x)).softmax(1)[0].numpy()


def region(probs, pair, shape):
    if pair is None:
        return (None, dict(reason="unrecognized"))
    assert probs.shape == (20, SIDE, SIDE) and np.isfinite(probs).all()
    klass = probs.argmax(0)
    winner = probs.max(0)
    masks = []
    conf = []
    area = []
    for j in pair:
        a = ((klass == j) & (probs[j] >= 0.45)).astype(np.uint8)
        (n, comp, stats, _) = cv2.connectedComponentsWithStats(a, connectivity=8)
        if n <= 1:
            return (None, dict(reason="missing", pair=pair))
        k = 1 + int(stats[1:, -1].argmax())
        fg = comp == k
        area.append(int(fg.sum()))
        conf.append(round(float(winner[fg].mean()), 5))
        if area[-1] < 16 or area[-1] > 0.07 * SIDE**2 or conf[-1] < 0.7:
            return (None, dict(reason="low_confidence", pair=pair, area=area, confidence=conf))
        m = cv2.resize(fg.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        masks.append(m)
    guard = cv2.dilate(masks[0], np.ones((7, 7), np.uint8))
    radius = max(2, int(round(min(shape[:2]) / 70)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    region = cv2.dilate(cv2.morphologyEx(masks[1], cv2.MORPH_CLOSE, kernel), kernel)
    if np.any(guard & region):
        return (None, dict(reason="overlap", pair=pair))
    meta = dict(
        reason="active",
        area=area,
        confidence=conf,
        pair=pair,
        region=int(region.sum()),
        mask_sha=hashlib.sha256(region.tobytes()).hexdigest(),
    )
    return (region, meta)


class Focus:

    def __init__(self, net, phrases, text, command, image, steps=90, mode="context"):
        assert mode in ("context", "soft")
        self.origin = image.copy()
        self.steps = steps
        valid = parse(text, command, phrases)
        pred = probability(net, image)
        (self.mask, self.meta) = region(pred, valid, image.shape)
        self.meta.update(mode=mode, steps=steps)
        self.meta["rgb"] = hashlib.sha256(self.origin.tobytes()).hexdigest()
        if self.mask is None:
            return
        filled = cv2.inpaint(image, self.mask, 4.0, cv2.INPAINT_TELEA)
        self.a = (1.0 if mode == "context" else 0.65) * self.mask.astype(np.float32)
        self.bg = filled.astype(np.float32)

    def __call__(self, image, step):
        assert image.shape == self.origin.shape and image.dtype == np.uint8
        if self.mask is None or step >= self.steps:
            return image
        delta = np.max(np.abs(image.astype(np.int16) - self.origin), axis=2)
        weight = self.a * np.clip((46.0 - delta.astype(np.float32)) / 24.0, 0.0, 1.0)
        hit = weight > 0
        q = image.copy()
        q[hit] = np.clip(
            np.rint(image[hit] + weight[hit, None] * (self.bg[hit] - image[hit])), 0, 255
        ).astype(np.uint8)
        return q
