import hashlib, json
from pathlib import Path
import numpy as np
import cv2
import torch
from torch import nn
from torch.nn import functional as F
import mtrim2_net as old

BASE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rd(p):
    return json.loads(Path(p).read_bytes())


def raw(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def save(path, o):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(o, f, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False)


def weights(net, path):
    with Path(path).open("xb") as f:
        np.savez_compressed(
            f, **{k: v.detach().cpu().numpy() for (k, v) in net.state_dict().items()}
        )
    return sha(path)


ORIG = {
    "front": "a2053577d847b4a73006f94581f6c03db23f60e84f096ebe0772854ddfc72f3a",
    "wrist": "625a3dedc37676c720d209f95e8df3a0ce26b18b50ee0e5362588bbb3e66f1f3",
}
assert (
    __debug__
    and sha(old.__file__) == "8de44b2d8a01fd202ea385ffc55df2229f3c6b54687e0430e0c94d631b7aab7f"
)
assert (
    sha(BASE / "vocab19.json") == "4d18b8b18feb41bdfc57471037d9da40fcea87c799a24e0dd3b3503fad6493d0"
)
LEX = rd(BASE / "vocab19.json")
NAMES = LEX["phrases"] + ["the yellow box", "the green box"]
IDS = LEX["objects"] + ["yellow_box", "green_box"]
assert len(set(IDS)) == len(set(NAMES)) == 21


def parse(dialogue, sentence):
    group = old.parse(dialogue, sentence, NAMES)
    if group is None:
        return None
    if max(group) <= 19 or min(group) >= 20:
        return group
    return None


class BoxHead(nn.Module):

    def __init__(self):
        super().__init__()
        self.local = old.block(27, 16)
        self.mid = old.block(16, 24)
        self.wide = old.block(24, 32)
        self.fuse1 = old.block(56, 24)
        self.fuse0 = old.block(40, 16)
        self.out = nn.Conv2d(16, 3, 1)

    def forward(self, rgb_and_features):
        a = self.local(rgb_and_features)
        b = self.mid(F.max_pool2d(a, 2))
        c = self.wide(F.max_pool2d(b, 2))
        f = self.fuse1(
            torch.cat(
                [b, F.interpolate(c, scale_factor=2, mode="bilinear", align_corners=False)], 1
            )
        )
        return self.out(
            self.fuse0(
                torch.cat(
                    [a, F.interpolate(f, scale_factor=2, mode="bilinear", align_corners=False)], 1
                )
            )
        )


class Extended(nn.Module):

    def __init__(self, cam):
        super().__init__()
        path = BASE / (cam + "19.npz")
        assert sha(path) == ORIG[cam]
        self.base = old.load(path, 19)
        self.boxes = BoxHead()
        self.cam = cam

    @torch.no_grad()
    def features(self, x):
        assert not self.base.training and x.shape[1:] == (3, 128, 128)
        o = []
        h = self.base.final.register_forward_pre_hook(lambda layer, values: o.append(values[0]))
        try:
            self.base(x)
        finally:
            h.remove()
        return torch.cat([x, o[0]], dim=1)

    def forward(self, x, box_pair):
        return self.boxes(self.features(x)) if box_pair else self.base(x)

    def restore(self, path, digest):
        if sha(path) != digest:
            raise ValueError("Visual checkpoint mismatch")
        with np.load(str(path), allow_pickle=False) as z:
            self.boxes.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}, strict=True)
        return self.eval().requires_grad_(False)

    def classify_boxes(self, rgb):
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(old.image_input(rgb))[None])
            return (
                self(old.normalize(x).to(next(self.parameters()).device), True)
                .softmax(1)[0]
                .cpu()
                .numpy()
            )


def describe(prob):
    assert prob.shape == (3, 128, 128) and np.isfinite(prob).all()
    assert np.max(np.abs(prob.sum(0) - 1)) < 1e-05
    win = prob.argmax(0)
    masks = {}
    info = {}
    for i in [1, 2]:
        m = ((win == i) & (prob[i] >= 0.45)).astype("uint8")
        (n, labels, stats, _) = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            info[i] = dict(reason="missing", area=0)
            continue
        j = int(stats[1:, 4].argmax() + 1)
        mask = labels == j
        area = int(mask.sum())
        conf = round(float(prob[i][mask].mean()), 6)
        keep = 16 <= area <= 0.6 * m.size and conf >= 0.7
        info[i] = dict(
            reason="ok" if keep else "low_confidence",
            area=area,
            confidence=conf,
            xywh=stats[j, :4].tolist(),
        )
        if keep:
            masks[i] = mask.astype("uint8")
    return (masks, info)


def box_region(prob, pair, shape):
    if pair is None or set(pair) != {20, 21}:
        return (None, dict(reason="unrecognized"))
    (main, other) = [z - 19 for z in pair]
    (m, info) = describe(prob)
    if len(m) != 2:
        return (None, dict(reason="missing_or_uncertain", classes=info))
    (h, w) = shape[:2]
    ht = min(h, w)

    def scale(mask):
        return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    def disk(r):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    excluded = scale(m[other])
    protect = scale(m[main])
    margin = max(2, round(ht * 3 / 256))
    guard = cv2.dilate(protect, disk(margin))
    closed = cv2.morphologyEx(excluded, cv2.MORPH_CLOSE, disk(max(1, round(ht / 256))))
    cut = cv2.dilate(closed, disk(max(2, round(ht / 70))))
    cut[guard != 0] = 0
    still = float(np.count_nonzero(cut & excluded) / max(int(excluded.sum()), 1))
    if still < 0.7:
        return (None, dict(reason="overlap", classes=info, available=still))
    assert not (cut & protect).any()
    return (
        cut * 255,
        dict(reason="active", classes=info, available=still, pair=list(pair), mask=raw(cut * 255)),
    )


def transform(rgb, prob, order):
    assert rgb.ndim == 3 and rgb.shape[-1] == 3 and (rgb.dtype == np.uint8)
    (mask, reason) = box_region(prob, order, rgb.shape)
    z = (
        rgb
        if mask is None
        else cv2.inpaint(rgb, mask, max(4.0, 4.0 * min(rgb.shape[:2]) / 256.0), cv2.INPAINT_TELEA)
    )
    if mask is None:
        mask = np.zeros(rgb.shape[:2], np.uint8)
    changed = np.any(z != rgb, axis=2)
    assert not changed[mask == 0].any()
    return (z, mask, dict(**reason, changed=int(changed.sum()), source=raw(rgb), output=raw(z)))


class Adapter:

    def __init__(self, cam, manifest):
        self.cam = cam
        pick = manifest["selection"][cam]
        self.net = Extended(cam).restore(BASE / pick["file"], pick["sha"])

    def present(self, rgb, dialogue, sentence):
        pair = parse(dialogue, sentence)
        if pair is None:
            return (rgb, np.zeros(rgb.shape[:2], np.uint8), dict(reason="unrecognized", changed=0))
        if max(pair) <= 19:
            return self.legacy(rgb, pair)
        prob = self.net.classify_boxes(cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA))
        return transform(rgb, prob, pair)

    def legacy(self, rgb, pair):
        p = old.probability(self.net.base, rgb)
        (mask, info) = old.region(p, pair, rgb.shape)
        if mask is None:
            mask = np.zeros(rgb.shape[:2], np.uint8)
            output = rgb
        else:
            output = cv2.inpaint(rgb, mask, 4.0, cv2.INPAINT_TELEA)
        return (output, mask, dict(**info, changed=int(np.any(output != rgb, axis=-1).sum())))
