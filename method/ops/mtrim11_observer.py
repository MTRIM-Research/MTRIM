import numpy as np
from functools import lru_cache
import re, base64, zlib, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "vf3/mtrim/round11"


def grey(img):
    return img.astype("f").mean(axis=2)


def uv(center, cam):
    (p, r, f) = cam
    v = np.asarray(r).T @ (np.asarray(center) - np.asarray(p))
    assert v[2] < 0
    return 127.5 + 2 * f * v[:2] / v[2]


def metric(pixel, plane, cam):
    (p, r, f) = cam
    p = np.asarray(p)
    ray = np.asarray(r) @ np.r_[(127.5 - np.asarray(pixel)) / (2 * f), -1.0]
    assert ray[2] < 0 and p[2] > plane
    return p + ray * ((plane - p[2]) / ray[2])


@lru_cache(maxsize=2)
def calibration(kind):
    assert kind in ("tray", "basket")
    q = json.loads((HERE / "camera.json").read_bytes())[kind]
    assert q["train"] and q["dimension"] == [65, 65]
    raw = zlib.decompress(base64.b64decode(q["image"], validate=True))
    assert hashlib.sha256(raw).hexdigest() == q["sha"]
    patch = np.frombuffer(raw, np.uint8).reshape((65, 65, 3))
    return (grey(patch), np.array(q["fraction"]), q["height"], q["camera"])


def match(image, kind):
    assert image.shape == (256, 256, 3) and image.dtype == np.uint8
    (template, fraction, plane, camera) = calibration(kind)
    a = grey(image).astype(float)
    b = template.astype(float)
    b = b - b.mean()
    (h, w) = b.shape

    def integrate(u):
        x = np.pad(u, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return x[h:, w:] + x[:-h, :-w] - x[h:, :-w] - x[:-h, w:]

    sq = integrate(a * a) - integrate(a) ** 2 / b.size
    denom = np.sqrt(np.maximum(0.0, sq) * np.sum(b * b))
    shape = (a.shape[0] + h - 1, a.shape[1] + w - 1)

    def freq(x):
        return np.fft.rfft2(x, s=shape, axes=(0, 1))

    cross = np.fft.irfft2(freq(a) * freq(b[::-1, ::-1]), s=shape, axes=(0, 1))[
        h - 1 : a.shape[0], w - 1 : a.shape[1]
    ]
    assert cross.shape == denom.shape
    score = np.divide(cross, denom, out=np.zeros_like(cross), where=denom > 1e-05)
    (y, x) = np.unravel_index(np.argmax(score), score.shape)
    pixel = fraction + np.array([x + w // 2, y + h // 2])
    return (float(score[y, x]), metric(pixel, plane, camera)[:2])


def requested(command):
    found = re.findall("\\bin (?:the )?(tray|basket)\\b", command.casefold())
    if len(found) == 1:
        return found[0]
    return None


def destination(command, image):
    kind = requested(command)
    if kind is None:
        return None
    (score, center) = match(image, kind)
    if score < 0.8:
        return None
    return dict(kind=kind, confidence=score, destination=center.tolist())


def observe(command, image, xy):
    if xy is None:
        return None
    hit = destination(command, image)
    if hit is None:
        return None
    (x, y) = hit["destination"]
    points = np.asarray(xy)
    if points.shape != (2, 2) or not np.isfinite(points).all():
        return None
    side = points[:, 1] - y
    if min(abs(side)) < 0.08 or np.prod(side) >= 0:
        return None
    hit["target"] = points[0].tolist()
    return hit
