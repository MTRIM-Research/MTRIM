import cv2
import numpy as np
from vision21 import box_region, describe, transform, raw, parse


def disk(r):
    n = 2 * int(r) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def fine(rgb, which, radius):
    (h, w) = which.shape
    base = which.astype(np.uint8)
    core = cv2.erode(base, disk(radius))
    if core.sum() < 16:
        return base
    surround = cv2.dilate(base, disk(radius + 2))
    (y, x) = np.where(surround != 0)
    window = (
        slice(max(0, y.min() - 12), min(h, y.max() + 13)),
        slice(max(0, x.min() - 12), min(w, x.max() + 13)),
    )
    labels = np.where(base > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype("uint8")
    labels[core > 0] = cv2.GC_FGD
    labels[surround == 0] = cv2.GC_BGD
    cut = labels[window].copy()
    if not (cut == cv2.GC_BGD).any():
        return base
    cv2.setRNGSeed(173)
    cv2.grabCut(
        rgb[window].copy(),
        cut,
        None,
        np.zeros((1, 65)),
        np.zeros((1, 65)),
        3,
        cv2.GC_INIT_WITH_MASK,
    )
    out = np.zeros_like(base)
    out[window] = cut & 1
    return out


def revise(rgb, p, order, variant):
    if variant == "before":
        return transform(rgb, p, order)
    (prev, record) = box_region(p, order, rgb.shape)
    if prev is None:
        return transform(rgb, p, order)
    assert variant in ("source", "edge", "both")
    (h, w) = rgb.shape[:2]
    m = min(h, w)
    (marks, _) = describe(p)
    (a, b) = [
        cv2.resize(marks[item - 19], (w, h), interpolation=cv2.INTER_NEAREST) for item in order
    ]
    radius = max(3, round(max(h, w) / 128))
    margin = max(3, round(m / 64))
    if variant in ("edge", "both"):
        keep = fine(rgb, a, radius)
        other = cv2.morphologyEx(b, cv2.MORPH_CLOSE, disk(max(1, round(m / 256))))
        remove = cv2.dilate(other, disk(margin))
        remove[keep > 0] = 0
    else:
        keep = a
        remove = prev // 255
    if variant in ("source", "both"):
        forbidden = cv2.dilate(a | b | keep | remove, disk(margin))
    else:
        forbidden = remove.copy()
    assert not np.any(keep & remove)
    replacement = cv2.inpaint(rgb, forbidden * 255, max(4.0, 4.0 * m / 256.0), cv2.INPAINT_TELEA)
    out = rgb.copy()
    out[remove != 0] = replacement[remove != 0]
    changed = np.any(out != rgb, axis=2)
    assert not changed[remove == 0].any()
    return (
        out,
        remove * 255,
        dict(
            reason="active",
            variant=variant,
            pair=list(order),
            changed=int(changed.sum()),
            source=raw(rgb),
            output=raw(out),
            mask=raw(remove * 255),
            protected=raw(keep),
            forbidden=raw(forbidden),
        ),
    )
