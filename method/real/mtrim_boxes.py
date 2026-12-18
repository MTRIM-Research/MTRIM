from pathlib import Path
import numpy as np
import cv2
from vision21 import BASE, Adapter, parse, transform, rd, sha, describe, NAMES

PICK = "96e2b2998565684e3c12cd4a6c910e0c7140526384aae1aba74b1986b7e530ac"
CAMERAS = ("front", "wrist")


class DualViews:

    def __init__(self):
        if sha(BASE / "choice.json") != PICK:
            raise ValueError("invalid model selection")
        pick = rd(BASE / "choice.json")
        assert pick["phrases"] == NAMES and pick["programs"]["vision21.py"] == sha(
            BASE / "vision21.py"
        )
        self.adapters = {c: Adapter(c, pick) for c in CAMERAS}

    def segment(self, cam, rgb):
        if not (
            isinstance(rgb, np.ndarray)
            and rgb.ndim == 3
            and (rgb.shape[2] == 3)
            and (rgb.dtype == np.uint8)
        ):
            raise ValueError("expected HWC uint8 RGB")
        small = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
        return self.adapters[cam].net.classify_boxes(small)

    def classify(self, cam, rgb):
        (masks, meta) = describe(self.segment(cam, rgb))
        return (
            {
                NAMES[i + 18]: cv2.resize(
                    m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
                for (i, m) in masks.items()
            },
            {NAMES[i + 18]: s for (i, s) in meta.items()},
        )

    def prepare(self, front_rgb, wrist_rgb, dialogue, rewritten):
        views = {}
        masks = {}
        logs = {}
        for cam, img in zip(CAMERAS, (front_rgb, wrist_rgb)):
            (views[cam], masks[cam], logs[cam]) = self.adapters[cam].present(
                img, dialogue, rewritten
            )
        return (views, masks, logs)
