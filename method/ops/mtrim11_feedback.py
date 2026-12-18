from pathlib import Path
import numpy as np, re
from mtrim2_window import Session, Camera
from mtrim2_approach import PLANE, locate
from mtrim2_scope import OUT as PRIOR, ROOT, read, sha
from mtrim3_window import WristCamera, Stream
from direct_inputs import exclusive
from mtrim11_observer import observe, requested
from mtrim11_transfer import MODES, Transfer


class Feedback(Session):

    def __init__(self, module, dialogue, command, variant):
        assert variant in MODES
        super().__init__(module.front, dialogue, command, "context", 90)
        self.hand = Stream(module, dialogue, command, "dual")
        self.variant = variant
        calib = read(PRIOR / "approach/camera.json")
        assert calib["plane"] == PLANE and calib["visual"] == module.front.info
        assert calib["driver"] == sha((ROOT / "ops/mtrim2_approach.py").read_bytes())
        (p, r, f) = calib["calibration"]
        self.camera = (np.asarray(p), np.asarray(r), f)
        self.xyz = []
        self.raw = []
        self.transfer = None

    def front(self, image, step):
        if step == 0:
            scene = None
            if requested(self.command) is not None:
                rgb = np.ascontiguousarray(image)
                xy = locate(self.ctx, self.dialogue, self.command, rgb, self.camera)
                scene = observe(self.command, rgb, xy)
            self.transfer = Transfer(self.variant, scene)
        return super().front(image, step)

    def action(self, k, point, action):
        assert k == len(self.raw) == len(self.xyz) and self.transfer is not None
        self.xyz.append(point.copy())
        u = np.asarray(action, dtype=float).copy()
        self.raw.append(u)
        v = self.transfer.step(point, u)
        if np.array_equal(u, v):
            return action
        assert np.array_equal(u[3:], v[3:]) and u[-1] >= 0.0
        return v

    def save_trace(self, folder):
        p = folder / "guidance.npz"
        with p.open("xb") as f:
            np.savez_compressed(f, proposed=np.asarray(self.raw), observed=np.asarray(self.xyz))
        exclusive(
            folder / "guidance.json",
            dict(
                variant=self.variant,
                steps=len(self.raw),
                events=self.transfer.detail(),
                trace=sha(p.read_bytes()),
            ),
        )


class Guided(WristCamera, Camera):

    def step(self, action):
        k = len(self.actions) - self.wait
        if k >= 0:
            action = self.visual.action(k, self.last_hand, action)
        (obs, reward, done, info) = super().step(action)
        if k + 1 >= 0 and (not done) and (len(self.actions) < self.limit):
            self.last_hand = obs["robot0_eef_pos"].copy()
        return (obs, reward, done, info)

    def finish(self):
        super().finish()
        assert len(self.visual.raw) == len(self.visual.xyz) == len(self.actions) - self.wait
        self.visual.save_trace(self.dest)
