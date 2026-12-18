import numpy as np
from mtrim11_observer import calibration


class Stall:

    def __init__(self, scene):
        self.scene = scene
        self.run = []
        self.raised = False
        self.bottom = None
        if scene is None:
            return
        self.center = np.asarray(scene["destination"])
        self.target = np.asarray(scene["target"])
        kind = scene["kind"]
        self.minimum = calibration(kind)[2] + dict(tray=0.12, basket=0.13)[kind]
        self.side = np.sign(self.target[1] - self.center[1])

    def step(self, point, u):
        if self.scene is None:
            return False
        p = np.asarray(point, dtype=float)
        assert p.shape == (3,) and len(u) == 7 and np.isfinite(p).all() and np.isfinite(u).all()
        if u[6] < 0:
            self.bottom = None
            self.raised = False
            self.run = []
            return False
        self.run.append(float(np.linalg.norm(p[:2] - self.center)))
        if self.bottom is None or p[2] < self.bottom[2]:
            self.bottom = p.copy()
        if p[2] - self.bottom[2] >= 0.05:
            self.raised = True
        if len(self.run) < 32 or not self.raised:
            return False
        if self.side * (self.bottom[1] - self.center[1]) <= 0:
            return False
        if np.linalg.norm(self.bottom[:2] - self.target) > 0.095:
            return False
        if p[2] < self.minimum or self.run[-1] <= 0.095:
            return False
        return self.run[-11] - self.run[-1] < 0.012
