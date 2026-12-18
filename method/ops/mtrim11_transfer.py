from mtrim11_stall import Stall
from mtrim11_observer import calibration
import numpy as np

MODES = ("fixed", "horizontal", "adaptive")
MAX_EDITS = 100
MAX_DELTA = 0.35


class Transfer:

    def __init__(self, variant, scene):
        assert variant in MODES
        self.variant = variant
        self.scene = scene
        self.stall = Stall(scene)
        self.state = "watch"
        self.k = -1
        self.start = None
        self.edited = []
        self.alerts = []
        self.history = []

    def step(self, p, command):
        p = np.asarray(p, dtype=float)
        u = np.asarray(command, dtype=float).copy()
        assert p.shape == (3,) and u.shape == (7,) and np.isfinite(p).all() and np.isfinite(u).all()
        self.k += 1
        if self.state == "done" or self.scene is None:
            return u
        kind = self.scene["kind"]
        radius = {"tray": 0.17, "basket": 0.12}[kind]
        d = self.stall.center - p[:2]
        distance = float(np.linalg.norm(d))
        if self.state == "watch":
            if not self.stall.step(p, u):
                return u
            self.alerts.append(self.k)
            if distance <= radius or self.variant == "fixed":
                return u
            self.state = "move"
            self.start = self.k
            self.z = float(p[2])
        if (
            u[6] < 0
            or self.k - self.start >= MAX_EDITS
            or np.any(np.abs(u) > 1.0)
            or (not (np.max(np.abs(p[:2])) <= 0.65 and 0.88 < p[2] < 1.45))
        ):
            self.state = "done"
            return u
        low = calibration(kind)[2] + dict(tray=0.025, basket=0.035)[kind]
        if self.state == "move" and distance <= 0.045:
            self.state = "center"
        if self.state == "center" and distance > 0.065:
            self.state = "move"
        if self.state == "center" and (self.variant == "horizontal" or p[2] <= low):
            self.state = "done"
            return u
        desired = d * min(1.0 / 0.25, 0.33 / max(distance, 1e-09))
        if self.state == "move" and distance > 1e-08:
            axial = float(u[:2] @ (d / distance))
            if axial > np.linalg.norm(desired) and axial <= 0.55:
                desired = d / distance * axial
        new = u.copy()
        new[:2] += np.clip(desired - u[:2], -MAX_DELTA, MAX_DELTA)
        if self.variant == "adaptive":
            if self.state == "move":
                dz = np.clip((self.z - p[2]) / 0.2, -0.18, 0.18)
            else:
                dz = np.clip((low - p[2]) / 0.15, -0.18, 0.0)
            new[2] += np.clip(dz - u[2], -MAX_DELTA, MAX_DELTA)
        assert np.array_equal(u[3:], new[3:]) and np.max(np.abs(u - new)) <= MAX_DELTA + 1e-12
        self.history.append([self.k, self.state])
        if not np.array_equal(new, u):
            self.edited.append(self.k)
        return new

    def detail(self):
        return dict(
            variant=self.variant,
            scene=self.scene,
            start=self.start,
            alerts=self.alerts,
            edits=self.edited,
            steps=self.history,
            final=self.state,
        )
