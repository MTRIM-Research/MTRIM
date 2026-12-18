from pathlib import Path
import cv2
import numpy as np
from mtrim2_window import Visual
from mtrim2_net import parse, probability, region, load
from mtrim3_scope import VIS, ROOT, FRONT, read, sha
from direct_inputs import exclusive

MAX_STEP = 30


class Wrist:

    def __init__(self):
        import torch

        self.front = Visual()
        pick = read(VIS / "selected.json")
        assert pick["proceed"] and pick["selected"]["protected_violations"] == 0
        selected = pick["selected"]
        assert pick["train"] == sha((VIS / "train.json").read_bytes())
        w = VIS / ("mask-%02d.npz" % selected["epoch"])
        assert sha(w.read_bytes()) == selected["sha"]
        recipe = read(VIS / "recipe.json")
        assert recipe["code"]["mtrim2_net"] == sha((ROOT / "ops/mtrim2_net.py").read_bytes())
        assert recipe["vocab"] == sha((VIS / "vocab.json").read_bytes()) == self.front.info["vocab"]
        self.names = self.front.names
        with torch.random.fork_rng(devices=[]):
            self.net = load(w, 19)
        self.info = dict(
            epoch=selected["epoch"],
            weights=selected["sha"],
            vocab=recipe["vocab"],
            model=recipe["code"]["mtrim2_net"],
            algorithm=sha(Path(__file__).read_bytes()),
        )

    def views(self, dialogue, command, branch):
        assert branch in ("original", "context", "wrist", "dual")
        src = "context" if branch in ("context", "dual") else "original"
        front = self.front.begin(dialogue, command, src, 90)
        wrist = Stream(self, dialogue, command, branch)
        return (front, wrist)


class Stream:

    def __init__(self, context, text, command, branch):
        self.module = context
        self.command = sha(command.encode())
        self.text = sha(text.encode())
        self.order = parse(text, command, context.names)
        self.branch = branch
        self.enabled = branch in ("dual", "wrist")
        self.records = []

    def it(self, obs, step):
        assert step == len(self.records) < MAX_STEP
        raw = obs["robot0_eye_in_hand_image"]
        frame = np.ascontiguousarray(raw[::-1, ::-1])
        assert frame.shape == (256, 256, 3) and frame.dtype == np.uint8
        result = frame
        if self.enabled:
            pred = probability(self.module.net, frame)
            (mask, meta) = region(pred, self.order, frame.shape)
            if mask is not None:
                result = cv2.inpaint(frame, mask, 4.0, cv2.INPAINT_TELEA)
                assert not np.any(result[mask == 0] != frame[mask == 0])
        else:
            meta = dict(reason="disabled")
        n = int((frame != result).any(2).sum())
        assert n == 0 or meta["reason"] == "active"
        altered = np.ascontiguousarray(result[::-1, ::-1])
        self.records.append(
            dict(
                step=step,
                source=sha(raw.tobytes()),
                output=sha(altered.tobytes()),
                changed=n,
                meta=meta,
            )
        )
        if not n:
            return obs
        new = dict(obs, robot0_eye_in_hand_image=altered)
        assert all((new[k] is v for (k, v) in obs.items() if k != "robot0_eye_in_hand_image"))
        return new

    def receipt(self):
        return dict(
            algorithm=self.module.info,
            command=self.command,
            dialogue=self.text,
            pair=self.order,
            branch=self.branch,
            steps=MAX_STEP,
            enabled=self.enabled,
            updates=self.records,
        )


class WristCamera:

    def step(self, action):
        (obs, reward, done, extra) = super().step(action)
        step = len(self.actions) - self.wait
        if 0 <= step < MAX_STEP and (not done):
            x = obs["robot0_eye_in_hand_image"]
            obs = self.wrist.it(obs, step)
            if step == 0:
                assert self.ret["ready_wrist_sha"] == self.wrist.records[-1]["source"]
                with (self.dest / "hand.npz").open("xb") as f:
                    np.savez_compressed(f, raw=x, delivered=obs["robot0_eye_in_hand_image"])
        return (obs, reward, done, extra)

    def finish(self):
        super().finish()
        assert len(self.wrist.records) == min(len(self.actions) - self.wait, MAX_STEP)
        exclusive(self.dest / "wrist.json", self.wrist.receipt())
