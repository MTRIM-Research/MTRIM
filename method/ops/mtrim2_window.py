import numpy as np, hashlib
from mtrim2_net import Focus, load
from mtrim2_scope import read, sha, VIS, ROOT


class Visual:

    def __init__(self):
        import torch, cv2

        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        z = read(VIS / "selected.json")
        assert z["proceed"] and z["selected"]["protected_violations"] == 0
        best = z["selected"]
        recipe = read(VIS / "recipe.json")
        assert recipe["code"]["net"] == sha((ROOT / "ops/mtrim2_net.py").read_bytes())
        assert recipe["vocab"] == sha((VIS / "vocab.json").read_bytes())
        path = VIS / ("mask-%02d.npz" % best["epoch"])
        assert sha(path.read_bytes()) == best["sha"]
        with torch.random.fork_rng(devices=[]):
            self.model = load(path, 19)
        self.names = read(VIS / "vocab.json")["phrases"]
        self.info = dict(
            epoch=best["epoch"],
            weights=best["sha"],
            vocab=recipe["vocab"],
            implementation=recipe["code"]["net"],
        )

    def begin(self, dialogue, command, mode, steps):
        return Session(self, dialogue, command, mode, steps)


class Session:

    def __init__(self, module, dialogue, command, mode, steps):
        self.ctx = module
        self.dialogue = dialogue
        self.command = command
        self.mode = mode
        self.steps = steps
        self.filter = None
        self.records = []

    def front(self, image, step):
        rgb = np.ascontiguousarray(image)
        if self.filter is None and self.mode != "original":
            assert step == 0
            self.filter = Focus(
                self.ctx.model,
                self.ctx.names,
                self.dialogue,
                self.command,
                rgb,
                self.steps,
                self.mode,
            )
        v = self.filter(rgb, step) if self.filter else rgb
        changed = int(np.any(v != rgb, axis=2).sum())
        if self.mode == "original" or step >= self.steps:
            assert not changed
        self.records.append(
            dict(
                step=step,
                source=sha(rgb.tobytes()),
                output=sha(v.tobytes()),
                pixels_changed=changed,
            )
        )
        return v

    def receipt(self):
        assert self.records and len(self.records) <= 300
        return dict(
            source=sha(self.dialogue.encode()),
            output=sha(self.command.encode()),
            updates=self.records,
            meta=self.filter.meta if self.filter else dict(reason="original"),
            model=self.ctx.info,
        )


class Camera:

    def step(self, action):
        (obs, reward, done, extra) = super().step(action)
        step = len(self.actions) - self.wait
        if 0 <= step < self.visual.steps and (not done):
            if step == 0:
                assert sha(obs["agentview_image"].tobytes()) == self.ret["ready_frame_sha"]
            frame = self.visual.front(obs["agentview_image"][::-1, ::-1], step)
            displayed = np.ascontiguousarray(frame[::-1, ::-1])
            if step == 0:
                assert sha(obs["robot0_eye_in_hand_image"].tobytes()) == self.ret["ready_wrist_sha"]
                self.visual.records[-1].update(
                    sensor=self.ret["ready_frame_sha"],
                    filtered=sha(displayed.tobytes()),
                    wrist=self.ret["ready_wrist_sha"],
                )
                if self.visual.mode != "original":
                    with (self.dest / "views.npz").open("xb") as f:
                        np.savez_compressed(f, front=obs["agentview_image"], displayed=displayed)
            if self.visual.mode != "original":
                result = dict(obs, agentview_image=displayed)
                assert all((result[k] is v for (k, v) in obs.items() if k != "agentview_image"))
                obs = result
            else:
                assert np.array_equal(displayed, obs["agentview_image"])
        return (obs, reward, done, extra)

    def finish(self):
        super().finish()
        assert len(self.visual.records) == min(len(self.actions) - self.wait, self.visual.steps)
        from direct_inputs import exclusive

        exclusive(self.dest / "visual.json", self.visual.receipt())
