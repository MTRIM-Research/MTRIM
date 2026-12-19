import json
from pathlib import Path

import numpy as np

from method.mtrim import SimulationEpisode, terminal
from replication.simulation.inputs import WAIT, sha


class Capture:
    def __init__(self, base, case):
        self.base = base
        self.case = case
        self.output = case["folder"]
        self.output.mkdir()
        self.wait = WAIT[case["model"]]
        self.budget = self.wait + case["horizon"]
        self.states = []
        self.actions = []
        self.proposals = []
        self.done = []
        self.flags = []
        self.owner = None
        self.controller = None
        if case["arm"] != "original":
            rewrite = case["command"] if case["arm"] != "control" else None
            self.controller = SimulationEpisode(case["instruction"], rewrite, arm=case["arm"])

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "base"), name)

    def set_init_state(self, state):
        from mtrim2_images import restore_layout

        if self.states or not np.array_equal(state, self.case["initial"]):
            raise ValueError("Unexpected initial state")
        restore_layout(self.base, {"physical": {"pose": self.case["pose"]}})
        obs = self.base.set_init_state(np.asarray(state, dtype=np.float64))
        self.states.append(self.base.get_sim_state().copy())
        return obs

    def measure(self):
        from direct_inputs import support

        raw = [False, False]
        valid = [False, False]
        for role, predicate in self.case["goals"].items():
            i = "AB".index(role)
            goal = [str(v).lower() for v in predicate]
            raw[i] = bool(self.base.env._eval_predicate(goal))
            valid[i] = raw[i] and (not self.case["support"] or support(self.base, goal[1]))
        return raw + valid

    def step(self, proposed):
        if not self.states or len(self.actions) >= self.budget or any(self.done):
            raise RuntimeError("Unexpected step outside the episode")
        if len(self.actions) >= self.wait:
            self.proposals.append(np.asarray(proposed, dtype=float).copy())
            if self.controller is not None:
                proposed = self.controller.action(proposed)
        u = np.asarray(proposed, dtype=float).copy()
        if u.shape != (7,) or not np.isfinite(u).all():
            raise ValueError("Invalid simulator action")
        obs, reward, done, info = self.base.step(proposed)
        flags = self.measure()
        if bool(done) != flags["AB".index(self.case["expected"])]:
            raise ValueError("Unexpected simulator termination predicate")
        self.actions.append(u)
        self.states.append(self.base.get_sim_state().copy())
        self.done.append(bool(done))
        self.flags.append(flags)
        n = len(self.actions)
        if n <= self.wait and any(flags[:2]):
            raise ValueError("Goal reached during settling")
        if done or n == self.budget:
            self.finish()
        elif self.controller is not None and n >= self.wait:
            obs = self.controller.observe(obs)
        return obs, reward, done, info

    def finish(self):
        case = self.case
        trace = self.output / "trajectory.npz"
        with trace.open("xb") as stream:
            np.savez_compressed(stream, state=np.asarray(self.states), action=np.asarray(self.actions),
                                flags=np.asarray(self.flags, dtype=bool), done=np.asarray(self.done, dtype=bool))
        with (self.output / "proposals.npy").open("xb") as stream:
            np.save(stream, np.asarray(self.proposals), allow_pickle=False)
        entry = dict(model=case["model"], task=int(case["number"]), start=case["repeat"] + 1,
                     condition=case["condition"], method=case["arm"], seed_manifest=case["seed"],
                     command=case["command"], wait=self.wait, horizon=case["horizon"],
                     steps=len(self.actions) - self.wait, actual=terminal(self.base, case),
                     trace_sha=sha(trace.read_bytes()), bddl_sha=sha(Path(case["bddl"]).read_bytes()),
                     ready_state_sha=sha(np.asarray(self.states[self.wait], dtype="<f8").tobytes()))
        with (self.output / "outcome.json").open("x", encoding="utf-8") as dest:
            json.dump(entry, dest, indent=2)
        if self.owner is not None:
            self.owner._env = self.base
