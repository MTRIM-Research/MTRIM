import numpy as np
import os, sys, json
from libero.libero.envs.env_wrapper import ControlEnv
from pathlib import Path
import random, traceback, time, signal


def make(p, seed):
    np.random.seed(seed)
    random.seed(seed)
    e = ControlEnv(
        bddl_file_name=str(p),
        use_camera_obs=False,
        has_offscreen_renderer=False,
        hard_reset=True,
        camera_heights=256,
        camera_widths=256,
    )
    e.seed(seed)
    e.reset()
    return e


def columns(e):
    m = e.sim.model
    names = list(m.joint_names)
    p = list(map(int, m.jnt_qposadr)) + [int(m.nq)]
    v = list(map(int, m.jnt_dofadr)) + [int(m.nv)]
    assert len(names) == len(set(names)) == m.njnt
    order = ["time"]
    for prefix, indices in [("position", p), ("velocity", v)]:
        for i, n in enumerate(names):
            order.extend(("%s-%s-%d" % (prefix, n, x) for x in range(indices[i + 1] - indices[i])))
    assert len(order) == len(e.get_sim_state()) == len(set(order))
    return order
