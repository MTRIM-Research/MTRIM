import numpy as np
import random, hashlib, json
from libero.libero.envs.env_wrapper import ControlEnv
from robosuite.utils.errors import RandomizationError

SETTLE = 10
START_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])


def seed(j):
    random.seed(j)
    np.random.seed(j)


def goal_ids(s):
    return [[v.lower() for v in g] for g in s["goals"]]


def flags(c, goals):
    return [bool(c.env._eval_predicate(g)) for g in goals]


def verify_flags(c, goals):
    b = c.env
    claim = flags(c, goals)
    p = b.parsed_problem
    old = p["goal_state"]
    try:
        for j, g in enumerate(goals):
            p["goal_state"] = [g]
            assert bool(c.check_success()) == claim[j], (g, claim[j])
    finally:
        p["goal_state"] = old
    return claim


def fixtures(c):
    return {
        k: c.sim.model.body_name2id(v.root_body) for (k, v) in sorted(c.env.fixtures_dict.items())
    }


def clear_parent_poses(c):
    for i in fixtures(c).values():
        c.sim.model.body_pos[i] = 0.0
        c.sim.model.body_quat[i] = [1.0, 0.0, 0.0, 0.0]


def sample(c, s, j):
    clear_parent_poses(c)
    seed(j)
    c.seed(j)
    c.env.reset()
    ids = fixtures(c)
    state = c.get_sim_state().copy()
    fixed = {
        k: np.r_[c.sim.model.body_pos[v], c.sim.model.body_quat[v]].tolist()
        for (k, v) in ids.items()
    }
    assert len(state) > 10 and np.isfinite(state).all() and (state[0] == 0)
    assert c.env.robots[0]._ref_joint_pos_indexes == list(range(7))
    return dict(q=state.tolist(), fixture=fixed)


def setup(c, record):
    ids = fixtures(c)
    assert ids.keys() == record["fixture"].keys()
    for n, i in ids.items():
        pose = record["fixture"][n]
        c.sim.model.body_pos[i] = pose[:3]
        c.sim.model.body_quat[i] = pose[3:]


def begin(c, record, reset_seed, perturb, reset=True):
    if reset:
        for a in range(6):
            clear_parent_poses(c)
            seed(reset_seed + a)
            c.seed(reset_seed + a)
            try:
                c.env.reset()
                break
            except RandomizationError:
                if a == 5:
                    raise
    for robot in c.env.robots:
        robot.gripper.current_action = np.zeros(robot.gripper.dof)
        robot.controller.use_delta = True
    setup(c, record)
    raw = np.asarray(record["q"], dtype=np.float64).copy()
    assert len(raw) == len(c.get_sim_state())
    raw[1:8] += np.array(perturb)
    ranges = c.sim.model.jnt_range[:7]
    assert np.all((raw[1:8] > ranges[:, 0]) & (raw[1:8] < ranges[:, 1]))
    c.set_init_state(raw)
    for _ in range(SETTLE):
        (obs, _, _, _) = c.step(START_ACTION.copy())
    return obs


def location(c, name):
    return np.array(c.env.object_states_dict[name].get_geom_state()["pos"]).copy()
