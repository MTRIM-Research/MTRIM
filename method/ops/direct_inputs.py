from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import hashlib, json, os
import numpy as np


def sha(b):
    return hashlib.sha256(b).hexdigest()


def qsha(q):
    return sha(np.asarray(q, dtype="<f8").tobytes())


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def exclusive(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(encode(data) + b"\n")


def support(env, obj):
    m = env.sim.model
    table = m.geom_name2id("table_collision")
    ref = env.env.obj_body_id[obj]
    return any(
        (
            c.geom1 == table
            and m.geom_bodyid[c.geom2] == ref
            or (c.geom2 == table and m.geom_bodyid[c.geom1] == ref)
            for c in env.sim.data.contact[: env.sim.data.ncon]
        )
    )


def flags(env, t):
    goals = [[v.lower() for v in g] for g in t["goals"]]
    raw = [bool(env.env._eval_predicate(g)) for g in goals]
    ok = [
        v and (not t["requires_support_test"] or support(env, g[1])) for (v, g) in zip(raw, goals)
    ]
    return (raw, ok)


def validate_start(env, t, a, j, obs=None):
    state = env.get_sim_state()
    rec = t["initial"][j]
    assert np.isfinite(state).all()
    assert qsha(state) == rec["initial_sha"], (
        "state mismatch",
        np.max(np.abs(state - np.array(rec["state"]))),
    )
    expected = [[s.lower() for s in t["inputs"][a]["goal"]]]
    assert env.env.parsed_problem["goal_state"] == expected, (
        env.env.parsed_problem["goal_state"],
        expected,
    )
    assert not env.check_success() and (not any(flags(env, t)[0])), "trivial start"
    p = t["physical"]
    m = env.sim.model
    assert set(env.env.fixtures_dict) == set(p["pose"])
    for name, pose in p["pose"].items():
        key = m.body_name2id(env.env.fixtures_dict[name].root_body)
        assert np.allclose(m.body_pos[key], pose[:3], atol=1e-07, rtol=0), (
            "pose",
            name,
            m.body_pos[key],
            pose[:3],
        )
        assert abs(abs(np.dot(m.body_quat[key], pose[3:])) - 1) < 1e-07, ("orientation", name)
    landmarks = {
        k: np.array(env.env.object_states_dict[k].get_geom_state()["pos"]) for k in p["landmarks"]
    }
    delta = max((np.linalg.norm(v - p["landmarks"][k]) for (k, v) in landmarks.items()))
    assert delta <= 0.00201, ("landmark mismatch", delta)
    for x, y, z in p["nearer"]:
        da = np.linalg.norm(landmarks[x][:2] - landmarks[y][:2])
        db = np.linalg.norm(landmarks[x][:2] - landmarks[z][:2])
        assert da < 0.25 and da + 0.074 < db, ("spatial predicate", x, y, z)
    for name, where in p["loads"].items():
        assert env.env._eval_predicate(["in", name, where]), ("item outside drawer", name)
    for _, goal in p["init"]:
        assert env.env._eval_predicate(["open", goal]), ("closed drawer", goal)
    result = dict(
        initial_sha=qsha(state),
        landmarks_sha=sha(encode({k: v.round(7).tolist() for (k, v) in landmarks.items()})),
        max_displacement_m=float(delta),
    )
    if obs is not None:
        image_keys = ["agentview_image", "robot0_eye_in_hand_image"]
        result["frame_sha"] = {k: sha(np.asarray(obs[k]).tobytes()) for k in image_keys}
        assert all((obs[k].std() > 1 for k in image_keys)), "empty camera"
    return result
