import json, sys, os, math, traceback, collections
import numpy as np
from pathlib import Path
from spec import ROOT, canon, sha, digest, rowfile
from native import seed, sample, begin, location, goal_ids, verify_flags, fixtures, setup, flags
from libero.libero.envs.env_wrapper import ControlEnv


def table_height(c):
    i = c.sim.model.geom_name2id("table_collision")
    return c.sim.data.geom_xpos[i, 2] + c.sim.model.geom_size[i, 2]


def low(c, n):
    b = c.env
    m = c.sim.model
    data = c.sim.data
    ids = np.flatnonzero((m.geom_bodyid == b.obj_body_id[n]) & (m.geom_group == 0))
    assert len(ids) and all((m.geom_type[i] == 6 for i in ids)), (n, ids, m.geom_type[ids])
    return min(
        (
            data.geom_xpos[i, 2]
            - np.dot(np.abs(data.geom_xmat[i].reshape(3, 3)[2]), m.geom_size[i])
            for i in ids
        )
    )


def jname(c, n):
    return c.env.objects_dict[n].joints[0]


def teleport(c, n, point):
    k = jname(c, n)
    q = c.sim.data.get_joint_qpos(k).copy()
    q[:3] = point
    c.sim.data.set_joint_qpos(k, q)
    c.sim.forward()


def dt(c, n):
    j = c.env.object_sites_dict[n].joints
    assert len(j) == 1, (n, j)
    return j[0]


def reset_layout(c, w, u):
    x = sample(c, w, u)
    c.sim.forward()
    rng = np.random.default_rng(u)
    for n, i in fixtures(c).items():
        o = w["objects"][n]
        xy = np.array(o["point"]) + rng.uniform(-0.002, 0.002, 2)
        c.sim.model.body_pos[i, :2] = xy
        x["fixture"][n][:2] = xy.tolist()
    for _, n in w["init"]:
        c.sim.data.set_joint_qpos(dt(c, n), -0.157)
    c.sim.forward()
    for n, o in w["objects"].items():
        if n not in c.env.objects_dict:
            continue
        k = jname(c, n)
        z = c.sim.data.get_joint_qpos(k).copy()
        if o["kind"] in ("black_book", "yellow_book"):
            z[3:] = [2 ** (-0.5), 0, 2 ** (-0.5), 0]
        if o["kind"] == "wooden_tray" and n == "delivery":
            z[3:] = [2 ** (-0.5), 0, 0, 2 ** (-0.5)]
        z[:2] = np.asarray(o["point"]) + rng.uniform(-0.002, 0.002, 2)
        c.sim.data.set_joint_qpos(k, z)
    c.sim.forward()
    h = table_height(c)
    for n in c.env.objects_dict:
        p = location(c, n)
        dz = p[2] - low(c, n)
        p[2] = h + dz + 0.0006
        if n in w["loads"]:
            drawer = w["loads"][n]
            p = location(c, drawer)
            p[2] += dz - 0.025
        teleport(c, n, p)
    x["q"] = c.get_sim_state().tolist()
    return x


def contacts(c):
    return [ct for ct in c.sim.data.contact[: c.sim.data.ncon]]


def table_contact(c, n):
    m = c.sim.model
    g = m.geom_name2id("table_collision")
    i = c.env.obj_body_id[n]
    return any(
        (
            ct.geom1 == g
            and m.geom_bodyid[ct.geom2] == i
            or (ct.geom2 == g and m.geom_bodyid[ct.geom1] == i)
            for ct in c.sim.data.contact[: c.sim.data.ncon]
        )
    )


def checked_flags(c, w, goals, verify=False):
    ans = verify_flags(c, goals) if verify else flags(c, goals)
    if w["zones"]:
        ans = [bool(v and table_contact(c, goal[1])) for (v, goal) in zip(ans, goals)]
    return ans


def landmark_set(w):
    return sorted(
        set(w["objects"]) | set((t for g in w["goals"] for t in g[1:])) | set(w["loads"].values())
    )


def points(c, w):
    return {n: location(c, n) for n in landmark_set(w)}


def verify_scene(c, w):
    q = c.get_sim_state()
    assert np.isfinite(q).all(), "non-finite"
    assert max(abs(c.sim.data.qvel)) < 0.25, ("velocity", float(max(abs(c.sim.data.qvel))))
    assert verify_flags(c, goal_ids(w)) == [False, False], "already achieved"
    h = table_height(c)
    ps = points(c, w)
    for n, o in w["objects"].items():
        p = ps[n]
        if n not in w["loads"]:
            assert np.linalg.norm(p[:2] - o["point"]) < 0.027, (
                "unstable",
                n,
                o["kind"],
                p[:2],
                o["point"],
            )
        assert p[2] > h - 0.015, ("under", n, o["kind"], p)
        if n in w["loads"]:
            assert c.env._eval_predicate(["in", n, w["loads"][n]]), (
                "not in drawer",
                n,
                p,
                ps[w["loads"][n]],
            )
        elif n in c.env.objects_dict:
            assert table_contact(c, n), ("unsupported", n, o["kind"], p)
    for x, y, z in w["nearer"]:
        a = np.linalg.norm(ps[x][:2] - ps[y][:2])
        b = np.linalg.norm(ps[x][:2] - ps[z][:2])
        assert a < 0.25 and a + 0.074 < b, ("cue", x, y, z, a, b)
    for k, v in w["zones"].items():
        p = ps["main_table_" + k][:2]
        m = ps[v["anchor"]][:2]
        assert np.linalg.norm(p - v["pt"]) < 0.0001 and 0.145 < np.linalg.norm(p - m) < 0.165, (
            "bad zone",
            k,
            p,
            m,
        )
    for _, n in w["init"]:
        assert c.env._eval_predicate(["open", n]), ("not open", n)
    for r in w["goals"]:
        if r[0] == "Open":
            assert not c.env._eval_predicate(["open", r[1]])
    m = c.sim.model
    for ct in contacts(c):
        names = [m.body_id2name(m.geom_bodyid[k]) or "" for k in (ct.geom1, ct.geom2)]
        if sum((n.startswith(("gripper0_", "robot0_")) for n in names)) == 1:
            assert ct.dist >= -0.0005, ("robot intersection", names, ct.dist)
        if ct.dist < -0.003 and all(("robot" not in n and "gripper" not in n for n in names)):
            raise ValueError(("interpenetration", names, float(ct.dist)))
    return ps


def witness(c, w):
    state = c.get_sim_state().copy()
    checks = []
    for i, g in enumerate(w["goals"]):
        c.set_init_state(state.copy())
        if g[0] in ("Open", "Close"):
            c.sim.data.set_joint_qpos(dt(c, g[1]), -0.157 if g[0] == "Open" else 0.003)
            c.sim.forward()
        else:
            (n, p) = g[1:]
            anchor = location(c, p)
            if p.startswith("main_table_"):
                anchor[2] = table_height(c) + location(c, n)[2] - low(c, n) - 0.0002
            elif (
                p == "receiver"
                or (p.startswith("receiver") and p[-1:].isdigit())
                or p == "delivery"
            ):
                floor = [
                    i
                    for i in range(c.sim.model.ngeom)
                    if c.sim.model.geom_bodyid[i] == c.env.obj_body_id[p]
                    and c.sim.model.geom_group[i] == 0
                ]

                def high(j):
                    return c.sim.data.geom_xpos[j, 2] + np.dot(
                        abs(c.sim.data.geom_xmat[j].reshape(3, 3)[2]), c.sim.model.geom_size[j]
                    )

                anchor[2] = max((high(j) for j in floor)) + location(c, n)[2] - low(c, n) - 0.002
            elif p.endswith("top_side"):
                anchor[2] += max(0.014, location(c, n)[2] - low(c, n)) - 0.003
            teleport(c, n, anchor)
        out = checked_flags(c, w, goal_ids(w), True)
        if out != [i == 0, i == 1] and g[0] == "On":
            for j in range(1, 28):
                v = anchor.copy()
                v[2] -= 0.001 * j
                teleport(c, n, v)
                out = checked_flags(c, w, goal_ids(w), True)
                if out == [i == 0, i == 1]:
                    break
        assert out == [i == 0, i == 1], ("positive control", g, out, anchor if len(g) > 2 else "")
        checks.append(out)
    c.set_init_state(state.copy())
    assert not any(checked_flags(c, w, goal_ids(w)))
    return checks


def make(w, plan, base):
    uri = base / "scenes" / (w["task"] + ".bddl")
    assert digest(uri) == w["bddl_hash"]
    seed(611207)
    c = ControlEnv(
        bddl_file_name=str(uri),
        has_offscreen_renderer=False,
        hard_reset=False,
        use_camera_obs=False,
        ignore_done=True,
        camera_heights=256,
        camera_widths=256,
    )
    history = []
    try:
        for attempt in range(4):
            try:
                s = plan[0]["scene_seed"] + attempt * 900011
                layout = reset_layout(c, w, s)
                reps = []
                ls = None
                for r in plan:
                    shift = (
                        np.zeros(7)
                        if r["repeat"] == 0
                        else np.random.default_rng(r["jitter"]).uniform(-0.008, 0.008, 7)
                    )
                    begin(c, layout, r["reset"], shift)
                    q = c.get_sim_state().copy()
                    c.set_init_state(q)
                    ps = verify_scene(c, w)
                    if ls is None:
                        ls = ps
                    dif = max((np.linalg.norm(ps[k] - ls[k]) for k in ls))
                    assert dif < 0.002001, ("changed", dif)
                    reps.append(
                        dict(
                            r,
                            offset=shift.tolist(),
                            settled=q.tolist(),
                            initial_sha=__import__("hashlib")
                            .sha256(q.astype("<f8").tobytes())
                            .hexdigest(),
                        )
                    )
                assert len({m["initial_sha"] for m in reps}) == len(reps) == 3
                proof = witness(c, w)
                return dict(
                    task=w["task"],
                    domain=w["domain"],
                    pair=w["task"],
                    semantic_key=w["semantic_key"],
                    layout=layout,
                    landmarks={k: v.tolist() for (k, v) in ls.items()},
                    repetitions=reps,
                    world=sha(w),
                    controls=proof,
                    attempt=attempt,
                    rejected=history,
                    layout_seed=s,
                )
            except (AssertionError, ValueError) as e:
                history.append(str(e))
                if str(e).startswith("('positive control'"):
                    break
        raise ValueError((history[0], history[-1]))
    finally:
        c.close()
