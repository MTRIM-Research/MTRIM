import json, os, sys, gc, time
import numpy as np
from mtrim3_scope import data, ROOT, VIS, FRONT, OUT, RGB, read, sha, raw, save, CHECK
from mtrim2_images import restore_layout
from mtrim2_scope import vocab, as_case

ARM = ["robot0_joint%d" % i for i in range(1, 8)] + [
    "gripper0_finger_joint1",
    "gripper0_finger_joint2",
]


def capture(e, lex):
    import mujoco

    rgb = e.sim.render(width=256, height=256, camera_name="robot0_eye_in_hand")[::-1, ::-1].copy()
    seg = e.sim.render(width=256, height=256, camera_name="robot0_eye_in_hand", segmentation=True)[
        ::-1, ::-1
    ]
    valid = seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
    y = np.zeros((256, 256), dtype=np.uint8)
    m = e.sim.model._model
    for obj in ("piece0", "piece1"):
        b = m.body(e.env.objects_dict[obj].root_body).id
        family = {b}
        for k in range(1, m.nbody):
            if m.body_parentid[k] in family:
                family.add(k)
        group = np.flatnonzero(np.isin(np.asarray(m.geom_bodyid), list(family)))
        visible = valid & np.isin(seg[..., 1], group)
        y[visible] = lex[obj]
    return (rgb, y)


def observe(d, sample, lex):
    from libero.libero.envs import OffScreenRenderEnv
    from direct_inputs import validate_start
    from robosuite import macros
    from OpenGL import GL

    assert macros.IMAGE_CONVENTION == "opengl"
    i = sample["index"]
    t = d.tasks[i]
    assert t["task"] == sample["task"]
    v = as_case(d, i, d.cases[t["task"], "c3"]["utterance"])
    e = OffScreenRenderEnv(
        bddl_file_name=v["inputs"]["A"]["bddl"], camera_heights=256, camera_widths=256
    )
    e.seed(7)
    try:
        e.reset()
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
        assert not "nvidia" in renderer.lower()
        restore_layout(e, v)
        obs = e.set_init_state(np.array(v["initial"][0]["state"], dtype=np.float64))
        ret = validate_start(e, v, "A", 0, obs)
        assert ret["landmarks_sha"] == v["initial"][0]["landmarks_sha"]
        for j in range(10):
            (obs, _, done, _) = e.step([0.0] * 6 + [-1.0])
            assert not done
        assert list(e.sim.model.joint_names[:9]) == ARM and list(
            e.sim.model.jnt_qposadr[:9]
        ) == list(range(9))
        assert np.array_equal(e.get_sim_state()[1:10], e.sim.data.qpos[:9])
        assert sha(obs["agentview_image"][::-1, ::-1].tobytes()) == lex["front_sha"]
        fixed = e.sim.data.qpos[9:].copy()
        images = []
        masks = []
        for h in [None, *sample["q"]]:
            if h is not None:
                assert len(h) == 9 and np.isfinite(h).all()
                e.sim.data.qpos[:9] = h
                e.sim.forward()
            assert np.array_equal(e.sim.data.qpos[9:], fixed)
            (image, y) = capture(e, lex["id"])
            images.append(image)
            masks.append(y)
        diff = float(
            np.abs(obs["robot0_eye_in_hand_image"][::-1, ::-1].astype(float) - images[0]).mean()
        )
        assert diff < 8
        images[0] = obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
        return (np.stack(images), np.stack(masks), diff, renderer)
    finally:
        e.close()


def metadata(t, row, lex, images, masks):
    assert (
        images.shape == (3, 256, 256, 3)
        and masks.shape == (3, 256, 256)
        and (images.dtype == masks.dtype == np.uint8)
    )
    pair = [lex["objects"].index(t["objects"][a]) + 1 for a in ("piece0", "piece1")]
    assert len(set(pair)) == 2 and set(np.unique(masks)) <= {0, *pair}
    assert len(set((sha(x.tobytes()) for x in images))) == 3
    return dict(
        index=row["index"],
        task=t["task"],
        joint_record=sha(raw(row)),
        pair=pair,
        steps=[0] + row["steps"],
        image=sha(images.tobytes()),
        mask=sha(masks.tobytes()),
        pixels=[[int((v == k).sum()) for k in pair] for v in masks],
    )


def run(mode, split, rank, n):
    assert not os.environ["CUDA_VISIBLE_DEVICES"] and mode in ("check", "smoke", "render")
    assert 0 <= rank < n <= 4
    assert mode != "smoke" or (split == "train" and n == 1)
    d = data(split)
    joints = read(OUT / (split + "-joints.json"))
    front = read(FRONT / (split + "-images.json"))
    assert joints["source"] == front["source"] == CHECK[split]
    lex = read(FRONT / "vocab.json")
    if split == "train":
        assert vocab(d) == lex
        if rank == 0:
            save(VIS / "vocab.json", lex)
    folder = RGB / split / ("smoke" if mode == "smoke" else "samples")
    folder.mkdir(exist_ok=True, parents=True)
    ids = ([0, 12, 55, 293, len(d) - 1] if mode == "smoke" else list(range(len(d))))[rank::n]
    entries = []
    for count, i in enumerate(ids):
        record = joints["poses"][i]
        t = d.tasks[i]
        src = front["rows"][i]
        assert i == record["index"] == src["i"] and record["task"] == src["task"] == t["task"]
        assert src["source"] == d.states[t["task"], 0]["initial_sha"]
        p = folder / ("%04d.npz" % (i + 1))
        if mode != "check" and (not p.exists()):
            st = dict(
                id={k: lex["objects"].index(t["objects"][k]) + 1 for k in ("piece0", "piece1")},
                front_sha=src["image"],
            )
            (x, y, diff, backend) = observe(d, record, st)
            z = dict(
                metadata(t, record, lex, x, y), source=src["source"], delta=diff, backend=backend
            )
            tmp = p.with_suffix(".part-" + str(os.getpid()))
            with tmp.open("xb") as f:
                np.savez_compressed(
                    f, image=x, mask=y, metadata=np.frombuffer(raw(z), dtype=np.uint8)
                )
            assert not p.exists()
            tmp.rename(p)
            if count % 5 == 0:
                gc.collect()
        with np.load(str(p), allow_pickle=False) as f:
            x = f["image"]
            y = f["mask"]
            z = json.loads(f["metadata"].tobytes())
            assert z == dict(
                metadata(t, record, lex, x, y),
                source=src["source"],
                delta=z["delta"],
                backend=z["backend"],
            )
            assert z["delta"] < 8 and z["pair"] == src["pair"]
            entries.append(z)
        if mode == "smoke" or (mode == "render" and count % 50 == 0):
            print(rank, i, z["pixels"], round(z["delta"], 4), flush=True)
    if mode == "check":
        assert len(entries) == len(d) == len(list(folder.glob("*.npz")))
        summary = dict(
            split=split,
            source=CHECK[split],
            poses=sha(raw(joints)),
            items=len(entries),
            frames=3 * len(entries),
            both_visible=sum((min(p) >= 16 for row in entries for p in row["pixels"])),
            rows=entries,
        )
        print(
            split,
            len(entries),
            summary["both_visible"],
            save(VIS / (split + "-images.json"), summary),
        )
    else:
        print("complete", mode, split, rank, len(entries), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
