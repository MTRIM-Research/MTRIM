from mtrim2_scope import data, as_case, vocab, read, save, raw, sha, VIS, RGB, CHECK, ROOT
import os, sys, time, gc
import numpy as np


def restore_layout(e, t):
    poses = t["physical"]["pose"]
    assert set(poses) == set(e.env.fixtures_dict)
    model = e.sim.model
    for name, p in poses.items():
        assert len(p) == 7 and np.isfinite(p).all()
        b = model.body_name2id(e.env.fixtures_dict[name].root_body)
        model.body_pos[b] = p[:3]
        model.body_quat[b] = p[3:]


def observe(d, i, lex):
    from libero.libero.envs import OffScreenRenderEnv
    from direct_inputs import validate_start
    import mujoco
    from robosuite import macros

    assert macros.IMAGE_CONVENTION == "opengl"
    item = d.tasks[i]
    row = d.cases[item["task"], "c3"]
    t = as_case(d, i, row["utterance"])
    e = OffScreenRenderEnv(
        bddl_file_name=str(d.home / row["bddl"]), camera_heights=256, camera_widths=256
    )
    e.seed(7)
    try:
        e.reset()
        restore_layout(e, t)
        obs = e.set_init_state(np.array(t["initial"][0]["state"], dtype=np.float64))
        ret = validate_start(e, t, "A", 0, obs)
        assert ret["landmarks_sha"] == t["initial"][0]["landmarks_sha"]
        for _ in range(10):
            (obs, _, done, _) = e.step([0.0] * 6 + [-1.0])
            assert not done
        frame = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        rgb = e.sim.render(width=256, height=256, camera_name="agentview")[::-1, ::-1]
        assert frame.shape == (256, 256, 3) and frame.dtype == np.uint8
        diff = float(np.mean(np.abs(rgb.astype(np.float32) - frame)))
        assert diff < 8.0, diff
        seg = e.sim.render(width=256, height=256, camera_name="agentview", segmentation=True)[
            ::-1, ::-1
        ]
        assert seg.shape == (256, 256, 2)
        ids = seg[..., 1]
        geom = seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
        m = e.sim.model._model
        label = np.zeros(frame.shape[:2], np.uint8)
        for name, kind in item["objects"].items():
            if kind not in lex["objects"]:
                continue
            obj = e.env.objects_dict[name]
            body = m.body(obj.root_body).id
            incl = {body}
            for b in range(1, m.nbody):
                if m.body_parentid[b] in incl:
                    incl.add(b)
            select = np.flatnonzero(np.isin(np.asarray(m.geom_bodyid), list(incl)))
            mask = geom & np.isin(ids, select)
            assert not np.any(label[mask])
            label[mask] = 1 + lex["objects"].index(kind)
        targets = [1 + lex["objects"].index(item["objects"][k]) for k in ("piece0", "piece1")]
        counts = [int((label == w).sum()) for w in targets]
        assert len(set(targets)) == 2
        meta = dict(
            i=i,
            scene=item["scene"],
            task=item["task"],
            pair=targets,
            pixels=counts,
            difference=diff,
            source=ret["initial_sha"],
            image=sha(frame.tobytes()),
            mask=sha(label.tobytes()),
            vocabulary=sha(raw(lex)),
        )
        return (frame, label, meta)
    finally:
        e.close()


def one(split, smoke, rank, n):
    d = data(split)
    if split == "train":
        lex = vocab(d)
        if rank == 0:
            save(VIS / "vocab.json", lex)
    else:
        lex = read(VIS / "vocab.json")
    assert lex["source"] == CHECK["train"]
    out = RGB / split / ("samples" if not smoke else "smoke")
    out.mkdir(exist_ok=True, parents=True)
    tic = time.perf_counter()
    ids = [0, 55, 293, len(d) - 1] if smoke else range(len(d))
    assert not smoke or (split == "train" and n == 1)
    for j, i in enumerate(ids[rank::n]):
        stem = out / ("%04d.npz" % (i + 1))
        if stem.exists():
            with np.load(stem, allow_pickle=False) as f:
                meta = __import__("json").loads(f["metadata"].tobytes())
                assert (
                    meta["i"] == i
                    and sha(f["image"].tobytes()) == meta["image"]
                    and (sha(f["mask"].tobytes()) == meta["mask"])
                )
                assert meta["vocabulary"] == sha(raw(lex))
            continue
        (frame, label, meta) = observe(d, i, lex)
        tmp = stem.with_suffix(".part-" + str(os.getpid()))
        with tmp.open("xb") as f:
            np.savez_compressed(
                f, image=frame, mask=label, metadata=np.frombuffer(raw(meta), dtype=np.uint8)
            )
        assert not stem.exists()
        tmp.rename(stem)
        if j % 5 == 0:
            gc.collect()
        if smoke or j % 25 == 0:
            print(
                split,
                rank,
                j,
                i,
                meta["pixels"],
                meta["difference"],
                round(time.perf_counter() - tic, 2),
                flush=True,
            )
        if smoke:
            from PIL import Image

            idmask = label[..., None]
            color = label[..., None] == meta["pair"][0]
            overlay = np.where(color, np.array([0, 191, 255]), np.array([255, 153, 0]))
            b = np.where(idmask > 0, frame * 0.35 + overlay * 0.65, frame)
            Image.fromarray(np.concatenate((frame, b.astype(np.uint8)), axis=1)).save(
                stem.with_suffix(".png")
            )
    print("finished", split, "worker", rank, "count", len(ids[rank::n]), flush=True)


def inventory(split):
    import json

    d = data(split)
    lex = read(VIS / "vocab.json")
    folder = RGB / split / "samples"
    assert len(list(folder.glob("*.npz"))) == len(d)
    records = []
    for i, item in enumerate(d.tasks):
        with np.load(folder / ("%04d.npz" % (i + 1)), allow_pickle=False) as f:
            z = json.loads(f["metadata"].tobytes())
            assert z["task"] == item["task"] and z["i"] == i and (z["vocabulary"] == sha(raw(lex)))
            assert z["source"] == d.states[item["task"], 0]["initial_sha"]
            assert sha(f["image"].tobytes()) == z["image"] and sha(f["mask"].tobytes()) == z["mask"]
            assert z["pair"] == [
                1 + lex["objects"].index(item["objects"][k]) for k in ("piece0", "piece1")
            ]
            assert z["pixels"] == [int((f["mask"] == v).sum()) for v in z["pair"]]
            records.append(z)
    save(VIS / (split + "-images.json"), dict(split=split, source=CHECK[split], rows=records))
    print(
        "checked",
        split,
        len(d),
        "min and median pixels",
        np.quantile([min(r["pixels"]) for r in records], [0, 0.5, 1]),
    )


if __name__ == "__main__":
    (mode, split) = sys.argv[1:3]
    assert mode in ("smoke", "render", "check") and split in ("train", "val")
    if mode == "check":
        inventory(split)
    else:
        one(split, mode == "smoke", int(sys.argv[3]), int(sys.argv[4]))
