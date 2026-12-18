import json, math, os, sys, time
from pathlib import Path
import numpy as np
import cv2, torch
import torch.nn.functional as F
from mtrim3_scope import data, VIS, OUT, ROOT, FRONT, RGB, PRIOR, CHECK, raw, read, save, sha
from mtrim2_fit import SEED, EPOCHS, BATCH, SAVE, now, digest, system, augment
from mtrim2_scope import vocab
from mtrim2_net import Segment, SIDE, load, normalize, image_input, region, parse


def code():
    return {
        n: digest(ROOT / "ops" / (n + ".py"))
        for n in (
            "mtrim2_net",
            "mtrim2_fit",
            "mtrim3_fit",
            "mtrim3_scope",
            "mtrim3_images",
            "mtrim3_poses",
        )
    }


def scenes(split):
    if split == "train":
        allowed = {
            FRONT / "vocab.json",
            OUT / "train-joints.json",
            VIS / "train-images.json",
            VIS / "vocab.json",
            VIS / "recipe.json",
            VIS / "train.json",
            *[VIS / ("mask-%02d.npz" % n) for n in SAVE],
        }

        def restrict(event, args):
            if event != "open" or not isinstance(args[0], (str, bytes)):
                return
            p = Path(os.path.abspath(os.fsdecode(args[0])))
            if ROOT / "vf3" in p.parents and p not in allowed:
                raise PermissionError("not a training source: " + p.name)
            if ROOT / "cache" in p.parents and (
                not (
                    RGB / "train/samples" in p.parents
                    or any(
                        (
                            f in p.parents
                            for f in (
                                ROOT / "cache/xdg",
                                ROOT / "cache/cuda",
                                ROOT / "cache/triton",
                                ROOT / "cache/torch",
                            )
                        )
                    )
                )
            ):
                raise PermissionError("not a training cache: " + p.name)

        sys.addaudithook(restrict)
        for nope in (
            PRIOR / "validation-controls/switch.json",
            VIS / "val-images.json",
            ROOT / "cache/mtrim2-visibility/frames-pi05.json",
        ):
            try:
                nope.open("rb")
            except PermissionError:
                pass
            else:
                raise AssertionError(nope.name)
    d = data(split)
    lex = read(VIS / "vocab.json")
    assert lex == read(FRONT / "vocab.json") and lex["source"] == CHECK["train"]
    if split == "train":
        assert vocab(d) == lex
    p = read(VIS / (split + "-images.json"))
    joints = read(OUT / (split + "-joints.json"))
    assert p["poses"] == sha(raw(joints)) and p["source"] == CHECK[split]
    assert p["items"] == len(d) and p["frames"] == 3 * len(d)
    (x, y, order, items) = ([], [], [], [])
    for i, meta in enumerate(p["rows"]):
        assert meta["index"] == i and meta["task"] == d.tasks[i]["task"]
        assert meta["joint_record"] == sha(raw(joints["poses"][i]))
        with np.load(RGB / split / "samples" / ("%04d.npz" % (i + 1)), allow_pickle=False) as f:
            assert json.loads(f["metadata"].tobytes()) == meta
            (a, b) = (f["image"], f["mask"])
            assert a.shape == (3, 256, 256, 3) and b.shape == (3, 256, 256)
            assert sha(a.tobytes()) == meta["image"] and sha(b.tobytes()) == meta["mask"]
            assert set(np.unique(b)) <= {0, *meta["pair"]}
            for j in range(3):
                x.append(image_input(a[j]))
                y.append(
                    cv2.resize(b[j], (SIDE, SIDE), interpolation=cv2.INTER_NEAREST)
                    if split == "train"
                    else b[j]
                )
                order.append(meta["pair"])
                items.append((i, j))
    assert len(items) == p["frames"]
    return (items, lex, np.stack(x), np.stack(y), order)


def train(hw):
    (ds, lex, rgb, mask, labels) = scenes("train")
    assert not (VIS / "recipe.json").exists()
    device = "cuda"
    x = normalize(torch.from_numpy(rgb).to(device))
    y = torch.from_numpy(mask).to(device)
    freq = np.bincount(mask.ravel(), minlength=20)
    assert min(freq) > 0
    cw = np.sqrt(np.median(freq[1:]) / freq).clip(0.4, 3.5)
    cw[0] = 0.044
    w = torch.tensor(cw, dtype=torch.float32, device=device)
    net = Segment().to(device, memory_format=torch.channels_last)
    npar = sum((p.numel() for p in net.parameters()))
    order = [torch.randperm(len(ds)).tolist() for _ in range(EPOCHS)]
    lr = 0.002
    h = save(
        VIS / "recipe.json",
        dict(
            start=now(),
            hw=hw,
            model="Segment",
            params=npar,
            side=SIDE,
            code=code(),
            source=digest(VIS / "train-images.json"),
            vocab=digest(VIS / "vocab.json"),
            seed=SEED,
            epochs=EPOCHS,
            batch=BATCH,
            order=sha(raw(order)),
            optimizer="AdamW",
            lr=lr,
            weight_decay=0.001,
            weights=cw.tolist(),
            pick="fewest target overlaps above .1 then most safe captures then macro IoU then earliest",
            save=SAVE,
        ),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.001)
    updates = []
    saved = []
    t0 = time.perf_counter()
    for epoch, indices in enumerate(order, 1):
        net.train()
        lr0 = lr * (0.04 + 0.96 * (1.0 + math.cos((epoch - 1) * math.pi / (EPOCHS - 1))) / 2)
        optimizer.param_groups[0]["lr"] = lr0
        for first in range(0, len(ds), BATCH):
            ix = indices[first : first + BATCH]
            (u, v) = augment(x[ix], y[ix])
            optimizer.zero_grad(set_to_none=True)
            scores = net(u.contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(scores, v, weight=w)
            loss.backward()
            g = float(
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            )
            optimizer.step()
            value = loss.item()
            assert math.isfinite(value)
            updates.append(dict(epoch=epoch, n=len(ix), loss=value, lr=lr0, norm=g))
        if epoch in SAVE:
            f = VIS / ("mask-%02d.npz" % epoch)
            with f.open("xb") as out:
                np.savez_compressed(
                    out, **{k: v.detach().cpu().numpy() for (k, v) in net.state_dict().items()}
                )
            saved.append(dict(epoch=epoch, sha=digest(f)))
        print(
            "train",
            epoch,
            "loss",
            round(value, 5),
            "seconds",
            round(time.perf_counter() - t0, 1),
            flush=True,
        )
    assert len(updates) == 5400 and sum((u["n"] for u in updates)) == 6000 * EPOCHS
    save(
        VIS / "train.json",
        dict(
            recipe=h,
            end=now(),
            updates=updates,
            checkpoints=saved,
            seconds=time.perf_counter() - t0,
            peak_allocated=torch.cuda.max_memory_allocated(),
        ),
    )


def score(items, lex, probs, masks, labels):
    valid = read(FRONT / "val-commands.json")["items"]
    swapped = read(PRIOR / "validation-controls/switch.json")["items"]
    total = np.zeros((20, 2), dtype=np.int64)
    rows = []
    for idx, (i, j) in enumerate(items):
        truth = masks[idx]
        p = cv2.resize(
            probs[idx].argmax(0).astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST
        )
        for c in set(np.unique(truth)) | set(np.unique(p)):
            total[c, 0] += int(((truth == c) & (p == c)).sum())
            total[c, 1] += int(((truth == c) | (p == c)).sum())
        for k, cmd in enumerate((valid[i], swapped[i])):
            assert cmd["index"] == i and sha(cmd["utterance"].encode()) == cmd["source"]
            parsed = parse(cmd["utterance"], cmd["command"], lex["phrases"])
            (area, info) = region(probs[idx], parsed, truth.shape + (3,))
            (x, z) = labels[idx][:: 1 if k == 0 else -1]
            if area is None:
                area = np.zeros(truth.shape, dtype=bool)
            (a, b) = (truth == x, truth == z)
            visible = bool(a.sum() >= 16 and b.sum() >= 16)
            good = int((a & (area > 0)).sum()) / max(1, int(a.sum()))
            bad = int((b & (area > 0)).sum()) / max(1, int(b.sum()))
            rows.append(
                dict(
                    index=i,
                    view=j,
                    agree=k,
                    parsed=parsed == (x, z),
                    visible=visible,
                    protected=good,
                    covered=bad,
                    target=int(a.sum()),
                    discard=int(b.sum()),
                    info=info,
                    safe=bool(visible and good <= 0.02 and (bad >= 0.85) and (parsed == (x, z))),
                )
            )
    eligible = [r for r in rows if r["visible"]]
    assert len(rows) == 600
    return (
        rows,
        dict(
            parsed=sum((q["parsed"] for q in rows)),
            visible=len(eligible),
            active=sum((q["info"]["reason"] == "active" for q in rows)),
            hidden_violations=sum(
                (not q["visible"] and q["target"] >= 16 and (q["protected"] > 0.1) for q in rows)
            ),
            protected_violations=sum((q["protected"] > 0.1 for q in eligible)),
            captured=sum((q["safe"] for q in rows)),
            first_captured=sum((q["safe"] and q["view"] == 0 for q in rows)),
            first_eligible=sum((q["visible"] and q["view"] == 0 for q in rows)),
            miou=float(np.mean(total[1:, 0] / np.maximum(1, total[1:, 1]))),
        ),
    )


def validate(hw):
    (items, lex, rgb, mask, labels) = scenes("val")
    recipe = read(VIS / "recipe.json")
    history = read(VIS / "train.json")
    assert recipe["code"] == code() and history["recipe"] == digest(VIS / "recipe.json")
    assert [v["epoch"] for v in history["checkpoints"]] == list(SAVE)
    assert not (VIS / "selected.json").exists()
    x = normalize(torch.from_numpy(rgb).to("cuda"))
    results = []
    for meta in history["checkpoints"]:
        ep = meta["epoch"]
        path = VIS / ("mask-%02d.npz" % ep)
        assert digest(path) == meta["sha"]
        net = load(path, 19).to("cuda")
        with torch.no_grad():
            pred = torch.cat([net(u).softmax(1).cpu() for u in x.split(25)]).numpy()
        (rows, metric) = score(items, lex, pred, mask, labels)
        trace = save(VIS / ("validate-%02d.json" % ep), rows)
        results.append(dict(**meta, trace=trace, **metric))
        print("val", ep, metric, flush=True)
    pick = max(
        results, key=lambda r: (-r["protected_violations"], r["captured"], r["miou"], -r["epoch"])
    )
    go = (
        pick["protected_violations"] == 0
        and pick["first_captured"] >= 160
        and (pick["parsed"] == 600)
    )
    save(
        VIS / "selected.json",
        dict(
            end=now(),
            hw=hw,
            train=digest(VIS / "train.json"),
            source=digest(VIS / "val-images.json"),
            results=results,
            selected=pick,
            proceed=go,
        ),
    )
    print("validator", pick["epoch"], go, flush=True)


if __name__ == "__main__":
    assert __debug__ and sys.argv[1] in ("train", "val")
    (train if sys.argv[1] == "train" else validate)(system())
