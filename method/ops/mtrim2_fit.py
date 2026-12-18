from mtrim2_scope import data, vocab, read, save, raw, sha, VIS, RGB, CHECK, ROOT, WORK
import json, math, os, sys, random, time, datetime, hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from mtrim2_net import Segment, SIDE, load, normalize, image_input, region, parse

SEED = 173
EPOCHS = 36
BATCH = 40
SAVE = (4, 8, 12, 18, 24, 30, 36)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def digest(p):
    return sha(p.read_bytes())


def code():
    return {
        k: digest(ROOT / "ops" / ("mtrim2_" + k + ".py")) for k in ("net", "scope", "images", "fit")
    }


def scenes(split):
    ds = data(split)
    lex = read(VIS / "vocab.json")
    assert lex["source"] == CHECK["train"] and len(lex["objects"]) == 19
    if split == "train":
        assert lex == vocab(ds)
    spec = read(VIS / (split + "-images.json"))
    assert len(spec["rows"]) == len(ds) and spec["source"] == CHECK[split]
    images = []
    masks = []
    labels = []
    for i, (item, z) in enumerate(zip(ds.tasks, spec["rows"], strict=True)):
        assert z["i"] == i and z["task"] == item["task"]
        with np.load(RGB / split / "samples" / ("%04d.npz" % (i + 1)), allow_pickle=False) as f:
            (rgb, y) = (f["image"], f["mask"])
            assert z == json.loads(f["metadata"].tobytes())
            assert sha(rgb.tobytes()) == z["image"] and sha(y.tobytes()) == z["mask"]
        assert y.shape == (256, 256) and y.dtype == np.uint8 and (int(y.max()) <= 19)
        images.append(image_input(rgb))
        masks.append(
            cv2.resize(y, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST) if split == "train" else y
        )
        labels.append(z["pair"])
    return (ds, lex, np.stack(images), np.stack(masks), labels)


def system():
    cv2.setNumThreads(1)
    assert __debug__ and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return dict(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        opencv=cv2.__version__,
        numpy=np.__version__,
        python=sys.version.split()[0],
    )


def augment(x, y):
    n = len(x)
    z = torch.rand((n, 5), device=x.device)
    angle = (z[:, 0] * 2 - 1) * 0.07
    (c, s) = (torch.cos(angle), torch.sin(angle))
    ratio = z[:, 1] * 0.18 + 0.91
    flip = torch.where(z[:, 2] < 0.5, -1.0, 1.0)
    t = torch.stack(
        (
            c * ratio * flip,
            -s * ratio,
            (z[:, 3] - 0.5) * 0.21,
            s * ratio * flip,
            c * ratio,
            (z[:, 4] - 0.5) * 0.21,
        ),
        1,
    ).view(-1, 2, 3)
    grid = F.affine_grid(t, x.shape, align_corners=False)
    q = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    labels = F.grid_sample(
        y[:, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False
    )[:, 0].long()
    offset = (torch.rand((n, 3, 1, 1), device=x.device) - 0.5) * 0.08
    gain = 0.9 + 0.2 * torch.rand((n, 1, 1, 1), device=x.device)
    return (torch.clamp(q * gain + offset, -1.0, 1.0), labels)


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
    assert len(updates) == 1800 and sum((u["n"] for u in updates)) == 2000 * EPOCHS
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


def score(ds, lex, probs, masks, labels):
    amounts = []
    total = np.zeros((20, 2), dtype=np.int64)
    val = read(WORK / "direct100/validation-1.json")
    for i, item in enumerate(ds.tasks):
        image_probs = probs[i]
        y = masks[i]
        msg = ds.cases[item["task"], "c3"]["utterance"]
        p = cv2.resize(
            image_probs.argmax(0).astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST
        )
        for c in set(np.unique(y)) | set(np.unique(p)):
            total[c, 0] += int(((y == c) & (p == c)).sum())
            total[c, 1] += int(((y == c) | (p == c)).sum())
        for j in range(2):
            turn = msg if j == 0 else msg.rsplit("\n", 1)[0] + "\nYes, switch."
            record = val[4 * i + j]
            assert record["input_sha"] == sha(turn.encode()) and record["valid"]
            pair = parse(turn, record["output"], lex["phrases"])
            (result, info) = region(image_probs, pair, (256, 256, 3))
            (ok, bad) = labels[i][:: 1 if j == 0 else -1]
            hit = 0 if result is None else int(((y == ok) & (result > 0)).sum())
            found = 0 if result is None else int(((y == bad) & (result > 0)).sum())
            target = hit / max(1, int((y == ok).sum()))
            discard = found / max(1, int((y == bad).sum()))
            amounts.append(
                dict(
                    i=i,
                    answer=j,
                    parsed=pair == (ok, bad),
                    retained_occluded=target,
                    excluded_covered=discard,
                    safe=bool(discard >= 0.85 and target <= 0.02 and (pair == (ok, bad))),
                    info=info,
                )
            )
    miou = float(np.mean(total[1:, 0] / np.maximum(1, total[1:, 1])))
    return (
        amounts,
        dict(
            active=sum((r["info"]["reason"] == "active" for r in amounts)),
            protected_violations=sum((r["retained_occluded"] > 0.1 for r in amounts)),
            captured=sum((r["safe"] for r in amounts)),
            parsed=sum((r["parsed"] for r in amounts)),
            miou=miou,
        ),
    )


def validate(hw):
    (ds, lex, rgb, mask, labels) = scenes("val")
    recipe = read(VIS / "recipe.json")
    history = read(VIS / "train.json")
    assert recipe["code"] == code() and history["recipe"] == digest(VIS / "recipe.json")
    assert [v["epoch"] for v in history["checkpoints"]] == list(SAVE)
    assert not (VIS / "selected.json").exists()
    x = normalize(torch.from_numpy(rgb).to("cuda"))
    all_results = []
    for meta in history["checkpoints"]:
        ep = meta["epoch"]
        path = VIS / ("mask-%02d.npz" % ep)
        assert digest(path) == meta["sha"]
        net = load(path, 19).to("cuda")
        with torch.no_grad():
            pred = torch.cat([net(u).softmax(1).cpu() for u in x.split(25)]).numpy()
        (rows, metric) = score(ds, lex, pred, mask, labels)
        trace = save(VIS / ("validate-%02d.json" % ep), rows)
        all_results.append(dict(**meta, trace=trace, **metric))
        print("val", ep, metric, flush=True)
    pick = max(
        all_results,
        key=lambda r: (-r["protected_violations"], r["captured"], r["miou"], -r["epoch"]),
    )
    go = pick["protected_violations"] == 0 and pick["captured"] >= 160 and (pick["parsed"] == 200)
    save(
        VIS / "selected.json",
        dict(
            end=now(),
            hw=hw,
            train=digest(VIS / "train.json"),
            source=digest(VIS / "val-images.json"),
            results=all_results,
            selected=pick,
            proceed=go,
        ),
    )
    print("validator", pick["epoch"], go, flush=True)


if __name__ == "__main__":
    assert sys.argv[1] in ("train-vision", "validate-vision")
    (train if sys.argv[1] == "train-vision" else validate)(system())
