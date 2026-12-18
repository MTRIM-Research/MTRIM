from pathlib import Path
import os, sys, math, json, time
import numpy as np
import torch, torch.nn.functional as F
import cv2
from vision21 import Extended, BASE, weights, rd, sha, save, raw, ORIG, old, IDS, NAMES

cv2.setNumThreads(1)
B = 32
SAVES = [2, 4, 8, 12, 18, 24]


def provenance():
    return {
        k: sha(BASE / k)
        for k in [
            "labels21.py",
            "plan.md",
            "samples21.py",
            "vision21.py",
            "fit21.py",
            "mtrim2_net.py",
            "vocab19.json",
        ]
    }


def boundary(split):
    allow = {
        BASE / (split + "_sources.json"),
        BASE / "front19.npz",
        BASE / "wrist19.npz",
        BASE / "vocab19.json",
        BASE / "plan.md",
        BASE / "recipe.json",
        BASE / "fit.json",
        *[BASE / ("examples_" + split) / (s + ".npz") for s in ORIG],
    }

    def stop(event, args):
        if event != "open" or not isinstance(args[0], (bytes, str)):
            return
        p = Path(os.path.abspath(os.fsdecode(args[0])))
        if str(p).startswith(("/dev/video", "/dev/ttyACM", "/dev/ttyUSB", "/dev/serial/")):
            raise PermissionError("No devices")
        if BASE.parents[1] not in p.parents:
            return
        if p in allow or (p.parent == BASE and p.suffix == ".py") or BASE / "heads" in p.parents:
            return
        if split == "val" and p in (BASE / "validation.json", BASE / "choice.json"):
            return
        raise PermissionError("Forbidden during " + split + ": " + p.name)

    sys.addaudithook(stop)
    for p in (
        BASE.parent / "degrees01/config.json",
        BASE.parent / "layout1/00/input-handeye.jpg",
        BASE.parent / "units_results/veto100.csv",
        BASE / "examples_extra/front.npz",
        BASE / ("examples_val" if split == "train" else "examples_train") / "front.npz",
    ):
        try:
            p.open("rb")
        except PermissionError:
            continue
        raise AssertionError("I/O boundary failure")


def data(split, cam):
    info = rd(BASE / (split + "_sources.json"))
    assert (
        info["split"] == split
        and info["plan"] == sha(BASE / "plan.md")
        and (info["code"] == sha(BASE / "samples21.py"))
        and (info["labels"] == sha(BASE / "labels21.py"))
    )
    item = info["cameras"][cam]
    p = BASE / ("examples_" + split) / (cam + ".npz")
    assert sha(p) == item["sha"]
    with np.load(p, allow_pickle=False) as f:
        (x, y, t) = (f["x"], f["y"], f["names"])
    assert (raw(x), raw(y), raw(t)) == (item["input"], item["label"], item["names"])
    return (x, y, t)


def scalars(model):
    return {k: raw(v.cpu().numpy()) for (k, v) in model.state_dict().items()}


def fit(cam, recipe):
    start = time.time()
    torch.manual_seed(recipe["seed"][cam])
    (x, y, _) = data("train", cam)
    assert x.shape == (1600, 128, 128, 3) and y.shape == x.shape[:3]
    net = Extended(cam).to("cuda", memory_format=torch.channels_last)
    net.base.eval().requires_grad_(False)
    orig = scalars(net.base)
    head = net.boxes.train()
    trainable = sum((p.numel() for p in net.parameters() if p.requires_grad))
    assert trainable == 56803 and (not net.base.training)
    target = torch.from_numpy(y).long().cuda()
    rgb = old.normalize(torch.from_numpy(x).to("cuda"))
    with torch.no_grad():
        cache = torch.cat(
            [net.features(a).to(dtype=torch.float16) for a in rgb.split(B)]
        ).contiguous(memory_format=torch.channels_last)
    optim = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.001)
    w = torch.tensor([0.16, 1.0, 1.0], device="cuda")
    traces = []
    saved = []
    for ep in range(1, SAVES[-1] + 1):
        lr = 0.002 * (0.04 + 0.96 * (0.5 + 0.5 * math.cos((ep - 1) * math.pi / (SAVES[-1] - 1))))
        optim.param_groups[0]["lr"] = lr
        perm = torch.randperm(len(x))
        values = []
        for batch in perm.split(B):
            u = cache[batch].float().contiguous(memory_format=torch.channels_last)
            v = target[batch]
            optim.zero_grad(set_to_none=True)
            z = head(u)
            prob = z.softmax(1)[:, 1:]
            gt = torch.stack([v == 1, v == 2], 1).float()
            dice = (
                1.0
                - ((2 * (prob * gt).sum((0, 2, 3)) + 1) / ((prob + gt).sum((0, 2, 3)) + 1)).mean()
            )
            loss = F.cross_entropy(z, v, weight=w) + 0.4 * dice
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0, error_if_nonfinite=True)
            optim.step()
            values.append([float(loss.detach()), float(norm)])
        assert len(values) == 50 and np.isfinite(values).all()
        traces.append(dict(epoch=ep, lr=lr, order=raw(perm.numpy()), updates=values))
        if ep in SAVES:
            path = BASE / "heads" / (cam + "-%02d.npz" % ep)
            h = weights(head, path)
            saved.append(dict(epoch=ep, file=str(path.relative_to(BASE)), sha=h))
            print(
                cam,
                ep,
                "loss",
                round(float(np.mean(values, 0)[0]), 5),
                "s",
                round(time.time() - start, 2),
                flush=True,
            )
    assert orig == scalars(net.base) and (
        not any((t.grad is not None for t in net.base.parameters()))
    )
    return dict(
        epochs=traces,
        saved=saved,
        trainable=trainable,
        base_parameters=sum((t.numel() for t in net.base.parameters())),
        frozen_before_after_equal=True,
        wall_seconds=time.time() - start,
    )


if __name__ == "__main__":
    assert __debug__ and torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    boundary("train")
    (BASE / "heads").mkdir()
    recipe = dict(
        sources=sha(BASE / "train_sources.json"),
        programs=provenance(),
        start=time.time(),
        weights=ORIG,
        objects=IDS,
        phrases=NAMES,
        seed={"front": 173, "wrist": 174},
        optimizer="AdamW",
        batch=B,
        saves=SAVES,
        lr=0.002,
        weight_decay=0.001,
        criterion="weighted CE plus 0.4 times binary-class soft Dice loss",
        validation_priority=[
            "fewest real protections over 2% and negative activations",
            "highest safe real count",
            "fewest unsafe composite",
            "highest safe swaps",
            "best real foreground mIoU",
            "earliest",
        ],
        torch=torch.__version__,
        cuda=torch.version.cuda,
        opencv=cv2.__version__,
        numpy=np.__version__,
        hardware=torch.cuda.get_device_name(),
        model_training="boxes only",
        images_from_test=0,
        hardware_commands=0,
    )
    save(BASE / "recipe.json", recipe)
    traces = {cam: fit(cam, recipe) for cam in ORIG}
    save(
        BASE / "fit.json",
        dict(
            config=sha(BASE / "recipe.json"),
            history=traces,
            finished=time.time(),
            peak_bytes=torch.cuda.max_memory_allocated(),
            hardware_commands=0,
        ),
    )
