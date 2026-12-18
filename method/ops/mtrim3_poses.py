from mtrim3_scope import data, ROOT, VIS, FRONT, OUT, read, sha, raw, save, CHECK
import sys, random, numpy as np


def export(split):
    d = data(split)
    p = ROOT / "cache" / ("mtrim2-dev-" + split + "-01")
    assert (p / "end.utc").is_file()
    meta = read(p / "protocol.json")
    assert meta["split"] == split and meta["mode"] == "context"
    rows = read(FRONT / (split + "-commands.json"))["items"]
    assert len(rows) == (29 if split == "train" else 100)
    arms = {}
    for row in rows:
        i = row["index"]
        for name in ("context", "original") if split == "train" else ("original",):
            folder = p / name / "rollouts" / (d.tasks[i]["task"] + "-c3-A-0")
            rec = read(folder / "outcome.json")
            assert rec["task"] == d.tasks[i]["task"] and rec["instruction"] == row["command"]
            assert rec["steps"] >= 30 and rec["trace_sha"] == sha(
                (folder / "trajectory.npz").read_bytes()
            )
            with np.load(folder / "trajectory.npz", allow_pickle=False) as f:
                q = f["state"][rec["wait"] : rec["wait"] + 31, 1:10].copy()
                assert q.shape == (31, 9) and np.isfinite(q).all()
            contacts = read(folder / "contact.json")
            first = min([contacts[k]["first_contact"] or 500 for k in "AB"])
            arms[i, name] = (q, rec["trace_sha"], first)
    use = sorted(arms)
    g = random.Random(173)
    samples = []
    for i, t in enumerate(d.tasks):
        k = g.choice(use) if split == "train" else (i, "original")
        (a, b) = (g.randint(10, 19), g.randint(20, 30)) if split == "train" else (15, 30)
        (series, trace, contact) = arms[k]
        samples.append(
            dict(
                index=i,
                task=t["task"],
                record_index=k[0],
                mode=k[1],
                steps=[a, b],
                trace=trace,
                q=[series[j].tolist() for j in (a, b)],
                contact_by=[contact <= j for j in (a, b)],
            )
        )
    dst = OUT / (split + "-joints.json")
    print(
        split,
        len(samples),
        len(arms),
        sum((sum(r["contact_by"]) for r in samples)),
        save(
            dst,
            dict(
                source=CHECK[split],
                seed=173,
                reference=sha((p / "protocol.json").read_bytes()),
                poses=samples,
            ),
        ),
    )


if __name__ == "__main__":
    export(sys.argv[1])
