from mtrim100_data import SPLIT, WORK, raw, sha, save, dataset, report
from collections import Counter
import json


def run():
    hashes = {
        "train": "288037d4af7a727039a5c0c9c6e7afd945a534f4115f284d5cf89e8be3127744",
        "val": "70979befb5ccacbb688360b846a391e24521ae13bb96bfc81ff8b0fcbb7b5326",
    }
    teacher = SPLIT / "train/paired_targets.jsonl"
    assert (
        sha(teacher.read_bytes())
        == "c5e659e1326ce83ee199808c14048a3e3a276c96ba311ef9493f73d30180d365"
    )
    paired = {x["task"]: x for x in map(json.loads, teacher.read_text().splitlines())}
    assert len(paired) == 2000
    objects = {}
    allsets = {}
    stats = {}
    for split in ("train", "val"):
        p = SPLIT / split / "tasks.jsonl"
        assert sha(p.read_bytes()) == hashes[split]
        rows = dataset(split)
        tasks = list(map(json.loads, p.read_text().splitlines()))
        assert len(tasks) * 4 == len(rows)
        names = set()
        pairs = set()
        for i, task in enumerate(tasks):
            (a, b, u, v) = rows[4 * i : 4 * i + 4]
            assert {x["n"] for x in (a, b, u, v)} == {task["number"]}
            assert a["output"] == u["output"] and b["output"] == v["output"]
            assert (
                a["input"].rsplit("\n", 1)[0]
                == b["input"].rsplit("\n", 1)[0]
                == u["input"].rsplit("\n", 1)[0]
                == v["input"].rsplit("\n", 1)[0]
            )
            if split == "train":
                ref = paired.pop(task["task"])
                assert (a["input"], a["output"], b["output"]) == (
                    ref["history"],
                    ref["target"],
                    ref["contrast"],
                )
            ask = a["input"].splitlines()[1]
            word = ask.removeprefix("Use ").removesuffix(" instead?")
            assert b["output"].startswith("Put " + word + " ")
            target = b["output"][4 + len(word) :]
            assert a["output"].startswith("Put ") and target and a["output"].endswith(target)
            first = a["output"][4 : -len(target)]
            assert first != word
            obj = task["objects"]
            for k, x in [("piece0", first), ("piece1", word)]:
                assert objects.setdefault(obj[k], x) == x
                names.add(x)
            pairs.add(tuple(sorted([obj["piece0"], obj["piece1"]])))
        answers = {x["output"] for x in rows}
        inputs = {x["input"] for x in rows}
        allsets[split] = dict(answers=answers, inputs=inputs, pairs=pairs)
        stats[split] = dict(
            report(split), manifest=hashes[split], distinct_pairs=len(pairs), names=len(names)
        )
    assert not paired and len(objects) == len(set(objects.values()))
    common = {k: len(s & allsets["val"][k]) for (k, s) in allsets["train"].items()}
    assert not any(common.values()), common
    report_body = dict(
        splits=stats,
        teacher=sha(teacher.read_bytes()),
        train_val_common=common,
        subjects=objects,
        preexisting_pairs_checked=2000,
    )
    receipt = save(WORK / "supervision.json", report_body)
    print(receipt, common, len(objects))


if __name__ == "__main__":
    run()
