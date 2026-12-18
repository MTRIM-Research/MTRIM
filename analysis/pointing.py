from functools import lru_cache
import cv2
from cases import rows, index
from readout import point
from reference import reference, VAL


@lru_cache(None)
def maps(layout, cam, goal):
    mask = reference(layout, cam)
    target = (mask == VAL[goal]).astype("uint8")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    inner = cv2.erode(target, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    outer = cv2.dilate(target, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return mask, inner, outer


def classify(r):
    status, xy, scaled = point(
        r["model"], r["prefix"] + r["continuation"], int(r["width"]), int(r["height"])
    )
    assert status == "point"
    assert xy == (int(r["x"]), int(r["y"]))
    assert tuple(map(float, scaled)) == (float(r["norm_x"]), float(r["norm_y"]))
    goal = r["goal"]
    mask, inner, outer = maps(r["layout"], r["camera"], goal)
    assert mask.shape == (int(r["height"]), int(r["width"]))
    x, y = xy
    label = "hit" if mask[y, x] == VAL[goal] else "other" if mask[y, x] != 0 else "background"
    assert (
        label == r["outcome"] and int(r["inner"]) == inner[y, x] and int(r["outer"]) == outer[y, x]
    )
    return label, int(inner[y, x]), int(outer[y, x])


def analyze():
    data = rows("points.csv")
    records = index(
        data,
        lambda r: (r["model"], r["method"], r["layout"], r["observation"], r["goal"], r["camera"]),
    )
    assert len(records) == 1200
    frames = {}
    summary = []
    decisions = []
    for model in ("molmo", "r15"):
        for method in ("dialogue", "rewrite", "mtrim"):
            local = []
            for layout in "AB":
                for j in range(25):
                    tag = f"{layout}{j:02d}"
                    for goal in "GY":
                        item = dict(
                            model=model, method=method, layout=layout, observation=tag, goal=goal
                        )
                        inside = outside = 1
                        for cam in ("front", "wrist"):
                            r = records[model, method, layout, tag, goal, cam]
                            digest = r["raw_frame_sha"]
                            assert frames.setdefault((tag, cam), digest) == digest
                            item[cam], lo, hi = classify(r)
                            inside *= lo
                            outside *= hi
                        labels = (item["front"], item["wrist"])
                        item["both"] = int(labels == ("hit", "hit"))
                        item["wrong"] = int("other" in labels)
                        item["background_only"] = 1 - item["both"] - item["wrong"]
                        item["inner"] = inside
                        item["outer"] = outside
                        local.append(item)
            assert len(local) == 100
            decisions.extend(local)
            answer = dict(model=model, method=method, decisions=len(local))
            for cam in ("front", "wrist"):
                answer[cam] = sum(r[cam] == "hit" for r in local)
            for layout in "AB":
                answer["both_" + layout] = sum(r["both"] for r in local if r["layout"] == layout)
            for field in ("both", "wrong", "background_only", "inner", "outer"):
                answer[field] = sum(r[field] for r in local)
            for goal in "GY":
                answer["both_" + goal] = sum(r["both"] for r in local if r["goal"] == goal)
            answer["both_goals_per_pair"] = sum(
                local[i]["both"] * local[i + 1]["both"] for i in range(0, len(local), 2)
            )
            assert answer["both"] + answer["wrong"] + answer["background_only"] == 100
            summary.append(answer)
    assert len(frames) == 100
    return {"rq4_summary": summary, "rq4_decisions": decisions}
