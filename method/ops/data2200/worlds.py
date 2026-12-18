from spec import *
import math, collections, sys

PI = math.pi
SU = {"plate": "plate", "basket": "basket", "tray": "wooden_tray", "counter": "wooden_cabinet"}
SU.update(
    upper_surface="wooden_two_layer_shelf",
    box_surface="white_storage_box",
    black_book="black_book",
    yellow_book="yellow_book",
)
FX = {"wooden_cabinet", "wooden_two_layer_shelf", "desk_caddy"}
ORIENTATION = {"left": (0, -1), "right": (0, 1), "front": (1, 0)}


def spec(t):
    a = t["A"]
    b = t["B"]
    f = t["family"]
    tid = t["task"]
    theme = a["theme"]
    left = 1 if int(sha([tid, "flip"])[:2], 16) % 2 else -1
    targets = [a["target"], b["target"]]
    scene = {}
    goals = []
    init = []
    rel = []
    sites = set()
    zones = {}
    loads = {}

    def put(id_, name, x, y, yaw=0):
        assert id_ not in scene
        scene[id_] = dict(kind=name, point=[round(x, 5), round(y, 5)], yaw=yaw)
        return id_

    def site(n, suffix):
        sites.add((n, suffix))
        return n + "_" + suffix

    def dest(id_, target, x, y):
        name = SU[target]
        put(id_, name, x, y, PI if target == "counter" else 0)
        if target in ("counter", "upper_surface", "box_surface"):
            return ["On", site(id_, "top_side")]
        if target in ("plate", "black_book", "yellow_book"):
            return ["On", id_]
        return ["In", site(id_, "contain_region")]

    def transfer(n, p):
        return [p[0], n, p[1]]

    def zone(id_, ref, side):
        (dx, dy) = ORIENTATION[side]
        (x, y) = scene[ref]["point"]
        zones[id_] = dict(
            pt=[round(x + 0.155 * dx, 4), round(y + 0.155 * dy, 4)],
            half=0.069,
            anchor=ref,
            side=side,
        )
        return ["On", "main_table_" + id_]

    if f in ("item", "item_region"):
        for j, g in enumerate((a, b)):
            y = left * (1 - 2 * j) * 0.146
            put(
                "piece" + str(j),
                g["theme"],
                0.054 if targets[0][0] in ("counter", "upper_surface") else -0.144,
                y,
            )
        if f == "item":
            d = dest(
                "receiver",
                targets[0][0],
                -0.183 if targets[0][0] in ("counter", "upper_surface") else 0.101,
                0,
            )
        else:
            (_, side, cue) = targets[0]
            (dx, dy) = ORIENTATION[side]
            put("landmark", cue, 0.055 - 0.1 * dx, -0.077 * dy)
            d = zone("delivery", "landmark", side)
        goals = [transfer("piece" + str(j), d) for j in range(2)]
    else:
        raise ValueError(f)
    assert len(goals) == 2 and goals[0] != goals[1]
    return dict(
        task=tid,
        pair=tid,
        semantic_key=t["semantic_key"],
        axis=(
            "drawer"
            if f in ("open", "close")
            else "object" if goals[0][1] != goals[1][1] else "destination"
        ),
        domain=t["domain"],
        family=f,
        objects=scene,
        goals=goals,
        init=init,
        nearer=rel,
        loads=loads,
        zones=zones,
        sites=sorted(map(list, sites)),
        horizon={
            "item": 280,
            "item_region": 300,
            "position": 300,
            "destination": 400,
            "side": 400,
            "open": 300,
            "close": 400,
            "store": 400,
            "retrieve": 400,
            "caddy": 400,
            "shelf": 400,
        }[f],
    )


def bddl(w):
    reg = []
    fixed = ["main_table - table"]
    mov = []
    on = []
    group = collections.defaultdict(list)

    def rect(n, x, y, h, yaw=None):
        box = " ".join((f"{i:.6f}" for i in (x - h, y - h, x + h, y + h)))
        y = f" (:yaw_rotation (({yaw:.12f} {yaw:.12f})))" if yaw is not None else ""
        return f"({n} (:target main_table) (:ranges (({box}))){y})"

    for n, e in sorted(w["objects"].items()):
        group[e["kind"]].append(n)
        reg.append(rect("src_" + n, *e["point"], 0.023, e["yaw"]))
        on.append(f"(On {n} main_table_src_{n})")
    for k, v in sorted(group.items()):
        (fixed if k in FX else mov).append(" ".join(v) + " - " + k)
    for n, z in w["zones"].items():
        reg.append(rect(n, *z["pt"], z["half"]))
    for k, s in w["sites"]:
        reg.append(f"({s} (:target {k}))")
    for e in w["init"]:
        on.append("(" + " ".join(e) + ")")

    def block(k, v):
        return "  (:" + k + "\n    " + "\n    ".join(v) + "\n  )\n"

    return (
        "(define (problem LIBERO_Tabletop_Manipulation)\n  (:domain robosuite)\n  (:language Perform the requested task)\n"
        + block("regions", reg)
        + block("fixtures", fixed)
        + block("objects", mov)
        + block("obj_of_interest", sorted(w["objects"]))
        + block("init", on)
        + "  (:goal (And ("
        + " ".join(w["goals"][0])
        + ")))\n)\n"
    )
