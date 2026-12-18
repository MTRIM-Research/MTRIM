import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"train": 2000, "val": 100, "test": 100}
VOCAB = {
    "alphabet_soup": ("alphabet soup", "字母汤罐头"),
    "bbq_sauce": ("barbecue sauce", "烧烤酱"),
    "butter": ("butter", "黄油"),
    "chocolate_pudding": ("chocolate pudding", "巧克力布丁"),
    "cookies": ("cookie box", "饼干盒"),
    "cream_cheese": ("cream cheese", "奶油奶酪"),
    "ketchup": ("ketchup", "番茄沙司"),
    "macaroni_and_cheese": ("macaroni box", "通心粉盒"),
    "milk": ("milk", "牛奶"),
    "orange_juice": ("orange juice", "橙汁"),
    "popcorn": ("popcorn", "爆米花"),
    "salad_dressing": ("salad dressing", "沙拉酱"),
    "tomato_sauce": ("tomato sauce can", "番茄酱罐头"),
    "akita_black_bowl": ("black bowl", "黑碗"),
    "white_bowl": ("white bowl", "白碗"),
    "glazed_rim_porcelain_ramekin": ("ramekin", "烤盅"),
    "red_coffee_mug": ("red mug", "红杯"),
    "porcelain_mug": ("white mug", "白杯"),
    "white_yellow_mug": ("yellow and white mug", "黄白双色杯"),
    "wine_bottle": ("wine bottle", "葡萄酒瓶"),
    "moka_pot": ("coffee pot", "摩卡壶"),
    "black_book": ("black book", "黑色书"),
    "yellow_book": ("yellow book", "黄色书"),
    "white_storage_box": ("white box", "白色收纳盒"),
}
M = list(VOCAB)[:20]
FOOD = M[:13]
CUES = list(VOCAB)
SMALL = ["butter", "cream_cheese", "chocolate_pudding", "popcorn"]
BOOKS = ["black_book", "yellow_book"]
CADDY = FOOD + BOOKS + ["white_bowl", "glazed_rim_porcelain_ramekin"]
SUPPORT = {
    "plate": ("on the plate", "盘子上"),
    "tray": ("in the tray", "托盘里"),
    "basket": ("in the basket", "篮子里"),
    "counter": ("on top of the cabinet", "柜顶"),
}
ELIGIBLE = {"plate": M[:19], "tray": M[:19], "basket": M[:13] + M[14:16], "counter": M[:19]}
SUPPORT.update(
    upper_surface=("on top of the shelf", "置物架顶面"),
    box_surface=("on top of the white box", "白色收纳盒顶面"),
    black_book=("on the black book", "黑色书上"),
    yellow_book=("on the yellow book", "黄色书上"),
)
ELIGIBLE.update({k: M[:19] for k in ("upper_surface", "box_surface", "black_book", "yellow_book")})
SIDES = {
    "left": ("to the left of", "左侧"),
    "right": ("to the right of", "右侧"),
    "front": ("in front of", "前方"),
}
LEVELS = {"top": "最上层", "middle": "中层", "bottom": "最下层"}
BAYS = {"left": "左格", "right": "右格", "upper": "上层", "lower": "下层"}


def canon(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(x):
    return hashlib.sha256(canon(x).encode()).hexdigest()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def order(seq, *salt):
    return sorted(seq, key=lambda x: sha(["stair-3", *salt, x]))


def rowfile(f, rows):
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("".join((canon(r) + "\n" for r in rows)), encoding="utf-8")


def pair_key(a, b):
    assert a != b
    return sha(sorted([a, b], key=canon))


def g(verb, theme, target, source=None):
    return dict(verb=verb, theme=theme, source=source, target=target)


def place(x, z, origin=None):
    return g("place", x, z, origin)


def obj(x):
    return "the " + VOCAB[x][0]


def zh(x):
    return VOCAB[x][1]


def code(goal, lang=0):
    (v, x, o, t) = map(goal.get, ("verb", "theme", "source", "target"))
    k = t[0]
    assert not o and v == "place"
    item = obj(x)
    name = zh(x)
    if k == "region":
        en = SIDES[t[1]][0] + " " + obj(t[2])
        cn = zh(t[2]) + SIDES[t[1]][1]
    else:
        (en, cn) = SUPPORT[k]
        if len(t) > 1:
            en += " by " + obj(t[1])
            cn = zh(t[1]) + "旁的" + cn
    if o:
        return ("Take " + item + " and put it " + en + ".", "把" + name + "放到" + cn)[lang]
    return ("Put " + item + " " + en + ".", "把" + name + "放到" + cn)[lang]
