import re, json, math
from decimal import Decimal


def point(key, answer, w, h):
    assert key in ("molmo", "r15") and w > 0 and (h > 0)

    def fail(s):
        return (s, None, None)

    if key == "molmo":
        slots = re.findall("<points?\\b", answer)
        if not slots:
            return fail("missing")
        if len(slots) > 1:
            return fail("multiple")
        tag = re.match('^<points\\s+coords="([^"]*)"\\s*/?>', answer)
        if not tag:
            return fail("invalid")
        body = tag[1]
        if ";" in body or len(body.split()) > 4:
            return fail("multiple")
        m = re.fullmatch("\\s*1\\s+1\\s+(\\d+(?:\\.\\d+)?)\\s+(\\d+(?:\\.\\d+)?)\\s*", body)
        if not m:
            return fail("invalid")
        (x, y) = map(Decimal, m.groups())
    else:
        slots = re.findall('"point_2d"\\s*:', answer)
        if not slots:
            return fail("missing")
        if len(slots) > 1:
            return fail("multiple")
        try:
            (t, _) = json.JSONDecoder(parse_int=Decimal, parse_float=Decimal).raw_decode(
                answer.removeprefix("<answer>").lstrip()
            )
        except (ValueError, OverflowError):
            return fail("invalid")
        if not isinstance(t, list) or not t:
            return fail("invalid")
        if len(t) != 1:
            return fail("multiple")
        if not isinstance(t[0], dict) or "point_2d" not in t[0]:
            return fail("invalid")
        v = t[0]["point_2d"]
        if not isinstance(v, list) or len(v) != 2 or any((type(a) != Decimal for a in v)):
            return fail("invalid")
        (x, y) = v
    if not (x.is_finite() and y.is_finite() and (0 <= x <= 1000) and (0 <= y <= 1000)):
        return fail("invalid")
    return (
        "point",
        (min(w - 1, int(x * w / 1000)), min(h - 1, int(y * h / 1000))),
        (float(x), float(y)),
    )


def test():
    for key in ("molmo", "r15"):
        fmt = lambda x, y: (
            '<points coords="1 1 ' + str(x) + " " + str(y) + '">object</points>'
            if key == "molmo"
            else '<answer>[{"point_2d": [' + str(x) + ", " + str(y) + "]}]</answer>"
        )
        for a, b, x, y in [
            (1000, 1000, 639, 479),
            (500, 500, 320, 240),
            (0, 0, 0, 0),
            (250, 750, 160, 360),
            (342.5, 100, 219, 48),
        ]:
            assert point(key, fmt(a, b), 640, 480)[1] == (x, y)
        for a, b in [(-1, 1), (1, 1001), (1001, 200), ("null", "null")]:
            assert point(key, fmt(a, b), 640, 480)[0] == "invalid"
        assert point(key, fmt(500, 700) + fmt(500, 700), 640, 480)[0] == "multiple"
        assert point(key, "a green box", 640, 480)[0] == "missing"
        assert point(key, fmt(500, 700), 480, 640)[1] == (240, 448)
    assert (
        point("r15", '<answer>[{"point_2d":[100,110]},{"point_2d":[100,110]}]</answer>', 640, 480)[
            0
        ]
        == "multiple"
    )
    assert point("molmo", '<points coords="1 1 100 110 2 200 210"/>', 640, 480)[0] == "multiple"


if __name__ == "__main__":
    test()
