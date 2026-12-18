from collections import Counter
import numpy as np
from cases import MODELS, BASES, STATES, CONDITIONS, lift

SEED = 20261217
N = 10000
DRAWS = np.vstack(
    (
        np.ones(100, dtype=np.int64),
        np.random.default_rng(SEED).multinomial(100, np.full(100, 0.01), size=N),
    )
)


def pct(b, d):
    return round(100 * b / d, 6) if d else None


def counts(items, arm):
    y = Counter(r[arm] for r in items)
    n = len(items)
    d = n - y["N"]
    affected = Counter(r["task"] for r in items if r[arm] == "B")
    return dict(
        arm=arm,
        total=n,
        **{t: y[t] for t in STATES},
        D=d,
        B_per_D=pct(y["B"], d),
        A_per_total=pct(y["A"], n),
        tasks_with_B=len(affected),
        tasks_three_B=sum(x == 3 for x in affected.values())
    )


def rates(items, arm):
    hist = np.zeros((100, 2), dtype=np.int64)
    for r in items:
        hist[r["task"] - 1] += (int(r[arm] == "B"), int(r[arm] != "N"))
    b, d = (DRAWS @ hist).T
    return np.divide(100 * b, d, where=d > 0, out=np.full(len(d), np.nan))


def interval(v):
    valid = v[1:][np.isfinite(v[1:])]
    a, b = np.quantile(valid, [0.025, 0.975]) if valid.size else (None, None)
    return dict(diff_pp=v[0], low=a, high=b, valid=len(valid))


def paired(items, before, after):
    q = [r for r in items if "N" not in (r[before], r[after])]
    return dict(
        both_complete=len(q),
        before_B=sum(r[before] == "B" for r in q),
        after_B=sum(r[after] == "B" for r in q),
        **interval(rates(q, after) - rates(q, before))
    )


def simultaneous(contrasts, scaled):
    a = np.column_stack(list(contrasts.values()))
    valid = a[1:][np.isfinite(a[1:]).all(1)]
    assert len(valid) >= 9500 and np.isfinite(a[0]).all()
    scale = valid.std(0, ddof=1) if scaled else np.ones(a.shape[1])
    assert (scale > 0).all()
    q = np.quantile(np.max(np.abs((valid - a[0]) / scale), axis=1), 0.95)
    results = []
    for i, ((model, arm), v) in enumerate(contrasts.items()):
        if model == "all":
            continue
        lo, hi = np.clip(v[0] + np.array([-1.0, 1.0]) * q * scale[i], -100, 100)
        results.append(
            dict(
                model=model,
                reference=arm,
                **interval(v),
                sim_low=lo,
                sim_high=hi,
                valid_joint=len(valid),
                family=len(contrasts)
            )
        )
    return results


def outcomes(items, source, target):
    moves = Counter(r[source] + r[target] for r in items)
    return dict(
        before=source,
        after=target,
        **{s + t: moves[s + t] for s in STATES for t in STATES},
        new_errors=sum(moves[s + "B"] for s in "AXN")
    )


def original(model, items, tables):
    add = lambda k, **x: tables[k].append(dict(model=model, **x))
    for arm in ("coverage", "c3"):
        add("rq1_coverage", **counts(items, arm))
    for cond, target in zip(CONDITIONS, "ABAAB"):
        c = counts(items, cond)
        add(
            "rq1_conditions",
            condition=cond,
            target=target,
            placed_target_only=c[target],
            lift_target_only=sum(lift(r["raw"][cond]) == target for r in items),
            **{s: c[s] for s in "ABXN"}
        )
    for mr, before, after, s, t in [
        ("MR1a", "c1", "c4", "A", "A"),
        ("MR1b", "c2", "c5", "B", "B"),
        ("MR2", "c4", "c5", "A", "B"),
        ("MR3", "c4", "c3", "A", "A"),
    ]:
        sub = [r for r in items if r[before] == s]
        post = Counter(r[after] for r in sub)
        add(
            "rq1_relations",
            relation=mr,
            source=before,
            followup=after,
            eligible=len(sub),
            satisfied=post[t],
            violations=len(sub) - post[t],
            **{state: post[state] for state in STATES}
        )
    switch = [r for r in items if r["c4"] == "A" and r["c5"] == "B"]
    direct = [r for r in switch if r["c1"] == "A" and r["c2"] == "B"]
    for label, sub in [("C4_C5", switch), ("C1_C2_C4_C5", direct)]:
        add(
            "rq1_switch",
            eligible=label,
            distinct_tasks=len({r["task"] for r in sub}),
            **counts(sub, "c3")
        )
    errors = [r for r in items if r["c3"] == "B"]
    add(
        "rq1_decomposition",
        **interval(rates(items, "c3") - rates(items, "c4")),
        **{"from_" + s: sum(r["c4"] == s for r in errors) for s in STATES},
        **{
            "c4_" + s + "_restored": sum(r["c4"] == s and r["full"] == "A" for r in errors)
            for s in STATES
        }
    )
    add("rq1_matched", **paired(items, "c4", "c3"))
    bad = [r for r in switch if r["c3"] == "B"]
    for cutoff in (1, 3, 5):

        def held(r, c):
            return lift(r["raw"][c], cutoff)

        add(
            "rq1_grip",
            min_samples=cutoff,
            c4_B_lift=sum(held(r, "c4") == "B" for r in items),
            c3_B_lift=sum(held(r, "c3") == "B" for r in items),
            c3_B_lift_unfinished=sum(held(r, "c3") == "B" and r["c3"] == "N" for r in items),
            B_after_switch=len(bad),
            A_B_B=sum([held(r, c) for c in ("c4", "c5", "c3")] == ["A", "B", "B"] for r in bad),
        )


def analyze(cases):
    from collections import defaultdict

    tables = defaultdict(list)
    family = {}
    ablations = {}
    for m in MODELS + ("all",):
        group = [r for r in cases if m == "all" or r["model"] == m]
        values = {a: rates(group, a) for a in (*BASES, "control", "rewrite", "full")}
        for b in BASES:
            family[m, b] = values["full"] - values[b]
        if m == "all":
            continue
        original(m, group, tables)
        for a in BASES + ("full",):
            tables["rq2_rates"].append(dict(model=m, **counts(group, a)))
        for a in BASES:
            tables["rq2_transitions"].append(dict(model=m, **outcomes(group, a, "full")))
            tables["rq2_matched"].append(dict(model=m, baseline=a, **paired(group, a, "full")))
        for a in ("original", "control", "rewrite", "full"):
            tables["rq3_rates"].append(dict(model=m, **counts(group, a)))
            for block in ("switch", "existing"):
                sub = [
                    r
                    for r in group
                    if r["c3"] == "B"
                    and (
                        r["c4"] == "B" if block == "existing" else r["c4"] == "A" and r["c5"] == "B"
                    )
                ]
                tables["rq3_errors"].append(dict(model=m, category=block, **counts(sub, a)))
        for b in ("control", "rewrite"):
            ablations[m, b] = values["full"] - values[b]
            tables["rq3_transitions"].append(dict(model=m, **outcomes(group, b, "full")))
    assert len(family) == 21 and len(ablations) == 12
    tables["rq2_effects"] = simultaneous(family, True)
    tables["rq3_effects"] = simultaneous(ablations, False)
    return dict(tables)
