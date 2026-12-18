import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "method" / "ops")]
import cases
from mtrim11_transfer import MAX_DELTA, Transfer

FOLDER = ROOT / "results" / "RQ3" / "records" / "replay"


def verify(model, trials):
    entries = cases.lines(FOLDER / (model + ".jsonl"))
    with np.load(FOLDER / (model + ".npz"), allow_pickle=False) as z:
        proposed = z["proposed"]
        observed = z["observed"]
    assert proposed.shape == (len(observed), 7) and observed.shape[1:] == (3,)
    assert np.isfinite(proposed).all() and np.isfinite(observed).all()
    seen = set()
    start = changes = modified = 0
    peak = 0.0
    for row in entries:
        key = cases.key(row)
        arm = row["arm"]
        assert key[0] == model and arm in ("control", "full") and (key, arm) not in seen
        seen.add((key, arm))
        trial = trials[key]
        assert trial[arm + "_trace"] == row["source"]
        assert row["offset"] == start and int(trial[arm + "_steps"]) == row["steps"] > 0
        stop = start + row["steps"]
        actions = proposed[start:stop]
        points = observed[start:stop]
        expected = row["events"]
        assert expected["variant"] == "adaptive"
        state = Transfer("adaptive", expected["scene"])
        replay = np.array([state.step(p, a) for p, a in zip(points, actions)], dtype="<f8")
        assert replay.shape == (row["steps"], 7)
        assert np.array_equal(replay[:, 3:], actions[:, 3:])
        assert np.max(np.abs(replay - actions)) <= MAX_DELTA + 1e-12
        assert state.detail() == expected, (key, arm, "event discrepancy")
        assert len(state.edited) == int(trial[arm + "_action_edits"])
        recorded = np.array(actions, dtype="<f8", copy=True)
        assert len(row["translations"]) == len(state.edited)
        if state.edited:
            recorded[state.edited, :3] = row["translations"]
        assert hashlib.sha256(recorded.tobytes()).hexdigest() == row["expected_sha256"], (key, arm)
        assert np.flatnonzero((recorded != actions).any(axis=1)).tolist() == state.edited
        delta = float(np.max(np.abs(replay - recorded)))
        assert delta <= 1e-12, (key, arm, delta)
        peak = max(peak, delta)
        changes += len(state.edited)
        modified += int(bool(state.edited))
        start = stop
    assert start == len(proposed)
    assert seen == {(k, a) for k in trials if k[0] == model for a in ("control", "full")}
    print(f"{model}: {len(seen)} episodes, {start:,} steps, {changes} edits in {modified} episodes, max |Δ| {peak:.3g}.")


def main():
    if not __debug__:
        raise SystemExit("Assertions are required.")
    parser = argparse.ArgumentParser(description="Replay recorded simulator interventions offline.")
    parser.add_argument("--model", choices=cases.MODELS)
    model = parser.parse_args().model
    trials = cases.index(cases.rows("ablation.csv"))
    assert len(trials) == 1800
    for name in (model,) if model else cases.MODELS:
        verify(name, trials)


if __name__ == "__main__":
    main()
