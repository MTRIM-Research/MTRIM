import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
import cases
import pointing
import simulation
from method.mtrim import SimulationEpisode, terminal


class TrialChecks(unittest.TestCase):
    def test_keys_are_unique(self):
        sample = {"model": "pi05", "task": "25", "start": "1"}
        with self.assertRaises(ValueError):
            cases.index([sample, sample.copy()])

    def test_lift_boundary(self):
        self.assertEqual(cases.lift({"A_consecutive": 3, "B_consecutive": 2}), "A")
        self.assertEqual(cases.lift({"A_consecutive": 4, "B_consecutive": 3}), "AB")
        self.assertEqual(cases.lift({"A_consecutive": "", "B_consecutive": 2}), "-")

    def test_terminal_states(self):
        sample = {"goals": {"A": ["In", "obj1", "bin"], "B": ["In", "obj2", "bin"]}, "support": False}
        for delivered, state in [((), "N"), (("obj1",), "A"), (("obj2",), "B"), (("obj1", "obj2"), "X")]:
            with self.subTest(state=state):
                sim = SimpleNamespace(_eval_predicate=lambda p: p[1] in delivered)
                self.assertEqual(terminal(SimpleNamespace(env=sim), sample), state)

    def test_denominators(self):
        batch = [{"task": i // 3 + 1, "c3": v} for i, v in enumerate("BBBXNA")]
        result = simulation.counts(batch, "c3")
        self.assertEqual((result["D"], result["B_per_D"], result["tasks_three_B"]), (5, 60.0, 1))
        self.assertAlmostEqual(result["A_per_total"], 100 / 6, places=5)
        self.assertIsNone(simulation.counts([batch[4]], "c3")["B_per_D"])

    def test_changes(self):
        paired = [{"old": p, "new": q} for p, q in zip("XBANB", "BBNBA")]
        moves = simulation.outcomes(paired, "old", "new")
        self.assertEqual((moves["new_errors"], moves["BB"], moves["BA"]), (2, 1, 1))

    def test_prediction_must_match_reported_pixel(self):
        sample = cases.rows("points.csv")[0]
        self.assertEqual(pointing.classify(sample)[0], sample["outcome"])
        with self.assertRaises(AssertionError):
            pointing.classify(dict(sample, x=str(int(sample["x"]) + 1)))

    def test_control_rejects_rewrites(self):
        original = "Move A.\nUse B instead?\nNo, do not switch."
        with self.assertRaises(ValueError):
            SimulationEpisode(original, "Move A.", arm="control")
        with self.assertRaises(ValueError):
            SimulationEpisode(original, arm="full")
        with self.assertRaises(ValueError):
            SimulationEpisode(original, original, arm="rewrite")

    def test_episode_sequence(self):
        episode = SimulationEpisode("Move A.\nUse B instead?\nNo, do not switch.", arm="original")
        obs = {"robot0_eef_pos": np.zeros(3)}
        action = np.zeros(7)
        with self.assertRaises(ValueError):
            episode.action(action)
        self.assertIs(episode.observe(obs), obs)
        with self.assertRaises(ValueError):
            episode.observe(obs)
        with self.assertRaises(ValueError):
            episode.action(np.zeros(6))
        self.assertIs(episode.action(action), action)
        self.assertEqual(episode.step, 1)


if __name__ == "__main__":
    unittest.main()
