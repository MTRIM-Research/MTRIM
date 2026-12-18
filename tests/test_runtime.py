import csv
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from method.mtrim import PointingViews, Rewriter, SimulationEpisode


@unittest.skipUnless(find_spec("torch") and find_spec("PIL"), "Install the runtime dependencies")
class RuntimeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        torch.set_num_threads(2)

    def test_frozen_views(self):
        from mtrim3_window import Wrist

        raw = "Put the tomato sauce can in the basket.\nUse the orange juice instead?\nNo, do not switch."
        module = Wrist()
        for arm in ("control", "full"):
            with self.subTest(arm=arm):
                rewritten = raw.splitlines()[0] if arm == "full" else None
                episode = SimulationEpisode(raw, rewritten, arm, module)
                self.assertEqual(episode.command, rewritten or raw)
                original = np.zeros((256, 256, 3), dtype=np.uint8)
                observed = episode.observe(
                    dict(agentview_image=original, robot0_eye_in_hand_image=original, robot0_eef_pos=np.array([0, 0, 1.1]))
                )
                for name in ("agentview_image", "robot0_eye_in_hand_image"):
                    self.assertEqual(observed[name].shape, original.shape)
                    if arm == "control":
                        np.testing.assert_array_equal(observed[name], original)
                u = np.zeros(7)
                np.testing.assert_array_equal(episode.action(u), u)

    def test_feedback_bounds(self):
        from mtrim11_transfer import MAX_DELTA, Transfer

        run = Transfer("adaptive", {"kind": "basket", "target": [0.0, 0.35], "destination": [0.0, 0.0]})
        u = np.array([0.0, 0.0, 0.0, 0.1, -0.1, 0.12, 1.0])
        for k in range(32):
            v = run.step([0.0, 0.35, 0.98 if k == 0 else 1.24], u)
            np.testing.assert_array_equal(v[3:], u[3:])
            self.assertLessEqual(float(np.max(np.abs(v - u))), MAX_DELTA + 1e-12)
        self.assertEqual(run.edited, [31])
        self.assertLess(v[1], 0.0)
        u[-1] = -1
        np.testing.assert_array_equal(run.step([0.0, 0.35, 1.24], u), u)
        self.assertEqual(run.state, "done")

    def test_two_camera_frames(self):
        obs = np.zeros((480, 640, 3), dtype=np.uint8)
        pair = PointingViews()
        dialogue = json.loads((ROOT / "method/real/dialogues.json").read_bytes())[0]
        views, masks, info = pair.prepare(obs, obs, dialogue, dialogue.splitlines()[0])
        for name, shape in (("front", (480, 640)), ("wrist", (640, 480))):
            self.assertEqual(views[name].shape, (*shape, 3))
            self.assertEqual(masks[name].shape, shape)
            self.assertIn(name, info)

    @unittest.skipUnless(os.getenv("MTRIM_WEIGHTS"), "Set MTRIM_WEIGHTS to the local base model directory")
    def test_rewriter(self):
        from mtrim100_fit import predict

        network = Rewriter(os.environ["MTRIM_WEIGHTS"])
        with (ROOT / "results/RQ2/records/instructions.csv").open(encoding="utf8", newline="") as f:
            targets = {r["dialogue"]: r["rewrite"] for r in csv.DictReader(f)}
        self.assertEqual(len(targets), 100)
        generated = predict(network.direct, network.core, network.net, network.tok, list(targets))
        self.assertEqual([r["output"] for r in generated if r["valid"]], list(targets.values()))
        prompts = json.loads((ROOT / "method/real/dialogues.json").read_bytes())
        for i, prompt in enumerate(prompts):
            self.assertEqual(network(prompt), prompts[(0, 2, 2, 0)[i]].splitlines()[0])


if __name__ == "__main__":
    unittest.main()
