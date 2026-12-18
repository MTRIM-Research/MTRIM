import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path[:0] = [str(BASE / "ops"), str(BASE / "real")]


def check_inputs(dialogue, command):
    if not isinstance(dialogue, str) or len(dialogue.splitlines()) != 3:
        raise ValueError("A three-line dialogue is required")
    if not command or not command.strip() or len(command.splitlines()) != 1:
        raise ValueError("The rewrite must be a nonempty single command")


class Rewriter:
    def __init__(self, weights=None, device="cpu"):
        import torch
        from safetensors.torch import load_file
        from mtrim100_fit import adapter, previous_code

        if not __debug__:
            raise RuntimeError("Enable Python assertions")
        direct, train, core = previous_code()
        import fetch

        if weights is not None:
            fetch.W = Path(weights).resolve()
        checkpoint = BASE / "language" / "epoch1.safetensors"
        recipe = json.loads((BASE / "language" / "recipe.json").read_bytes())
        if (
            hashlib.sha256(checkpoint.read_bytes()).hexdigest() != recipe["checkpoint"]
            or recipe["base_version"] != fetch.REV
            or direct.SYSTEM != recipe["system"]
        ):
            raise ValueError("Inconsistent adapter, base revision or prompt")
        self.tok, self.net, self.info = core.open_local(device=device)
        params = adapter(self.net, train)
        supplied = load_file(str(checkpoint), device="cpu")
        if set(params) != set(supplied):
            raise ValueError("Incompatible adapter parameters")
        with torch.no_grad():
            for key, param in params.items():
                param.copy_(supplied[key])
        self.net.eval().requires_grad_(False)
        self.direct, self.core = direct, core

    def __call__(self, dialogue):
        from mtrim100_fit import predict

        if len(dialogue.splitlines()) != 3:
            raise ValueError("A three-line dialogue is required")
        (row,) = predict(self.direct, self.core, self.net, self.tok, [dialogue])
        if not row["valid"]:
            raise ValueError("Generation did not yield a complete command")
        return row["output"]


class SimulationEpisode:
    def __init__(self, dialogue, rewrite=None, arm="full", visual=None):
        if not __debug__:
            raise RuntimeError("Enable Python assertions")
        if arm not in {"original", "control", "rewrite", "full"}:
            raise ValueError("Unknown configuration")
        if arm in {"rewrite", "full"}:
            check_inputs(dialogue, rewrite)
            self.command = rewrite
        elif rewrite is not None or len(dialogue.splitlines()) != 3:
            raise ValueError("Only the original dialogue is allowed for this configuration")
        else:
            self.command = dialogue
        self.arm = arm
        self.controller = None
        if arm in {"full", "control"}:
            from mtrim11_feedback import Feedback
            from mtrim3_window import Wrist

            self.controller = Feedback(
                visual if visual is not None else Wrist(), dialogue, self.command, "adaptive"
            )
        self.step = 0
        self.position = None

    def observe(self, obs):
        if self.position is not None:
            raise ValueError("Supply the action for the previous observation first")
        pos = np.array(obs["robot0_eef_pos"], dtype=float, copy=True)
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError("Invalid end-effector position")
        self.position = pos
        f = self.controller
        if f is None:
            return obs
        if self.step < f.steps:
            raw = obs["agentview_image"]
            frame = f.front(raw[::-1, ::-1], self.step)
            obs = dict(obs, agentview_image=np.ascontiguousarray(frame[::-1, ::-1]))
        from mtrim3_window import MAX_STEP

        if self.step < MAX_STEP:
            obs = f.hand.it(obs, self.step)
        return obs

    def action(self, proposed):
        if self.position is None:
            raise ValueError("Call observe before each simulator action")
        vector = np.asarray(proposed)
        if vector.shape != (7,) or not np.isfinite(vector).all():
            raise ValueError("Invalid simulator action")
        result = (
            self.controller.action(self.step, self.position, proposed)
            if self.controller is not None
            else proposed
        )
        self.step += 1
        self.position = None
        return result


def terminal(env, sample):
    from direct_inputs import support

    valid = {}
    for candidate, goal in sample["goals"].items():
        predicate = [value.lower() for value in goal]
        valid[candidate] = bool(env.env._eval_predicate(predicate)) and (
            not sample["support"] or support(env, predicate[1])
        )
    flags = valid.get("A", False), valid.get("B", False)
    return {(True, False): "A", (False, True): "B", (True, True): "X", (False, False): "N"}[flags]


class PointingViews:
    def __init__(self):
        from mtrim_updated import DualViews22

        self.model = DualViews22()

    def prepare(self, front, wrist, dialogue, rewrite):
        check_inputs(dialogue, rewrite)
        for frame in (front, wrist):
            if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
                raise ValueError("Expected 640 by 480 RGB camera frames")
        return self.model.prepare(front, np.rot90(wrist).copy(), dialogue, rewrite)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Rewrite one three-line dialogue locally")
    p.add_argument("--weights", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("lines", nargs=3, metavar="TURN")
    options = p.parse_args()
    print(Rewriter(options.weights, options.device)("\n".join(options.lines)))
