# Running MTRIM

[The entry points](mtrim.py) expose a local dialogue rewriter, a simulator wrapper and a paired-camera transform. The simulator wrapper receives the proposed action from a caller-supplied policy. The [offline replay](../replay.py) runs the controller directly on recorded proposals.

## Local inference

Use a separate Python 3.10 environment for the following example. Run from the repository root. Install a PyTorch build suitable for the host. The inference check used PyTorch 2.11.0, Transformers 5.3.0, NumPy 1.26.4 and OpenCV 4.11.0.86 on Linux. The CPU code uses float32. GPU language inference uses bfloat16.

```sh
python -m pip install -r requirements-runtime.txt
python - <<'PY'
from huggingface_hub import snapshot_download
from method.rewriter.fetch import FILES, NAME, REV, W

snapshot_download("Qwen/" + NAME, revision=REV, allow_patterns=list(FILES), local_dir=W)
PY
python -B method/ops/mtrim100_fit.py check
python -B method/mtrim.py \
  'Put the tomato sauce can in the basket.' \
  'Use the orange juice instead?' \
  'No, do not switch.'
```

The example returns `Put the tomato sauce can in the basket.` Only the download needs network access after package installation. The loader checks the model files against [the pinned revision and digests](rewriter/fetch.py) and verifies the adapter. For an existing offline copy use `--weights /path/to/Qwen2.5-0.5B-Instruct` with the command above. To check all 100 test rewrites against the released outputs and four box dialogue variants, run the optional test suite with the following setting.

```sh
MTRIM_WEIGHTS="$PWD/method/weights/Qwen2.5-0.5B-Instruct" python -B -m unittest discover -s tests
```

## Component 1 · Resolve the final instruction

[Training and validation pairs](language/) map complete three-line dialogues to individual commands. [The generator](ops/mtrim100_data.py) creates two rejection–acceptance pairs for each task, yielding 8,000 training and 400 validation dialogues. The rewriter generates the command tokens directly. It receives no simulator labels, target indices or images.

The [training program](ops/mtrim100_fit.py) fits a rank-8 low-rank adapter to the frozen [Qwen2.5-0.5B-Instruct base](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). The [protocol](vf3/mtrim/protocol.md) specifies the schedule, paired ordering, answer-token loss and checkpoint selection rule. [The selected weights](language/epoch1.safetensors) come from epoch 1. The [training summaries](language/fit/) record the other checkpoints, which are not distributed. The Qwen base is obtained separately under [its upstream license](language/QWEN-LICENSE.txt). The adapter contains the learned changes to the projections.

The `check` phase reads the training split, verifies the prompt, tokenizer and supervised positions, and runs a CPU forward pass. Training is optional and requires a single visible GPU with bfloat16 support. To start a fresh run, use an isolated checkout with the default weight directory and no existing `method/vf3/mtrim/direct100`. Run `python -B method/ops/mtrim100_fit.py` with `pilot`, `train` and `validate` as successive arguments in separate invocations. Pilot checks three optimization steps. Validation selects the checkpoint before test prediction. These phases create a new run and do not overwrite the distributed adapter. Reproducing the statistics uses the recorded predictions.

## Component 2 · Process observations and intervene during execution

The [front](ops/mtrim2_window.py) and [wrist](ops/mtrim3_window.py) networks operate on the two simulator RGB observations. Each identifies the requested and declined candidates using the original dialogue and the selected single command. [The region rule](ops/mtrim2_net.py) checks the predicted support and separation before changing any pixels. For up to 90 steps the front view uses its initial mask with a check for scene changes. The wrist view recomputes its mask for up to 30 steps. The [front network](vf3/mtrim/round2/vision/) and [wrist network](vf3/mtrim/round3/vision/) have 19 classes. Model selection records, recipes and fitted parameters are included.

[The observer](ops/mtrim11_observer.py) estimates an applicable tray or basket destination. [The controller](ops/mtrim11_transfer.py) checks [progress and lift conditions](ops/mtrim11_stall.py) using the end-effector position and the proposed gripper command. Only a qualifying episode can receive a correction. Corrections change the three translation components by at most 0.35 per coordinate and leave rotation and the gripper command unchanged. The controller stops correcting after at most 100 steps. These parameters apply to the simulator action convention.

Create a fresh `SimulationEpisode` for every reset. After settling, call `observe` before each proposed action and `action` before advancing the simulator. Supply raw `agentview_image` and `robot0_eye_in_hand_image` arrays as 256 × 256 × 3 unsigned RGB bytes and `robot0_eef_pos` as three numbers. The wrapper handles the image orientation. Give the policy only the processed observation and `episode.command`. The environment remains responsible for the initial state, settling, action chunk decoding, termination and step budget. The evaluator alone uses the goal metadata.

```python
from dataset.reader import IntentDataset
from method.mtrim import Rewriter, SimulationEpisode

case = IntentDataset("test").get(24, "c3", 0)
dialogue = case["instruction"]
rewrite = Rewriter()(dialogue)
episode = SimulationEpisode(dialogue, rewrite, arm="full")
print(episode.command)
```

For a simulator integration, `processed = episode.observe(obs)` returns the observation for the policy. Pass its seven-dimensional decoded action to `episode.action(proposed)`. The return value is the simulator input. Call `terminal(env, case)` with a LIBERO wrapper that exposes `env.env._eval_predicate` and `env.sim`. The four arm names and their inputs are defined in the [ablation guide](../results/RQ3/README.md). [Runtime tests](../tests/test_runtime.py) exercise the interfaces with arrays only.

## Policy and simulator versions

These are the original simulation configurations. The OpenPI identifiers are checksum prefixes. Other model links point to pinned revisions. OpenCV versions refer to the image processing environment, which can differ from the policy server. Inpainting can vary across OpenCV versions even with identical masks.

| Code | Policy or weights | MuJoCo | Settling steps | OpenCV |
| --- | --- | ---: | ---: | ---: |
| `pi05` | [OpenPI](https://github.com/Physical-Intelligence/openpi) `pi05_libero` · `a0ffb459` | 3.2.3 | 10 | 4.6.0 |
| `pi0fast` | [OpenPI](https://github.com/Physical-Intelligence/openpi) `pi0_fast_libero` · `3c1abccc` | 3.2.3 | 10 | 4.6.0 |
| `dm05` | [Dexmal/DM05-libero](https://huggingface.co/Dexmal/DM05-libero/tree/25a8e0d38a8eaeaae41a44d7b4a2378fd8ce1088) | 3.2.3 | 10 | 4.6.0 |
| `g05` | [OpenGalaxea/G05](https://huggingface.co/OpenGalaxea/G05/tree/e312be81e90c56a55bcb26b57429bd39a335b449/g05-libero) | 3.3.2 | 20 | 4.10.0 |
| `molmo` | [allenai/MolmoAct2-LIBERO](https://huggingface.co/allenai/MolmoAct2-LIBERO/tree/0d24a92bd1faf321ef497c3bbd5681af97c65aa2) | 3.8.1 | 50 | 5.1.0 |
| `jepa` | [ginwind/VLA-JEPA](https://huggingface.co/ginwind/VLA-JEPA/tree/db32b4a4457c39921869f667ac76cf8a8fc39da8/LIBERO) | 3.2.3 | 10 | 4.6.0 |

The dataset reader returns the horizon of each task. For the evaluated tasks it is 280 or 300 actions after settling. Use the [environment inventory](../replication/environments/) and [simulation guide](../replication/simulation/) for a fresh installation. The source for building the scenes and checking the physical constraints is in [data2200](ops/data2200/). [The reconstruction script](../rebuild.py) reuses saved physical checks and does not invoke a simulator. The [visual training guide](../replication/vision/) explains how to prepare the released simulator inputs and [camera development images](real/sources/) in a separate directory.

## Real observations

[The camera adaptation](real/plan.md) adds two object classes to the visual processing step. `PointingViews().prepare(front, wrist, dialogue, rewrite)` accepts a native 480 × 640 × 3 RGB image from each camera, rotates the wrist image once, and returns processed views, masks and diagnostics. [The real-image analysis](../results/RQ4/README.md) evaluates predicted pixel locations. No motion controller is invoked in this experiment.
