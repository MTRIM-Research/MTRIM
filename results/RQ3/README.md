# RQ3 · Component ablation

Use the [simulation guide](../../replication/simulation/) for the four intervention settings. The [trajectory index](../../replication/trajectories/) includes each setting under a distinct method name.

Each of the 1,800 model–task–start keys has four outcomes in [ablation.csv](records/ablation.csv). Each model has 100 tasks and three starts per task. [episodes.csv](records/episodes.csv) records the policy input and intervention input for the two configurations with intervention enabled.

| Configuration | Policy instruction | Intervention |
| --- | --- | --- |
| `original` | Raw three-line dialogue | Off |
| `control` | Raw three-line dialogue | Receives the raw dialogue as both inputs |
| `rewrite` | Generated single command | Off |
| `full` | Generated single command | Receives the original dialogue and the generated command |

The two components operate in sequence. The visual intervention requires a resolved object pair. When the strict control receives the three-line text in place of a resolved command, that check fails. The checks verify that no front frames, wrist frames or action steps changed in the 1,800 control runs. This arm measures what happens when the first component is removed. The contrast between `full` and `rewrite` keeps the command fixed and measures the additional effect of intervention. It combines the visual and action changes.

- [rates.csv](rates.csv) gives counts for every configuration and model. [transitions.csv](transitions.csv) records paired changes. The first letter is the comparison arm's outcome and the second is the full method's outcome.
- [effects.csv](effects.csv) expresses changes in B/D as full minus the indicated component-only configuration, in percentage points. The 10,000 task draws use the [same resampling scheme](../RQ2/README.md) as RQ2. The simultaneous intervals use the maximum absolute centered deviation over 12 contrasts without scaling.
- [errors.csv](errors.csv) follows first-attempt C3 errors within two subsets. `existing` also placed B under C4. `switch` placed A under C4 and B under C5. Cases outside both subsets remain in the full rates.

## Offline action replay

From the repository root, run `python -B replay.py` or `python -B replay.py --model jepa`. No simulator or external model is required.

The [replay records](records/replay/) cover all 3,600 control and full episodes, including 734,127 steps after settling. Each model has a NumPy archive of proposed seven-dimensional actions and observed three-dimensional end-effector positions. The JSONL index gives the offset, length, recorded scene estimate, intervention events, executed translations at changed steps and a digest of the executed actions. The recorded scene is an input to this replay. Pixel inference is a separate stage.

[replay.py](../../replay.py) resets the [controller](../../method/ops/mtrim11_transfer.py) per episode and feeds it the observations and proposals in order. It checks the event history, unchanged orientations and gripper values, translation bounds and reconstructed action digest. Expected actions are hashed as little-endian float64 in row order. The numerical comparison allows an absolute difference of 1e-12 for floating-point arithmetic across platforms.

The full method changed 6,597 steps in 105 VLA-JEPA episodes and one step in one π0-FAST episode. None of the other four models triggered an action change. The replay checks calculations on the recorded state sequence. It does not simulate a new trajectory.
