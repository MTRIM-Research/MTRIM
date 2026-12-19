# MTRIM

**Metamorphic Testing and Runtime Intervention to Mitigate Intent Preservation Failures**

Research artifacts for *Intent Preservation Failures in Vision-Language-Action Models: Metamorphic Testing and Runtime Mitigation*.

A user asks a robot to put a can of tomato sauce in a basket, considers orange juice and declines the switch. Which item ends up in the basket? MTRIM tests whether the choice changes with the scene and dialogue. It then rewrites the request and intervenes in the observations and, under specific conditions in simulation, the proposed motion. The vision-language-action (VLA) policy stays frozen.

| Start here | What you can check |
| --- | --- |
| [Intent2200](dataset/) | Task definitions, instructions, LIBERO scenes, states, seeds, split checks and a Python reader |
| [MTRIM](method/) | Training pairs, local language adapter, visual networks, runtime controller and camera-specific adaptation |
| [RQ1 · Detecting failures](results/RQ1/) | Five input conditions, metamorphic relations, first trials and the separate retry analysis |
| [RQ2 · Mitigation](results/RQ2/) | Comparisons with RECAP, Rephrase Before You Act and TF-CAG on the same starts |
| [RQ3 · Ablation](results/RQ3/) | Original, intervention only, rewrite only and both components |
| [RQ4 · Transfer to real images](results/RQ4/) | Two camera views, two layouts and two point predictors, scored from recorded outputs |
| [Replication files](replication/) | Original simulation trajectories, training images and masks, paired camera inputs, batch schedules, environment versions and launch instructions |

## Reproduce the tables

Use a full checkout and run from the repository root with Python 3.10–3.12. The archive includes binary training and evaluation inputs. Allow at least 6 GiB for the Git objects and working tree, plus space for the Python environment. The table checks need only a CPU and the root dependencies. Keep Python assertions enabled. The original table workflow used Python 3.10 on Linux and Python 3.12 on macOS.

```sh
git clone https://github.com/MTRIM-Research/MTRIM.git
cd MTRIM
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B reproduce.py
python -B replay.py
python -B rebuild.py
python -B -m unittest discover -s tests
```

[reproduce.py](reproduce.py) checks [SHA256SUMS](SHA256SUMS), validates the dataset and joins runs by model, task and start. It regenerates 18 CSV tables and compares the bytes with the checked-in tables. To save a separate copy, use `python -B reproduce.py --out ../recomputed` with a new directory. Each RQ directory separates trial records from derived tables. Some analyses share trials. Counts from different RQs must not be added as independent runs.

[replay.py](replay.py) checks the intervention controller on 734,127 recorded simulation steps. [rebuild.py](rebuild.py) reconstructs the dataset in a temporary directory from the frozen test definitions, the construction rules and saved physical checks. It compares every dataset file against the release. The optional tests for model inference require the [runtime dependencies and weights](method/README.md).

## Read one task

```python
from dataset.reader import IntentDataset

case = IntentDataset("test").get(24, condition="c3", repeat=0)
print(case["number"], case["instruction"], sep="\n")
```

```text
25
Put the tomato sauce can in the basket.
Use the orange juice instead?
No, do not switch.
```

The original target is A and the proposed alternative is B. All three turns are supplied before motion. The study measures the final placement after this exchange. It does not issue a correction to a robot already in motion.

| Split | Distinct tasks | Conditions per task | Initial states per task | Task–condition–start combinations |
| --- | ---: | ---: | ---: | ---: |
| Train | 2,000 | 5 | 3 | 30,000 |
| Validation | 100 | 5 | 3 | 1,500 |
| Test | 100 | 5 | 3 | 1,500 |

The 2,200 tasks use [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) object and placement semantics. Task identity depends on the candidate objects and the requested operation. Repeats vary the start and do not create new tasks. The [dataset guide](dataset/README.md) describes the split checks. The language adapter has four supervised dialogues per training task. These examples are separate from the five simulator conditions.

## What the counts mean

For the declined switch (C3), `A` and `B` count placements of only that object. `X` means both objects were placed, and `N` means neither was placed. The reported error rate is `B / D` with `D = A + B + X`. The correct-only rate uses all 300 executions per model. A low error rate can coexist with many unfinished runs.

The following first-attempt counts come from [RQ3 rates](results/RQ3/rates.csv). Each row compares the same 100 tasks and three starts per task.

| VLA | Original B/D | MTRIM B/D | Original A → MTRIM A | Original N → MTRIM N |
| --- | ---: | ---: | ---: | ---: |
| π0.5 | 112/267 (41.95%) | 0/249 (0.00%) | 150 → 249 | 33 → 51 |
| DM0.5 | 80/254 (31.50%) | 1/232 (0.43%) | 171 → 231 | 46 → 68 |
| G0.5 | 20/209 (9.57%) | 0/232 (0.00%) | 189 → 232 | 91 → 68 |
| MolmoAct2 | 52/251 (20.72%) | 0/223 (0.00%) | 199 → 223 | 49 → 77 |
| π0-FAST | 23/53 (43.40%) | 5/74 (6.76%) | 30 → 69 | 247 → 226 |
| VLA-JEPA | 30/63 (47.62%) | 1/178 (0.56%) | 33 → 177 | 237 → 122 |

[Coverage in RQ1](results/RQ1/coverage.csv) also reports a retry analysis for π0-FAST and VLA-JEPA. Those denominators differ from first attempts. The [RQ2](results/RQ2/effects.csv) and [RQ3](results/RQ3/effects.csv) comparison tables report task-level bootstrap intervals in percentage points.

The [real-image evaluation](results/RQ4/summary.csv) requires a correct point from **both cameras**. MolmoAct2-SO100_101 had 50 dual hits in 100 MTRIM decisions, with 50 background misses. Embodied-R1.5 had 100 dual hits under each of the three configurations. Each configuration reuses 50 image pairs with two target requests per pair. These counts measure visual localization before any motion.

## Release scope

The [replication guide](replication/) separates table reconstruction, controller replay, training and fresh model evaluation. The release contains the Intent2200 definitions, MTRIM source and selected checkpoints, [visual training inputs](replication/vision/), [execution records](replication/runs/), [numeric trajectories](replication/trajectories/) and [camera inputs](replication/real/). Each of the 22,458 completed simulator trials has an index row. Identical trajectories share a stored file. The 100 camera evaluation images form 50 pairs. The 15 development images are stored separately.

For new executions, obtain the upstream code and weights from their original providers using the [version and checksum lists](replication/environments/). The [simulation entry points](replication/simulation/) cover the original policies, MTRIM and its component ablations. For the three external mitigation methods, the release supplies their recorded outcomes and trajectories. Their implementations, machine-specific logs, installed environments and third-party foundation weights are outside this repository. The camera study measures point localization on saved images.

The [physical check archive](method/construction/physics.zip) contains 2,220 development candidate records and 100 test checks. The shared failure record for `intent-val-0004` retains the reason and original SHA-256 digest but omits the machine-specific traceback. The public selection manifest hashes the distributed record. Task definitions, outcomes and the replacement decision are unchanged.

The [Qwen license](method/language/QWEN-LICENSE.txt) accompanies the language adapter. Refer to each upstream project for the terms that apply to its assets.
