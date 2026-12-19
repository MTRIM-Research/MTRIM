# Vision training inputs

The [front](front/) and [wrist](wrist/) packages contain the saved LIBERO RGB images, instance masks and metadata for all 2,000 training and 100 validation tasks. Each ZIP name gives the split and first task number. The member `0001.npz` corresponds to task 1 within the split. Files are grouped by task, with one front frame and three wrist frames per task. For each view, the `train-images.json` and `val-images.json` manifests identify the exact image bytes and masks in [round 2](../../method/vf3/mtrim/round2/vision/) and [round 3](../../method/vf3/mtrim/round3/vision/).

[validation-1.json](validation-1.json) contains the recorded validation outputs of the frozen language adapter at epoch 1. [switch.json](switch.json) contains the alternate commands used during wrist checkpoint selection. The training split contains no test photographs. The source polygons, camera images and fitted weights for the two additional real classes are in [method/real](../../method/real/).

## Prepare an isolated training directory

Use the full checkout. This step only copies source files, expands numeric arrays and arranges the development data. It leaves the published checkpoints intact. Supply an unused path outside the repository.

```sh
python3 -B replication/vision/prepare.py ../mtrim-development
cd ../mtrim-development
```

For an optional fresh fit, use a Linux GPU with the [runtime packages](../../requirements-runtime.txt). Keep Python assertions enabled. The front and wrist scripts have separate command lines. Run each phase in a new process so that its file access restrictions apply only to that phase.

```sh
python -B method/ops/mtrim2_fit.py train-vision
python -B method/ops/mtrim2_fit.py validate-vision
python -B method/ops/mtrim3_fit.py train
python -B method/ops/mtrim3_fit.py val
```

To reproduce the camera adaptation separately, use the same prepared directory. The additional heads use the archived 19-class parameters. Neither of the two evaluation layouts enters the fit.

```sh
python -B method/real/samples21.py train
python -B method/real/fit21.py
python -B method/real/samples21.py val
python -B method/real/validate21.py
```

Original selection metadata and weights remain in the checkout. Fresh runs record their own timestamps, file digests and chosen epochs. Hardware, package and renderer differences may affect a new fit. The recorded weights are the ones used for the reported trials.

Scene generation uses [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). See its [license](LIBERO-LICENSE.txt). The ZIP files contain derived study observations and masks. Install the upstream simulator and its assets separately to render additional images.
