# Dual-camera localization

The [RQ4 results](../../results/RQ4/) measure localization on fixed RGB captures from two cameras. This workflow operates entirely on files. The two predictors produce image coordinates. No action or gripper command is sent.

## Capture and adaptation records

[frames.csv](frames.csv) lists the SHA-256 of each original JPEG, the frame number, the time difference within each camera pair and the rotation for scoring. Each of the 25 observations in layout A and 25 in layout B contains four files.

| File | Data and orientation |
| --- | --- |
| `front.jpg` | Fixed camera, native 640 × 480, RGB decoding |
| `wrist.jpg` | Wrist camera, native 640 × 480, rotated 90 degrees counterclockwise once before prediction |
| `prepared.npz` | Actual processed pixels for MTRIM. Each of `front` and `wrist` contains two images in green, yellow order. The wrist array is already rotated. |
| `masks.npz` | Predicted class masks and per-request intervention and changed-pixel masks in prediction coordinates. Class 1 denotes yellow and class 2 green. Suffixes `0` and `2` refer to the retained green and yellow requests in [dialogues.json](../../method/real/dialogues.json). |

[requests.json](requests.json) pairs the original requests with the single commands. [development.csv](development.csv) binds the eight source and seven validation photographs to the [camera adaptation](../../method/real/sources/). The [adaptation records](adaptation/) include the original training recipe, source lists, fitting history and validation measurements. Original program names and digests in these records identify the run-time files. Distribution paths and source digests for this checkout are listed in [SHA256SUMS](../../SHA256SUMS). The [vision guide](../vision/) describes a separate fitting directory.

## Reuse the recorded predictions

Follow the [root instructions](../../README.md#reproduce-the-tables) to derive all RQ4 tables from [points.csv](../../results/RQ4/records/points.csv). A single observation is used for two requests, three input conditions, two cameras and two predictors. The 50 pairs therefore yield 1,200 single-view records and 600 two-view decisions. Match records on model, method, observation, goal and camera. The JPEG digest identifies the capture. The RGB digest identifies the bytes after orientation and any visual intervention. The feature digest identifies the processed pixel tensor converted to contiguous float32.

## Run the model interfaces on the captures

Use the [two recorded package profiles and model snapshots](../environments/). Prepare separate environments for downloads, preprocessing and prediction. In the download environment, place each snapshot in a new directory outside the checkout.

```sh
python -B -m replication.environments.assets fetch Qwen2.5-0.5B-Instruct ../weights/Qwen2.5-0.5B-Instruct
python -B -m replication.environments.assets fetch molmo-so101-152569fe ../weights/molmo-so101-152569fe
python -B -m replication.environments.assets fetch embodied-r15-c6765aae ../weights/embodied-r15-c6765aae
```

In the preprocessing environment, regenerate the requests and the processed images with the frozen language adapter and camera heads. This step is optional when using the archived inputs.

```sh
python -B -m replication.real.inputs --base ../weights/Qwen2.5-0.5B-Instruct --output ../new-views
```

In the prediction environment, select one CUDA device. The Molmo processor and model use the pinned custom source files in the downloaded snapshot. Review those files before loading them. The two commands below use the archived inputs. To use the freshly generated images and requests instead, add `--prepared ../new-views` to each command and choose new output names. Keep all outputs outside the checkout.

```sh
export CUDA_VISIBLE_DEVICES=0
python -B -m replication.real.predict --model molmo --weights ../weights/molmo-so101-152569fe --output ../molmo.jsonl
python -B -m replication.real.predict --model r15 --weights ../weights/embodied-r15-c6765aae --output ../r15.jsonl
```

In the analysis environment, decode the continuations and apply the [reference regions](../../analysis/reference.py). This step requires NumPy, Pillow and OpenCV. Each source file must contain exactly 600 unique single-view records for one predictor. The output has 300 paired decisions. Invalid point responses are kept as `invalid`.

```sh
python -B -m replication.real.score ../molmo.jsonl ../molmo-decisions.csv
python -B -m replication.real.score ../r15.jsonl ../r15-decisions.csv
```

Compare the new records with the [released decisions](../../results/RQ4/decisions.csv) by key. New model outputs can differ across software versions and hardware. The published counts use the archived inputs and predictions.
