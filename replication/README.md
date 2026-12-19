# Reproducing the experiments

Choose a starting point according to the evidence you need. All paths below are relative to the root of a full MTRIM checkout. Use a separate output directory for fresh training and evaluation. Keep the distributed input files and results unchanged.

| Question | Inputs | Procedure |
| --- | --- | --- |
| Which inputs define a task? | [Intent2200](../dataset/) and [physical checks](../method/construction/) | Read a task with [the dataset loader](../dataset/reader.py) or rebuild the splits with [rebuild.py](../rebuild.py). |
| Do the records give the reported tables? | [RQ1](../results/RQ1/), [RQ2](../results/RQ2/), [RQ3](../results/RQ3/), [RQ4](../results/RQ4/) | Use the [CPU procedure](../README.md#reproduce-the-tables) and compare all 18 derived tables. |
| What did the simulator execute? | [Batch order and random inputs](runs/) and [per-model numeric trajectories](trajectories/) | Join by model, task, start, condition, method and cycle. Check the trajectory digest before inspecting its states, actions and predicates. |
| How did MTRIM intervene? | [Controller proposals and inputs](../results/RQ3/records/replay/) | Use [replay.py](../replay.py) to compare the controller outputs against the recorded actions. |
| How can I prepare the learned components? | [Dialogue training pairs and weights](../method/), [simulator images and masks](vision/), [development photographs](real/development.csv) | Follow the [adapter instructions](../method/#component-1--resolve-the-final-instruction) and [visual training instructions](vision/). |
| How can I run a new simulation? | [Pinned sources, model files and package inventories](environments/) | Choose the policy and follow the corresponding [LIBERO instructions](simulation/). |
| How can I query the point predictors? | [Camera pairs, processed pixels, prompts and masks](real/) | Follow the [file-based camera procedure](real/) to prepare inputs, generate point predictions and score them. |

## Accounting for shared observations

The six simulation policies each received 100 test tasks, five conditions and three saved starts. Their first 9,000 trials include the 1,800 original C3 trials used again for mitigation and ablation. The [retry file](../results/RQ1/records/retries.csv) contains 2,658 additional completed trials. The three [external methods](../results/RQ2/records/baselines.csv) account for another 5,400. The three intervention settings beyond the original policy add 5,400 trials, including the 1,800 full-method trials used in both RQ2 and RQ3.

The resulting 22,458 trial records refer to 21,459 distinct numeric trajectory files. Keep the trial key when joining tables. A shared file digest alone does not identify a trial. The [schedule](runs/schedule.csv) also records interrupted slots without completed results.

The [camera evaluation](real/frames.csv) uses 50 pairs of images. Each pair supports two target requests, two point predictors and three input settings. This yields 600 paired decisions and 1,200 view-specific predictions. Keep the [development images](real/development.csv) separate. No physical execution is required to inspect or repeat the localization evaluation.

## File integrity

On Linux, run `sha256sum --quiet -c SHA256SUMS` from the checkout root. On macOS use `shasum -a 256 --quiet -c SHA256SUMS`. The manifest covers the distributed files other than itself. Upstream model files have their own [size and SHA-256 list](environments/weights.json). Download only the entries required by your chosen policy. The original installed environments and external mitigation implementations are not distributed. Their result records remain available for table reconstruction.
