# New LIBERO executions

Use [the recorded trajectories](../trajectories/) to inspect a published result without loading a policy. Use the entry points here to run new simulations with the archived test definitions. The entry points package the interfaces used by the experiments for an independent installation. The published trajectories came from the original batch runs. The packaged launch commands have been reviewed against those interfaces and have not undergone a new six-policy evaluation.

## Inputs and comparison arms

Run the commands from the root of the MTRIM checkout on a Linux GPU machine. Keep Python assertions enabled. Each inclusive task range runs all three saved starts for each task. For example, `--first 25 --last 25` runs three episodes. Set `--first 1 --last 100` to cover one condition on the test split. Use a fresh output path outside the repository for each command. The runner has no hardware control interface.

| Arm | Instruction to the policy | Visual processing and action intervention | Conditions |
| --- | --- | --- | --- |
| `original` | Original input | Off | `c1` through `c5` |
| `rewrite` | Single command | Off | `c3` |
| `control` | Original dialogue, also given to the controller | On | `c3` |
| `full` | Single command, with the original dialogue available to the controller | On | `c3` |

The default condition is `c3`. Run `original` under each of the five conditions for a first attempt at RQ1. For RQ2 use `original` and `full` under C3 alongside the released [comparison records](../../results/RQ2/). For RQ3 use all four rows under C3. Original and full trials are shared across comparisons. Third-party mitigation implementations are outside these launchers. The supplemental retries use the separate [schedule](../runs/), including incomplete batches.

`rewrite` and `full` default to the recorded command in [instructions.csv](../../results/RQ2/records/instructions.csv). The loader checks that every task and start is present and that the source dialogue matches exactly. Only the command is sent to the policy. To regenerate the file in the [adapter environment](../../method/#local-inference), use the command below. Pass `--commands ../commands.csv` to the model client for those arms. The deterministic rewrite is shared by the three starts and all policies.

```sh
python -B -m replication.simulation.inputs --base ../weights/Qwen2.5-0.5B-Instruct --output ../commands.csv
```

## Dependencies and paths

Follow [the source and package inventory](../environments/) for the selected model. Use the exact upstream revisions, a separate environment per profile and the corresponding model weights. Start with two sibling directories, `../vendor` for checkouts named by source key and `../weights` for downloads named by weight key. In each shell, set these paths in the repository root.

```sh
export V="$PWD/../vendor" W="$PWD/../weights" D="$PWD/../prepared"
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=7
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$D"
```

Use `python -B -m replication.environments.libero "$V/LIBERO" "$D/libero"` once for the standard suite and substitute `"$V/LIBERO-PI" "$D/libero-pi"` for OpenPI. Each command writes one `config.yaml` in a new directory. Check the assets against the [manifest](../environments/LIBERO-SHA256SUMS) for the standard suite. The model-specific preparation commands below also create new directories. Run them only once, in an environment with PyYAML. Use the server and client commands in separate shells, wait for the server to listen, then run one client at a time. Stop the server when finished. The examples use loopback port 8000.

### π0.5 and π0-FAST

Install the OpenPI source and its client package as specified by the pinned revision. The server uses the `openpi` environment. For π0.5 use the following commands.

```sh
export OPENPI_DATA_HOME="$W/pi-common" JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_MEM_FRACTION=0.76
python -Bu -m replication.simulation.servers --model pi05 --checkpoint "$W/pi05_libero"
```

In `pi-sim` use the OpenPI LIBERO examples directory first on the upstream search path.

```sh
export LIBERO_CONFIG_PATH="$D/libero-pi" PYTHONPATH="$V/openpi/examples/libero:$V/LIBERO-PI"
python -Bu -m replication.simulation.clients --model pi05 --arm full --first 25 --last 25 --output ../pi05-full-025
```

For π0-FAST, first run `python -B -m replication.environments.views pi0fast "$W" "$D/fast"`. Set `HF_HOME="$D/fast"` in the server shell, use `--model pi0fast` in both commands, select `--checkpoint "$W/pi0_fast_libero"` and change the output path. For both models the C3 service resets the random key at the first action chunk of each start, using the keys archived for the paired intervention. It consumes the first five actions per policy call. Other conditions use the server stream.

### DM0.5

In `dm05` use the local OpenDM service with the recorded SDPA vision setting.

```sh
PYTHONPATH="$V/OpenDM" python -Bu -m replication.simulation.servers --model dm05 --checkpoint "$W/dm05"
```

In `dexlib` use the upstream evaluator and its example configuration.

```sh
export LIBERO_CONFIG_PATH="$D/libero" PYTHONPATH="$V/dexbotic-benchmark:$V/LIBERO"
python -Bu -m replication.simulation.clients --model dm05 --arm full --first 25 --last 25 --output ../dm05-full-025 --config "$V/dexbotic-benchmark/evaluation/configs/libero/example_dm05_libero.yaml"
```

### VLA-JEPA

Run `python -B -m replication.environments.views jepa "$W" "$D/jepa"` to prepare the configuration and both local backbone paths. Use the path to the linked checkpoint in both commands. In `jepa` start the service.

```sh
PYTHONPATH="$V/VLA-JEPA" python -Bu -m replication.simulation.servers --model jepa --checkpoint "$D/jepa/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt"
```

In `jepa-sim` use the state-enabled M1 client.

```sh
export LIBERO_CONFIG_PATH="$D/libero" PYTHONPATH="$V/VLA-JEPA:$V/LIBERO"
python -Bu -m replication.simulation.clients --model jepa --arm full --first 25 --last 25 --output ../jepa-full-025 --checkpoint "$D/jepa/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt"
```

### G0.5

Run `python -B -m replication.environments.views g05 "$W" "$D/g05"` to prepare the checkpoint layout. Both shells use `g05`. Set the two environment variables in both shells, then use the first for the upstream server.

```sh
export LIBERO_CONFIG_PATH="$D/libero"
export PYTHONPATH="$V/GalaxeaVLA:$V/GalaxeaVLA/src:$V/GalaxeaVLA/experiments/libero:$V/LIBERO"
(cd "$D/g05" && python -Bu "$V/GalaxeaVLA/scripts/serve_policy_batched.py" --ckpt_path "$D/g05/checkpoints/g05-libero/model.pt" --host 127.0.0.1 --port 8000 eval_embodiment=libero --action_steps 10 --max_batch_size 3 --max_wait_ms 10)
```

The client uses three parallel environments for the three starts of a single task.

```sh
python -Bu -m replication.simulation.clients --model g05 --arm full --first 25 --last 25 --output ../g05-full-025
```

### MolmoAct2

Use `molmo` with the AllenAI LeRobot fork, which includes the MolmoAct2 policy, and its `hf-libero` dependency. This policy and simulator run in the same process. Use the simulation checkpoint, which differs from the SO-101 image predictor. Create the configuration once in the MolmoAct2 environment. The benchmark and initialization files come from the installed package, and the assets come from the pinned LIBERO tree.

```sh
export LIBERO_CONFIG_PATH="$D/libero-molmo"
LIBERO_PACKAGE=$(python -B -c 'from importlib.util import find_spec; print(next(iter(find_spec("libero").submodule_search_locations)))')
python -B -m replication.environments.libero "$V/LIBERO" "$D/libero-molmo" --installed-libero "$LIBERO_PACKAGE"
python -Bu -m replication.simulation.molmo --model molmo --arm full --first 25 --last 25 --output ../molmo-full-025 --checkpoint "$W/molmo"
```

## Inspect a fresh trial

Each `TTT-S` directory uses a one-based task number and start. The loader restores the scene fixtures and projected simulator state before settling. The controller sees the image stream, end-effector state, dialogue and, when enabled, rewrite. The expected goal is reserved for checking simulator termination. `outcome.json` records the instruction, state digest, BDDL digest, step count and terminal category. `trajectory.npz` contains numeric simulator states, executed actions, raw and checked predicates, and termination flags. `proposals.npy` stores proposals after settling and before intervention. An interrupted episode without a terminal record must be treated as missing.

Compare the new records with the [trial index](../trajectories/). Use the same model, task, condition, start, arm and attempt. Differences in server request order, GPU kernels, image processing and random stream offsets can change a new rollout. A single-task launch does not restore the history of a multi-task service. Refer to [batch protocols](../runs/protocols.json) and [execution order](../runs/schedule.csv) when interpreting differences.
