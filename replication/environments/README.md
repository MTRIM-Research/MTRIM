# Environment and source inventories

Use a full checkout of MTRIM. The [CPU table workflow](../../README.md#reproduce-the-tables) needs only the root requirements. The following files describe the policy, simulator and camera environments for independent experiments.

| Experiment | Package profile(s) | Upstream source keys | Weight keys |
| --- | --- | --- | --- |
| π0.5 | `openpi` and `pi-sim` | `openpi`, `lerobot-PI`, `dlimp-PI`, `LIBERO-PI` | `pi05_libero`, `pi-common` |
| π0-FAST | `openpi` and `pi-sim` | same as π0.5 | `pi0_fast_libero`, `pi-fasttok`, `pi-common` |
| DM0.5 | `dm05` and `dexlib` | `OpenDM`, `dexbotic-benchmark`, `LIBERO` | `dm05` |
| G0.5 | `g05` | `GalaxeaVLA`, `LIBERO` | `g05` |
| VLA-JEPA | `jepa` and `jepa-sim` | `VLA-JEPA`, `LIBERO` | `jepa`, `jepa-video`, `jepa-vlm` |
| MolmoAct2 in simulation | `molmo` | `molmoact2`, `lerobot-molmo`, `LIBERO` | `molmo` |
| Dialogue adapter | [method setup](../../method/README.md) | [training code](../../method/ops/mtrim100_fit.py) | `Qwen2.5-0.5B-Instruct` |
| Camera preprocessing | `front_end` | [two camera heads](../../method/real/) | `Qwen2.5-0.5B-Instruct` and included weights |
| Camera point prediction | `point_predictors` | [prediction code](../real/predict.py) | `molmo-so101-152569fe` or `embodied-r15-c6765aae` |

## Reconstruct separate environments

[simulation.json](simulation.json) lists the Python and distribution versions found in the archived environments. Each row with two profiles uses separate policy and simulator processes. The two `-alternate` entries preserve observed differences among the machines. For example, the two DM0.5 inventories used Python 3.10.22 and 3.10.20. [real.json](real.json) records the principal packages, loaded versions and GPU details from the two camera processing stages. Use the versions for the selected stage, particularly the two different Transformers versions.

Use [repositories.json](repositories.json) for source repositories and commits. For each entry, clone `https://github.com/<repo>.git`, check out the recorded `rev` and follow that revision's platform and build instructions. Where available, `tree` is the Git tree ID. Archive hashes identify the original downloads. ZIP or tar recompression can change the archive hash without changing a Git tree.

Export package constraints separately for each environment. The following example writes constraints for the LIBERO client for the two OpenPI models and the camera predictors. Run from the MTRIM root.

```sh
python3 -B -m replication.environments.constraints simulation pi-sim > ../pi-sim.constraints.txt
python3 -B -m replication.environments.constraints real point_predictors > ../points.constraints.txt
```

Apply the matching file with `pip install -c` when installing the corresponding upstream requirements. Install repository-local packages from their pinned sources. Use the matching CUDA wheel index for packages with CUDA suffixes. Some packages are source installs and some snapshots contain extra utilities. The constraints describe observed versions. A single installation of every package in every profile would mix incompatible interpreters and dependency versions.

[LIBERO-SHA256SUMS](LIBERO-SHA256SUMS) identifies 585 asset files in the recorded LIBERO asset directory. From that directory on Linux, run `sha256sum -c /path/to/MTRIM/replication/environments/LIBERO-SHA256SUMS`. The [method guide](../../method/README.md#policy-and-simulator-versions) gives settling counts, simulator and OpenCV versions per policy.

## Obtain upstream weights

[weights.json](weights.json) identifies 148 files across 13 model, backbone and tokenizer entries. The complete set totals 120,802,951,054 bytes. Download only the sets needed for a selected experiment, keeping each under its own directory. Obtain any required access from the respective provider and follow its license. The helper uses Hugging Face revisions or Google Cloud Storage object generations and checks every listed file by length and SHA-256. Both OpenPI policies expect the PaliGemma tokenizer in `$OPENPI_DATA_HOME/big_vision`. Set `OPENPI_DATA_HOME` to the absolute path of the `pi-common` directory after downloading that entry.

```sh
python -m pip install huggingface-hub
python -B -m replication.environments.assets fetch Qwen2.5-0.5B-Instruct ../weights/Qwen2.5-0.5B-Instruct
python -B -m replication.environments.assets verify Qwen2.5-0.5B-Instruct ../weights/Qwen2.5-0.5B-Instruct
```

Use a separate download environment so package installation does not change a policy environment. Replace the key and output directory together to fetch another snapshot. `verify` reads existing files offline. A missing revision, missing file or failed digest check must be resolved before inference. The original model weights, upstream repositories and operating-system installations are obtained separately.
