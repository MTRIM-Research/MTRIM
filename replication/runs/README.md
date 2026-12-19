# Simulation schedules and random inputs

[protocols.json](protocols.json) lists 70 batches with the GPU and driver recorded for each one, selected policy settings, the SHA-256 of the original protocol and execution plan, and the checksums of the associated records. The labels `run001` through `run070` identify these batches. Use [schedule.csv](schedule.csv) for the planned order within a batch. Position, task and start begin at 1. The last digit of a historical `uid` is a zero-based start index. The run numbers themselves do not encode the time of execution.

Join rows with `included=1` to the [trajectory manifests](../trajectories/) using `model, task, start, condition, method, cycle` and check `trace_sha`. Exactly 22,458 rows have completed execution records. A scheduled slot without a result in that batch has `included=0` and an empty trace field. The schedule retains those slots to explain interruptions and restarts.

- An interrupted π0-FAST batch returned 124 of 375 original trials. The other 251 starts were covered in a separate batch. Only the completed trial for each key enters the published first-attempt table.
- The last VLA-JEPA retry batch returned 126 of 192 trials. Its draw log includes three further starts with partial calls. They have no terminal result. See the [interrupted batch records](../../results/RQ1/records/incomplete_batch.csv).

## Interpreting the records

| File where available | Contents |
| --- | --- |
| `prng.json` | Starting key and offset for the OpenPI random stream |
| `episode-keys.jsonl` | Two-word key for a particular C3 start. The zero-based index is `3 × (task − 1) + start − 1`. |
| `decoder-windows.jsonl` | π0-FAST decoder log ranges and error counts for each execution |
| `draws.jsonl` | VLA-JEPA retry chunk number, seed and digests of the command and returned actions |
| `batch-inputs.jsonl` | G0.5 request order and instruction digest for each simulator slot and chunk |
| `attention.json` | DM0.5 attention implementations recorded by the runner |

The files retain their original row order. A chunk index, simulator seed, policy key and dataset seed are distinct. Use the per-batch settings and the available call records together. Some upstream servers consumed a sequential random stream without a per-request reset. The schedule and observed trajectories preserve the evidence for those executions. A separate run with the same dataset seed can still generate different actions.
