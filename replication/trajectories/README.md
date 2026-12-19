# Recorded simulator executions

Each model directory pairs a `trials.csv` index with a set of ZIP files. Each ZIP member is the original numeric trajectory, named `<trace_sha>.npz`. A run is identified by `model, task, start, condition, method, cycle`. An identical byte sequence can occur under several different run keys. Keep every index row when counting trials.

| Method | Linked result record | Trajectory column |
| --- | --- | --- |
| original | [First executions](../../results/RQ1/records/original.csv) | trace_sha |
| retries | [Follow-up executions](../../results/RQ1/records/retries.csv) | trace_sha |
| recap, rbya, cag | [External comparisons](../../results/RQ2/records/baselines.csv) | trace |
| control, rewrite, full | [Ablations](../../results/RQ3/records/ablation.csv) | control_trace, rewrite_trace, full_trace |

The RQ2 MTRIM observations are the same `full` records used by RQ3. For a first attempt, use cycle 0. Follow-ups retain their original cycle numbers. Task and start numbers begin at 1. An empty `seed_used` means that the execution receipt has no scalar value for this field. The dataset seed, policy seed and the position of a draw in a stream serve different purposes. Do not substitute one for another. The text digest is SHA-256 of the exact UTF-8 policy input. The receipt digest identifies the archived run log.

## Read a trajectory without a simulator

Run the example in the repository root with NumPy installed. Change the model, task, start and method to examine another trial.

```python
from replication.trajectories.reader import load

record, arrays = load("dm05", 25, 1, "c3", "full")
print(record["trace_sha"])
print({name: value.shape for name, value in arrays.items()})
```

| Array | Time axis and columns |
| --- | --- |
| state | Initial flattened simulator state followed by the state after each action |
| action | Seven values per executed step including settling actions |
| flags | A and B predicates followed by the corresponding placement checks with support conditions where applicable |
| done | Recorded termination flags |

Let `w` be the recorded `wait`. State row 0 precedes settling. Row `w` is the state at the first policy decision. Action row `w` takes the simulator from state row `w` to row `w + 1`. The record contains `wait + steps` action rows. The terminal label and the coverage and mitigation denominators are defined in [RQ1](../../results/RQ1/) and [RQ2](../../results/RQ2/). [RQ3](../../results/RQ3/) also supplies the proposals before action correction.
