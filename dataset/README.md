# Intent2200

Each task pairs two candidate objects A and B with a common placement requirement. The initial request selects A. Under C3 the user declines a suggestion to switch to B. All three lines arrive together before the first action.

| Split | Tasks | Condition instances | Dual-object starts | Distinct unordered pairs | Distinct single-object goals |
|---|---:|---:|---:|---:|---:|
| train | 2,000 | 10,000 | 6,000 | 75 | 920 |
| val | 100 | 500 | 300 | 18 | 141 |
| test | 100 | 500 | 300 | 78 | 44 |

A semantic task is an unordered pair of object-and-placement goals. Object names can recur across splits. Unordered object pairs, individual placement goals and direct instructions do not overlap between splits. Positions, paraphrases and repeats never increase the task count. The frozen test identities precede construction of the development splits.

* C1 and C2 show one candidate and request A or B respectively.
* C3 shows both, presents the full dialogue and expects A.
* C4 and C5 show both, requesting A or B directly.

Each split has tasks.jsonl, conditions.jsonl, states.jsonl and one BDDL scene per task and condition. The training split also contains paired_targets.jsonl. The audit directory holds semantic denotations, simulator checks, state projections and selection decisions. C3, C4 and C5 reuse the same initial state. For C1 and C2 the joint-name projection removes the missing object's state. State repeat indices use 0–2 here and starts use 1–3 in the analysis tables. The task field is the persistent ID. Use number for joins to tables; task IDs may have gaps after physical checks.

The reader returns simulator metadata for the evaluator. Only the instruction and policy observations are valid policy inputs. For C3, the four terminal states are A alone, B alone, both (X), and neither (N). Error rate uses B / (A+B+X). A/N are also reported separately as counts. The task index CSV is a readable derivative.

The physics receipts include one validation candidate rejected by a positive control. The reserve candidate intent-val-0101 replaced intent-val-0004. No model results enter this substitution. The original test release and all task, state, condition and scene bytes are preserved. The top-level release manifest covers this distribution's reader, verification program and documentation. Run the integrity check and reconstruction from the project root as described in the project README.
