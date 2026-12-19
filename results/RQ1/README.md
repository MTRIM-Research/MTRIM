# RQ1 · Detecting intent preservation failures

Use the [batch schedule](../../replication/runs/) to separate completed attempts, retries and interrupted slots. Each completed trial links to the [numeric trajectories](../../replication/trajectories/).

We test whether a policy places B after the user declines to replace A with B, and whether the same failure already occurs under a direct request for A. All conditions are evaluated from a reset. The proposal and rejection are delivered before motion.

## Trial records

[original.csv](records/original.csv) contains the first execution for each of six models, 100 tasks, three starts and five conditions (9,000 rows). The join key is `model, task, start, condition`. Numeric task and start indices begin at one. [The reader](../../dataset/reader.py) takes a zero-based index and repeat. The records include the instruction, state identifier, settling time in steps, horizon, trajectory digest and terminal outcome. Digests refer to the source files, not to a CSV row.

| Relation | Successful source | Required follow-up | Change |
| --- | --- | --- | --- |
| MR1a | C1 places A only | C4 places A only | Add B to the scene |
| MR1b | C2 places B only | C5 places B only | Add A to the scene |
| MR2 | C4 places A only | C5 places B only | Change the requested object |
| MR3 | C4 places A only | C3 places A only | Add the proposal and its rejection |

C3, C4 and C5 share an initial state and visible objects. C1 and C2 omit one candidate. A relation violation includes any failure to achieve the required terminal state. Only a B-only outcome under C3 counts as an erroneous placement of the rejected alternative.

## Derived tables

- [conditions.csv](conditions.csv) reports terminal outcomes and single-target lifts for each condition. [relations.csv](relations.csv) counts eligible, satisfied and violated relations.
- [switch.csv](switch.csv) restricts analysis to starts where direct A and B requests both worked, with a second restriction that also requires success in C1 and C2. [grip.csv](grip.csv) recomputes the lift diagnostic at one, three and five consecutive samples.
- [decomposition.csv](decomposition.csv) partitions C3 errors by the corresponding C4 outcome. It also tracks the subset later placed as A under MTRIM. [matched.csv](matched.csv) compares C4 and C3 on starts with a placement in both runs.
- [coverage.csv](coverage.csv) separates `c3` (first attempt) from `coverage` (first placement including retries).

[retries.csv](records/retries.csv) contains 2,658 additional executions for 484 first-attempt non-completions on π0-FAST and VLA-JEPA. Each start keeps its first placement, or N if none returned a placement. [incomplete_batch.csv](records/incomplete_batch.csv) documents the interrupted last batch of 192. Its 126 returned records occur once in the retry file. The other 66 have no additional outcome. The coverage rows are the only tables that replace an initial N with a later outcome.

[Input checks](../../analysis/cases.py) enforce matched starting states. [Simulation analysis](../../analysis/simulation.py) computes the tables. Comparisons use the same task draws, with all three starts kept together. An observed placement identifies an outcome, not the policy's internal interpretation.
