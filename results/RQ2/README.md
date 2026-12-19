# RQ2 · Mitigation on the same starts

The [trajectory index](../../replication/trajectories/) covers the six original policies, the three external comparisons and MTRIM. The [simulation guide](../../replication/simulation/) shows how to run the original and full arms on saved starts.

Each model receives 100 C3 tasks with three starts. We compare MTRIM against three external methods on all 300 starts per model. The VLA weights and terminal scoring rule are held fixed within a model. No retry replaces a first attempt.

## Records

- [instructions.csv](records/instructions.csv) maps each task and start to the three-line dialogue and the actual text passed on by each rewriter. Six policies use the same table. MTRIM produces a single rewrite per dialogue and reuses it at all three starts.
- [baselines.csv](records/baselines.csv) contains 5,400 simulations. `recap` uses RECAP's Advanced Rewriter with `gpt-4o-2024-08-06` at temperature 0. `rbya` uses Rephrase Before You Act with `qwen3.7-flash`, first describing the corresponding π0.5 front image at temperature 0.4 and then rewriting at temperature 0. `cag` uses training-free counterfactual action guidance (TF-CAG) with the dialogue and a no-language prediction at the same observation, with guidance coefficient 1.5. [API usage](records/api_usage.csv) reports calls, retries, usage and estimated text-service costs.
- MTRIM uses the 1,800 `full` records in [episodes.csv](../RQ3/records/episodes.csv). The underlying first attempts are in [RQ1](../RQ1/records/original.csv). The same trial is reused across analyses.
- [language_validation.csv](records/language_validation.csv) contains predictions for 400 validation dialogues before adaptation and after each of four epochs. [language.csv](language.csv) also gives a first-line copy check on the validation dialogues. These are text checks, separate from VLA placements. Epoch 1 wins the tie among the four checkpoints.

## Tables and uncertainty

[rates.csv](rates.csv) gives A only, B only, both (X) and neither (N) out of 300 attempts. The error denominator D excludes N. [transitions.csv](transitions.csv) gives each paired outcome change. For example, `BA` counts baseline B-only errors followed by A-only placements under MTRIM. [matched.csv](matched.csv) restricts each comparison to starts on which both approaches placed at least one candidate.

[effects.csv](effects.csv) gives MTRIM minus baseline in percentage points of B/D. Each method uses its own D in each resample. [The analysis](../../analysis/simulation.py) resamples the 100 tasks with replacement 10,000 times with seed 20261217. Each draw preserves the starts, models and methods of a task. `low` and `high` are the 2.5th and 97.5th percentiles. `sim_low` and `sim_high` use the 95th percentile of the maximum absolute centered deviation across 21 contrasts after scaling by the bootstrap standard deviation. The family retains 18 model-specific and three pooled contrasts for calibration. The table displays the model-specific contrasts only. `valid` and `valid_joint` count draws with defined denominators.

The point estimates are lower for MTRIM in all 18 comparisons. Against the lowest observed external error rate on each model, the simultaneous intervals exclude zero for π0.5, MolmoAct2 and VLA-JEPA. The [RQ3 table](../RQ3/rates.csv) gives absolute task completion counts.
