# Fintz et al. (2022): Q-learning reproduction

This benchmark re-evaluates the reward-oriented four-arm Q-learning model described in:

> Fintz, M., Osadchy, M., & Hertz, U. (2022). Using deep learning to predict human decisions and using cognitive models to explain deep learning models. *Scientific Reports*, 12, 4736. https://doi.org/10.1038/s41598-022-08863-0

The paper reports 68.2% choice accuracy for its reward-oriented Q-learning model on the Bahrami–Navajas dataset (965 participants, 150 rounds, four options).

## A fitting-unit ambiguity in the paper

The paper contains two descriptions that should not be silently reconciled:

- Its **Data preparation for models** section says the reward-oriented model was fitted for each participant independently.
- Its **Q-learning model** section says the likelihood was aggregated over all participants and yielded one population-level pair of `alpha` and `beta`.

The benchmark supports both interpretations:

- `--mode population`: one shared `alpha` and `beta` fitted to the sum of all participants' log-likelihoods. This follows the dedicated Q-learning subsection and is the primary comparison to the reported 68.2% result.
- `--mode participant`: separate `alpha` and `beta` fitted for each participant. This follows the Data preparation wording and is an ambiguity check, not silently substituted for the population result.
- `--mode both`: runs both and keeps the outputs in separate folders.

## Model implementation

For each participant, all four action values start at 50 reward points. The reward file is rescaled by the dataset specification from `[0, 98]` to `[0, 1]`, so HumanChoice uses `Q0 = 50/98`.

For the chosen action:

`Q[a] <- Q[a] + alpha * (reward - Q[a])`

Unchosen values are unchanged. Choice probabilities are a four-option softmax over `beta_normalized * Q_normalized`. Since `Q_points = 98 * Q_normalized`, the equivalent inverse temperature in point units is `beta_points = beta_normalized / 98`.

For accuracy, each prediction is the argmax of the **pre-trial** Q values. Trials without a recorded choice are excluded from the accuracy denominator. Missed trials remain at their original sequence positions and do not update Q values.

## Numerical choices and deviations

The article specifies `0 <= alpha <= 1`, `beta > 0`, and L-BFGS-B optimisation, but does not report optimiser initial values, number of starts, or a finite upper bound for beta. The implementation therefore:

- Uses seeded multi-start L-BFGS-B (default: 8 starts).
- Uses a declared numerical cap `beta_normalized <= 20` (equivalent to `beta_points <= 20/98`).
- Reports whether either fitted parameter reaches a bound and records every optimiser start.
- Computes a participant-cluster bootstrap 95% interval for overall micro-accuracy as an additional uncertainty summary not reported in the paper.

These implementation choices are recorded in `reproduction_config.json` and must be included when discussing agreement or disagreement with 68.2%.

## Run

From the repository root, after `py -m pip install -e .`:

```powershell
py -m humanchoice.reproduction.fintz_2022 `
  --spec ".\configs\bahrami_navajas_2020.json" `
  --out ".\results\published_reproduction\fintz_2022_q_learning" `
  --mode population `
  --starts 8 `
  --seed 2026
```

Run the participant-level wording as a separate sensitivity/ambiguity check:

```powershell
py -m humanchoice.reproduction.fintz_2022 `
  --spec ".\configs\bahrami_navajas_2020.json" `
  --out ".\results\published_reproduction\fintz_2022_q_learning_both" `
  --mode both `
  --starts 8 `
  --seed 2026
```

The command requires the full 965-participant, 150-trial-per-participant sample, the four choice labels `1`–`4`, no participant exclusions in the reproduction spec, and reward rescaling from `[0, 98]` to `[0, 1]`.

## Outputs

Each mode folder contains:

- `summary.json`: fitted parameters, fit diagnostics, accuracy, confidence interval, and difference from 68.2%.
- `optimizer_restarts.csv`: all population-level optimizer starts (population mode only).
- `participant_accuracy.csv`: accuracy and observed-trial count by anonymised participant ID.
- `accuracy_by_schedule.csv`: accuracy by payoff group.
- `trial_predictions.csv`: pre-trial greedy prediction and correctness for each trial; missed trials have no correctness score.
- `reproduction_report.md`: result, assumptions, and methodological limitations.

The parent folder contains `reproduction_config.json` with dataset SHA-256, package version, seed, and benchmark settings. Raw participant data are not copied into the result directory.

A close match to 68.2% is evidence of numerical agreement under the documented implementation, not proof of bit-for-bit replication. A discrepancy should be reported and investigated, not tuned away.
