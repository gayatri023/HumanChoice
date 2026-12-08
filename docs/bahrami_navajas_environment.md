# Bahrami–Navajas schedule-replay environment

`humanchoice.envs.BahramiNavajasBandit` replays the fixed four-arm reward
trajectories stored in `reward_c1` through `reward_c4` in the Bahrami–Navajas
OSF dataset. `make_bahrami_navajas_env_factory(dataset)` verifies that each
participant has trial positions 1–150 and that all participants within a
`payoff_group` share the same ordered 150 × 4 reward matrix.

The source schedule is in points on the documented 0–98 scale. The environment
returns each selected arm's reward divided by 98, matching the [0, 1] scale used
by the HumanChoice loader and models.

## Missed trials

The existing `ChoiceModel.simulate` protocol handles a forced missed trial by
calling `env.step(0, rng)`, discarding the returned reward, and skipping the
model-state update. The schedule-replay environment therefore advances exactly
one row for every missed trial. No missed outcome is passed to the simulated
agent or recorded as an observed reward.

## CLI use

After the CLI integration patch is applied, run the real-schedule full-session
checks with:

```powershell
py -m humanchoice.cli fit `
  --spec .\configs\bahrami_navajas_2020.json `
  --out .\results\bahrami_navajas `
  --env bahrami_navajas
```

Do not run the complete fit until the published-result reproduction and
pre-fit task checks have been reviewed. The environment only enables the
full-session outcome checks; it does not itself establish that the full model
analysis is scientifically complete.
