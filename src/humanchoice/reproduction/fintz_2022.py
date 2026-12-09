"""Q-learning reproduction benchmark for Fintz, Osadchy & Hertz (2022).

The paper reports a 68.2% reward-oriented Q-learning accuracy on the 965-person,
150-round, four-arm Bahrami--Navajas dataset. The paper contains two descriptions
of the fitting unit: the data-preparation section says the reward-oriented model
was fitted independently per participant, while the Q-learning subsection says
that alpha and beta were estimated jointly for the entire population. This module
supports both readings and keeps them explicitly separate.

The source dataset is rescaled by HumanChoice from points in [0, 98] to [0, 1].
Consequently Q0=50 points is represented as 50/98, and beta_points is
beta_normalized/98 so that beta_points * Q_points == beta_normalized * Q_normalized.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult, minimize

import humanchoice
from humanchoice.data import DatasetSpec, load_dataset
from humanchoice.data.ingestion import BehaviouralDataset
from humanchoice.fitting import fit_dataset
from humanchoice.models import QLearning
from humanchoice.utils import MISSED

PUBLISHED_ACCURACY = 0.682
REWARD_POINTS_MAX = 98.0
INITIAL_Q_POINTS = 50.0
INITIAL_Q_NORMALIZED = INITIAL_Q_POINTS / REWARD_POINTS_MAX


@dataclass(frozen=True)
class Fintz2022Fit:
    """Population-level Q-learning fit and optimizer diagnostics."""

    alpha: float
    beta_normalized: float
    beta_points: float
    nll: float
    n_observed_choices: int
    n_participants: int
    n_starts: int
    n_successful_starts: int
    best_success: bool
    best_message: str
    best_iterations: int
    start_agreement: float
    alpha_at_bound: bool
    beta_at_bound: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _participant_sequences(dataset: BehaviouralDataset) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Materialise independent participant sequences in a stable ID order."""
    sequences = [(str(pid), choices, rewards) for pid, choices, rewards in dataset]
    sequences.sort(key=lambda item: item[0])
    if not sequences:
        raise ValueError("dataset contains no participants")
    if any(not np.any(choices != MISSED) for _, choices, _ in sequences):
        raise ValueError("every participant must have at least one observed choice")
    return sequences


def fit_population_q_learning(
    dataset: BehaviouralDataset,
    *,
    n_starts: int = 8,
    seed: int = 2026,
    beta_upper_normalized: float = 20.0,
) -> tuple[Fintz2022Fit, pd.DataFrame]:
    """Fit one shared alpha/beta by maximising the summed participant log-likelihood.

    Each participant's Q values reset to 50 points (50/98 after data rescaling).
    Missed trials remain in their original positions and are skipped by the model
    likelihood/state update. ``beta_upper_normalized`` is an explicit numerical
    cap inherited from the current HumanChoice Q-learning parameterisation; the
    paper states beta > 0 but does not report a finite upper bound.

    Returns the fit and one row per optimizer start.
    """
    if dataset.n_actions != 4:
        raise ValueError(f"Fintz et al. (2022) benchmark requires four options; got {dataset.n_actions}")
    if isinstance(n_starts, bool) or n_starts < 1:
        raise ValueError("n_starts must be a positive integer")
    if not np.isfinite(beta_upper_normalized) or not 1e-7 < beta_upper_normalized <= 20.0:
        raise ValueError("beta_upper_normalized must lie in (1e-7, 20], matching the QLearning model's numerical cap")

    sequences = _participant_sequences(dataset)
    model = QLearning(n_actions=4, q0=INITIAL_Q_NORMALIZED)
    # The reproduction cap is explicit and may differ from the package default.
    model.bounds = ((0.0, 1.0), (1e-8, float(beta_upper_normalized)))
    n_observed = int(sum(np.count_nonzero(c != MISSED) for _, c, _ in sequences))
    if n_observed == 0:
        raise ValueError("dataset contains no observed choices")

    bounds = [(0.0, 1.0), (1e-8, float(beta_upper_normalized))]

    def objective(theta: np.ndarray) -> float:
        # log_likelihood creates a fresh Q vector for each participant, as required.
        total_nll = 0.0
        for _, choices, rewards in sequences:
            total_nll -= model.log_likelihood(theta, choices, rewards)
        return float(total_nll) if np.isfinite(total_nll) else 1e100

    rng = np.random.default_rng(seed)
    starts = [model.sample_params(rng) for _ in range(n_starts)]
    runs: list[OptimizeResult] = [
        minimize(
            objective,
            np.clip(start, [bound[0] for bound in bounds], [bound[1] for bound in bounds]),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 3000, "ftol": 1e-12},
        )
        for start in starts
    ]
    finite_runs = [run for run in runs if np.isfinite(float(run.fun))]
    if not finite_runs:
        raise RuntimeError("population Q-learning likelihood was non-finite for every optimizer start")
    best = min(finite_runs, key=lambda run: float(run.fun))
    alpha, beta_normalized = (float(value) for value in best.x)
    tol = 1e-5
    agreement = float(np.mean([float(run.fun) <= float(best.fun) + 1e-2 for run in finite_runs]))
    fit = Fintz2022Fit(
        alpha=alpha,
        beta_normalized=beta_normalized,
        beta_points=beta_normalized / REWARD_POINTS_MAX,
        nll=float(best.fun),
        n_observed_choices=n_observed,
        n_participants=len(sequences),
        n_starts=n_starts,
        n_successful_starts=sum(bool(run.success) for run in finite_runs),
        best_success=bool(best.success),
        best_message=str(best.message),
        best_iterations=int(getattr(best, "nit", 0)),
        start_agreement=agreement,
        alpha_at_bound=bool(min(alpha, 1.0 - alpha) <= tol),
        beta_at_bound=bool(beta_normalized - 1e-8 <= tol or beta_upper_normalized - beta_normalized <= tol),
    )
    restart_rows = pd.DataFrame(
        [
            {
                "start": index,
                "start_alpha": float(start[0]),
                "start_beta_normalized": float(start[1]),
                "final_alpha": float(run.x[0]),
                "final_beta_normalized": float(run.x[1]),
                "nll": float(run.fun),
                "success": bool(run.success),
                "iterations": int(getattr(run, "nit", 0)),
                "message": str(run.message),
            }
            for index, (start, run) in enumerate(zip(starts, runs), start=1)
        ]
    )
    return fit, restart_rows


def _condition_lookup(dataset: BehaviouralDataset) -> dict[str, str]:
    if "condition" not in dataset.df.columns:
        return {pid: "all" for pid in dataset.participants}
    result: dict[str, str] = {}
    for pid, group in dataset.df.groupby("participant_id", sort=False):
        values = group["condition"].dropna().astype(str).unique()
        if len(values) != 1:
            raise ValueError(f"participant {pid} has {len(values)} distinct condition values")
        result[str(pid)] = str(values[0])
    return result


def score_q_learning(
    dataset: BehaviouralDataset,
    params_by_participant: dict[str, dict[str, float]],
) -> tuple[dict[str, float | int], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score greedy argmax-Q predictions on observed choices only.

    Returns overall summary, participant metrics, condition metrics and trial-level
    predictions. Model values are captured before each trial, matching the paper's
    prediction of the current action from the Q values learned up to that point.
    """
    model = QLearning(n_actions=4, q0=INITIAL_Q_NORMALIZED)
    conditions = _condition_lookup(dataset)
    participant_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []

    for pid, choices, rewards in _participant_sequences(dataset):
        if pid not in params_by_participant:
            raise ValueError(f"no Q-learning parameters supplied for participant {pid}")
        params = params_by_participant[pid]
        theta = np.asarray(
            [params[name] for name in model.param_names],
            dtype=np.float64,
        )
        trajectory = model.trajectory(theta, choices, rewards)
        predicted = np.argmax(trajectory["values"], axis=1)
        observed = trajectory["observed"]
        correct = (predicted == choices) & observed
        n_obs = int(observed.sum())
        n_correct = int(correct.sum())
        participant_rows.append(
            {
                "participant_id": pid,
                "condition": conditions[pid],
                "n_observed_choices": n_obs,
                "n_correct": n_correct,
                "accuracy": n_correct / n_obs if n_obs else np.nan,
            }
        )

        participant_frame = dataset.df[dataset.df["participant_id"].astype(str) == pid]
        trial_values = participant_frame["trial"].to_numpy(dtype=int)
        if len(trial_values) != len(choices):
            raise ValueError(f"trial rows do not align with choices for participant {pid}")
        for index, trial in enumerate(trial_values):
            is_observed = bool(observed[index])
            prediction_rows.append(
                {
                    "participant_id": pid,
                    "condition": conditions[pid],
                    "trial": int(trial),
                    "observed": is_observed,
                    "observed_choice": dataset.choice_categories[int(choices[index])] if is_observed else None,
                    "predicted_choice": dataset.choice_categories[int(predicted[index])],
                    "correct": bool(correct[index]) if is_observed else None,
                }
            )

    participants = pd.DataFrame(participant_rows)
    predictions = pd.DataFrame(prediction_rows)
    n_total = int(participants["n_observed_choices"].sum())
    n_correct_total = int(participants["n_correct"].sum())
    overall: dict[str, float | int] = {
        "n_participants": len(participants),
        "n_observed_choices": n_total,
        "n_correct": n_correct_total,
        "accuracy_micro": n_correct_total / n_total,
        "accuracy_macro_participant": float(participants["accuracy"].mean()),
    }

    group_rows = []
    for condition, group in participants.groupby("condition", sort=True):
        n = int(group["n_observed_choices"].sum())
        correct_count = int(group["n_correct"].sum())
        group_rows.append(
            {
                "condition": condition,
                "n_participants": len(group),
                "n_observed_choices": n,
                "n_correct": correct_count,
                "accuracy_micro": correct_count / n,
                "accuracy_macro_participant": float(group["accuracy"].mean()),
            }
        )
    return overall, participants, pd.DataFrame(group_rows), predictions


def _bootstrap_micro_accuracy(
    participants: pd.DataFrame, *, n_bootstrap: int = 2000, seed: int = 2026
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    correct = participants["n_correct"].to_numpy(dtype=float)
    observed = participants["n_observed_choices"].to_numpy(dtype=float)
    indices = rng.integers(0, len(participants), size=(n_bootstrap, len(participants)))
    numerators = correct[indices].sum(axis=1)
    denominators = observed[indices].sum(axis=1)
    draws = numerators / denominators
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return float(lower), float(upper)


def _write_mode_outputs(
    outdir: Path,
    mode: str,
    fit_summary: dict[str, Any],
    participants: pd.DataFrame,
    by_condition: pd.DataFrame,
    predictions: pd.DataFrame,
    restarts: pd.DataFrame | None,
    *,
    seed: int,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    participants.to_csv(outdir / "participant_accuracy.csv", index=False)
    by_condition.to_csv(outdir / "accuracy_by_schedule.csv", index=False)
    predictions.to_csv(outdir / "trial_predictions.csv", index=False)
    if restarts is not None:
        restarts.to_csv(outdir / "optimizer_restarts.csv", index=False)
    ci_low, ci_high = _bootstrap_micro_accuracy(participants, seed=seed)
    fit_summary["accuracy_ci95_cluster_bootstrap"] = [ci_low, ci_high]
    fit_summary["published_accuracy_target"] = PUBLISHED_ACCURACY
    fit_summary["difference_from_published_percentage_points"] = (
        100.0 * (float(fit_summary["accuracy_micro"]) - PUBLISHED_ACCURACY)
    )
    (outdir / "summary.json").write_text(json.dumps(fit_summary, indent=2))

    lines = [
        "# Fintz et al. (2022): Q-learning reproduction benchmark\n",
        f"**Fit interpretation:** `{mode}`\n",
        "## Result\n",
        f"- Participants: {fit_summary['n_participants']}\n",
        f"- Observed choices scored: {fit_summary['n_observed_choices']}\n",
        f"- Greedy argmax-Q accuracy (micro): {fit_summary['accuracy_micro']:.4%}\n",
        f"- Participant-bootstrap 95% CI: [{ci_low:.4%}, {ci_high:.4%}]\n",
        f"- Published accuracy: {PUBLISHED_ACCURACY:.1%}\n",
        f"- Difference: {fit_summary['difference_from_published_percentage_points']:+.2f} percentage points\n",
        "\nThe bootstrap interval is an uncertainty summary computed here; it is not a value reported by the paper.\n",
        "## Model and scaling\n",
        f"- Initial Q value: {INITIAL_Q_POINTS:g} reward points = {INITIAL_Q_NORMALIZED:.12f} on the [0, 1] scale.\n",
        "- Update: Q(a) <- Q(a) + alpha * (r - Q(a)); unchosen options are unchanged.\n",
        "- Choice likelihood: four-option softmax over beta_normalized * Q_normalized.\n",
        "- Equivalent point-scale inverse temperature: beta_points = beta_normalized / 98.\n",
        "- Predictions: greedy argmax of pre-trial Q values; missed responses are excluded from accuracy.\n",
        "- Missed trials remain in the sequence and cause no Q update.\n",
        "\n## Fitting-unit ambiguity in the source paper\n",
        (
            "The paper's Data preparation section says the reward-oriented model was fitted separately for each participant, "
            "while its Q-learning model subsection says alpha and beta were estimated jointly for the entire population. "
            "This report keeps those readings separate rather than silently resolving the discrepancy.\n"
        ),
        "\n## Numerical details and limitations\n",
        "- Optimiser: SciPy L-BFGS-B.\n",
        "- A multi-start strategy is used here; the paper does not state the number or initial values of optimiser starts.\n",
        (
            "- The paper states beta > 0 but does not report a finite upper bound. The population implementation uses "
            f"beta_normalized <= {fit_summary.get('beta_upper_normalized', 'the configured cap')} as a declared numerical cap.\n"
        ),
        (
            "- Exact replication also depends on the source version, data preprocessing, "
            "tie-breaking convention, and parameter bounds.\n"
        ),
        "- A numerical difference from 68.2% is reported, not tuned away.\n",
        "\n## Schedule-specific accuracy\n",
        "See `accuracy_by_schedule.csv`.\n",
    ]
    (outdir / "reproduction_report.md").write_text("\n".join(lines), encoding="utf-8")


def run_fintz_2022_reproduction(
    dataset: BehaviouralDataset,
    outdir: str | Path,
    *,
    mode: str = "population",
    n_starts: int = 8,
    seed: int = 2026,
    beta_upper_normalized: float = 20.0,
) -> dict[str, Any]:
    """Run population-level, participant-level, or both fitting interpretations."""
    if mode not in {"population", "participant", "both"}:
        raise ValueError("mode must be 'population', 'participant' or 'both'")
    if dataset.n_actions != 4:
        raise ValueError("Fintz et al. (2022) reproduction requires four options")
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    model = QLearning(n_actions=4, q0=INITIAL_Q_NORMALIZED)
    output: dict[str, Any] = {}

    if mode in {"population", "both"}:
        fit, restarts = fit_population_q_learning(
            dataset, n_starts=n_starts, seed=seed, beta_upper_normalized=beta_upper_normalized
        )
        params = {pid: {"alpha": fit.alpha, "beta": fit.beta_normalized} for pid in dataset.participants}
        overall, participants, by_condition, predictions = score_q_learning(dataset, params)
        summary = {**fit.to_dict(), **overall, "fit_mode": "population", "beta_upper_normalized": beta_upper_normalized}
        _write_mode_outputs(
            out / "population", "population", summary, participants, by_condition, predictions, restarts, seed=seed
        )
        output["population_fit"] = fit
        output["population_accuracy"] = overall

    if mode in {"participant", "both"}:
        fits = fit_dataset(model, dataset, n_starts=n_starts, seed=seed, n_jobs=1)
        params_by_pid = {
            str(row["participant_id"]): {"alpha": float(row["fit_alpha"]), "beta": float(row["fit_beta"])}
            for _, row in fits.iterrows()
        }
        overall, participants, by_condition, predictions = score_q_learning(dataset, params_by_pid)
        summary = {
            **overall,
            "fit_mode": "participant",
            "median_alpha": float(fits["fit_alpha"].median()),
            "median_beta_normalized": float(fits["fit_beta"].median()),
            "mean_alpha": float(fits["fit_alpha"].mean()),
            "mean_beta_normalized": float(fits["fit_beta"].mean()),
            "n_converged": int(fits["converged"].sum()),
            "n_fits": len(fits),
        }
        (out / "participant").mkdir(parents=True, exist_ok=True)
        fits.to_csv(out / "participant" / "participant_fits.csv", index=False)
        _write_mode_outputs(out / "participant", "participant", summary, participants, by_condition, predictions, None, seed=seed)
        output["participant_fits"] = fits
        output["participant_accuracy"] = overall

    metadata = {
        "reference": "Fintz, M., Osadchy, M., & Hertz, U. (2022), Scientific Reports, 12, 4736.",
        "doi": "10.1038/s41598-022-08863-0",
        "dataset_sha256": dataset.config.get("source_sha256"),
        "dataset_name": dataset.config.get("dataset"),
        "humanchoice_version": humanchoice.__version__,
        "seed": seed,
        "mode": mode,
        "n_starts": n_starts,
        "beta_upper_normalized": beta_upper_normalized,
        "reward_points_max": REWARD_POINTS_MAX,
        "initial_q_points": INITIAL_Q_POINTS,
        "initial_q_normalized": INITIAL_Q_NORMALIZED,
        "published_accuracy_target": PUBLISHED_ACCURACY,
        "n_participants": len(dataset),
    }
    (out / "reproduction_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="HumanChoice dataset specification JSON")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--mode", choices=("population", "participant", "both"), default="population")
    parser.add_argument("--starts", type=int, default=8, help="optimizer starts per fit")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--beta-upper", type=float, default=20.0, help="numerical cap on beta after reward normalization")
    args = parser.parse_args(argv)

    spec = DatasetSpec.from_json(args.spec)
    if spec.reward_range != (0.0, 98.0) or not spec.rescale_rewards:
        parser.error("this reproduction expects rewards rescaled from the stated [0, 98] points range to [0, 1]")
    if spec.choice_categories != ["1", "2", "3", "4"]:
        parser.error("this reproduction expects choice_categories ['1', '2', '3', '4']")
    loaded = load_dataset(spec)
    if len(loaded.excluded):
        parser.error("the published benchmark uses the full participant sample; remove exclusions from the reproduction spec")
    if len(loaded.dataset) != 965:
        parser.error(f"expected 965 participants in the reference dataset, found {len(loaded.dataset)}")
    trial_counts = loaded.dataset.df.groupby("participant_id").size()
    if not (trial_counts == 150).all():
        parser.error("expected exactly 150 trial positions per participant")

    run_fintz_2022_reproduction(
        loaded.dataset,
        args.out,
        mode=args.mode,
        n_starts=args.starts,
        seed=args.seed,
        beta_upper_normalized=args.beta_upper,
    )
    print(f"Fintz et al. (2022) reproduction outputs written to {Path(args.out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
