from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from humanchoice.data.ingestion import BehaviouralDataset
from humanchoice.models import QLearning
from humanchoice.reproduction.fintz_2022 import (
    INITIAL_Q_NORMALIZED,
    fit_population_q_learning,
    run_fintz_2022_reproduction,
    score_q_learning,
)
from humanchoice.utils import MISSED


def make_dataset() -> BehaviouralDataset:
    rows = []
    sequences = {
        "p1": (["1", "2", None, "2", "3"], [80.0, 60.0, np.nan, 70.0, 90.0]),
        "p2": (["2", "2", "1", None, "4"], [70.0, 75.0, 30.0, np.nan, 55.0]),
        "p3": (["4", "3", "3", "2", "1"], [20.0, 40.0, 45.0, 60.0, 85.0]),
    }
    for participant_id, (choices, rewards) in sequences.items():
        for trial, (choice, reward) in enumerate(zip(choices, rewards), start=1):
            rows.append(
                {
                    "participant_id": participant_id,
                    "trial": trial,
                    "choice": choice,
                    "reward": reward,
                    "condition": "2" if participant_id != "p3" else "3",
                }
            )
    return BehaviouralDataset(
        pd.DataFrame(rows),
        choice_categories=("1", "2", "3", "4"),
        missing="mark",
        reward_values=None,
        reward_range=(0.0, 98.0),
        rescale_rewards=True,
    )


def test_initial_q_value_is_fifty_points_on_normalised_scale() -> None:
    model = QLearning(4, q0=INITIAL_Q_NORMALIZED)
    state = model.init_state(np.array([0.3, 2.0]))
    assert np.allclose(state, np.full(4, 50.0 / 98.0))


def test_population_fit_uses_one_shared_parameter_pair_and_resets_each_subject() -> None:
    dataset = make_dataset()
    fit, restarts = fit_population_q_learning(dataset, n_starts=2, seed=13)

    assert fit.n_participants == 3
    assert fit.n_observed_choices == 13
    assert 0.0 <= fit.alpha <= 1.0
    assert 1e-8 <= fit.beta_normalized <= 20.0
    assert fit.beta_points == pytest.approx(fit.beta_normalized / 98.0)
    assert len(restarts) == 2
    assert restarts["nll"].notna().all()


def test_score_excludes_missed_trials_from_accuracy_but_keeps_them_in_predictions() -> None:
    dataset = make_dataset()
    params = {pid: {"alpha": 0.3, "beta": 2.0} for pid in dataset.participants}
    overall, participants, by_condition, predictions = score_q_learning(dataset, params)

    assert overall["n_participants"] == 3
    assert overall["n_observed_choices"] == 13
    assert len(predictions) == 15
    assert int((~predictions["observed"]).sum()) == 2
    assert predictions.loc[~predictions["observed"], "correct"].isna().all()
    assert set(participants["participant_id"]) == {"p1", "p2", "p3"}
    assert set(by_condition["condition"]) == {"2", "3"}


def test_missed_trial_leaves_q_values_unchanged_for_next_trial() -> None:
    model = QLearning(4, q0=INITIAL_Q_NORMALIZED)
    choices = np.array([0, MISSED, 1], dtype=int)
    rewards = np.array([0.9, 0.0, 0.7], dtype=float)
    trajectory = model.trajectory([0.4, 2.0], choices, rewards)

    # Trial 2 is missed: the pre-trial Q vector for trial 3 is unchanged.
    assert np.allclose(trajectory["values"][1], trajectory["values"][2])
    assert trajectory["observed"].tolist() == [True, False, True]


def test_population_fit_rejects_non_four_arm_data() -> None:
    df = pd.DataFrame(
        {
            "participant_id": ["p1", "p1"],
            "trial": [1, 2],
            "choice": ["1", "2"],
            "reward": [0.5, 0.6],
        }
    )
    dataset = BehaviouralDataset(df, choice_categories=("1", "2"), reward_values=None)
    with pytest.raises(ValueError, match="requires four options"):
        fit_population_q_learning(dataset, n_starts=1)


def test_benchmark_writes_separate_population_and_participant_outputs(tmp_path) -> None:
    dataset = make_dataset()
    output = run_fintz_2022_reproduction(
        dataset, tmp_path, mode="both", n_starts=2, seed=17
    )

    assert "population_fit" in output
    assert "participant_fits" in output
    assert (tmp_path / "population" / "summary.json").exists()
    assert (tmp_path / "participant" / "summary.json").exists()
    assert (tmp_path / "participant" / "participant_fits.csv").exists()
    assert (tmp_path / "reproduction_config.json").exists()
