from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from humanchoice.envs.bahrami_navajas import (
    BahramiNavajasBandit,
    make_bahrami_navajas_env_factory,
)
from humanchoice.models import RandomChoice
from humanchoice.utils import MISSED


def _schedule(offset: int = 0) -> np.ndarray:
    base = (np.arange(150, dtype=np.int64) % 40) + 10 + offset
    return np.column_stack((base, base + 1, base + 2, base + 3)).astype(float)


def _dataset_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for condition, offset in (("2", 0), ("3", 2), ("4", 4)):
        schedule = _schedule(offset)
        for participant in (f"p{condition}a", f"p{condition}b"):
            for trial in range(150):
                rows.append(
                    {
                        "participant_id": participant,
                        "condition": condition,
                        "trial": trial + 1,
                        "choice": "1",
                        "reward": schedule[trial, 0] / 98.0,
                        "reward_c1": schedule[trial, 0],
                        "reward_c2": schedule[trial, 1],
                        "reward_c3": schedule[trial, 2],
                        "reward_c4": schedule[trial, 3],
                    }
                )
    return pd.DataFrame(rows)


def test_environment_returns_only_selected_arm_reward_and_tracks_best_arm() -> None:
    schedule = np.array([[10, 20, 30, 40], [40, 30, 20, 10]], dtype=float)
    env = BahramiNavajasBandit(schedule, condition="2")
    rng = np.random.default_rng(4)

    env.reset(rng)
    assert env.step(2, rng) == pytest.approx(30 / 98)
    assert env.step(0, rng) == pytest.approx(40 / 98)
    assert env.good_arm_history == [3, 0]
    assert env.trial_index == 2


def test_missed_trial_advances_schedule_without_model_update() -> None:
    # Every arm pays the same amount on a row, making the replayed timeline
    # directly observable regardless of the simulated model's selected arm.
    schedule = np.array([[10, 10, 10, 10], [50, 50, 50, 50], [90, 90, 90, 90]], dtype=float)
    env = BahramiNavajasBandit(schedule)
    model = RandomChoice(n_actions=4)

    sim = model.simulate([], env, n_trials=3, rng=17, missed_mask=[True, False, False])

    assert sim["choices"].tolist()[0] == MISSED
    assert sim["rewards"][0] == 0.0
    assert sim["rewards"][1] == pytest.approx(50 / 98)
    assert sim["rewards"][2] == pytest.approx(90 / 98)
    assert env.trial_index == 3
    assert len(env.good_arm_history) == 3


def test_reset_restarts_schedule_and_clears_history() -> None:
    env = BahramiNavajasBandit(np.array([[10, 20, 30, 40]], dtype=float))
    rng = np.random.default_rng(1)
    env.reset(rng)
    first = env.step(3, rng)
    env.reset(rng)
    second = env.step(3, rng)
    assert first == second
    assert env.trial_index == 1
    assert env.good_arm_history == [3]


def test_step_rejects_invalid_actions_and_schedule_exhaustion() -> None:
    env = BahramiNavajasBandit(np.array([[10, 20, 30, 40]], dtype=float))
    rng = np.random.default_rng(0)
    env.reset(rng)
    with pytest.raises(ValueError):
        env.step(4, rng)
    with pytest.raises(TypeError):
        env.step(1.5, rng)  # type: ignore[arg-type]
    env.step(0, rng)
    with pytest.raises(RuntimeError, match="schedule exhausted"):
        env.step(0, rng)


def test_factory_builds_one_verified_schedule_per_payoff_group() -> None:
    dataset = SimpleNamespace(df=_dataset_frame())
    factory = make_bahrami_navajas_env_factory(dataset)  # type: ignore[arg-type]

    assert factory.conditions == ("2", "3", "4")
    env = factory(condition=3)
    env.reset(np.random.default_rng(0))
    assert env.condition == "3"
    assert env.step(0, np.random.default_rng(0)) == pytest.approx(_schedule(2)[0, 0] / 98)


def test_factory_rejects_different_sequences_within_same_group() -> None:
    frame = _dataset_frame()
    frame.loc[(frame["participant_id"] == "p2b") & (frame["trial"] == 10), "reward_c1"] += 1
    with pytest.raises(ValueError, match="do not share the same ordered reward schedule"):
        make_bahrami_navajas_env_factory(SimpleNamespace(df=frame))  # type: ignore[arg-type]


def test_factory_rejects_incomplete_or_nonconsecutive_trials() -> None:
    frame = _dataset_frame()
    frame = frame.loc[~((frame["participant_id"] == "p2a") & (frame["trial"] == 150))]
    with pytest.raises(ValueError, match="exactly trials 1..150"):
        make_bahrami_navajas_env_factory(SimpleNamespace(df=frame))  # type: ignore[arg-type]


def test_factory_rejects_unknown_payoff_group() -> None:
    factory = make_bahrami_navajas_env_factory(SimpleNamespace(df=_dataset_frame()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown Bahrami-Navajas payoff_group"):
        factory(condition="5")
