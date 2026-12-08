"""Replay the published Bahrami--Navajas four-arm reward schedules.

The environment consumes one row of the participant-independent schedule per
call to :meth:`step`.  This is intentional: ``ChoiceModel.simulate`` calls
``env.step(0, rng)`` on a missed trial, discards that outcome, and therefore
advances the task clock without a choice, observed reward, or learning update.

Schedule columns are stored in the source dataset in points (0--98).  Rewards
returned by this environment are divided by 98 to match the [0, 1] scale used
by the HumanChoice dataset loader and fitted choice models.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from humanchoice.data import BehaviouralDataset

REWARD_COLUMNS = ("reward_c1", "reward_c2", "reward_c3", "reward_c4")
PARTICIPANT_COLUMN = "participant_id"
CONDITION_COLUMN = "condition"
TRIAL_COLUMN = "trial"
DEFAULT_REWARD_MAX = 98.0
DEFAULT_N_TRIALS = 150


class BahramiNavajasBandit:
    """Deterministic four-arm replay environment for one payoff schedule.

    Parameters
    ----------
    reward_schedule:
        A finite ``(T, 4)`` matrix in original task points.  The standard
        Bahrami--Navajas schedule has 150 rows and values in [0, 98].
    condition:
        Optional payoff-group label, retained for provenance and diagnostics.
    reward_max:
        Divisor used to put returned rewards on the model's [0, 1] scale.
    """

    n_actions = 4

    def __init__(
        self,
        reward_schedule: ArrayLike,
        condition: str | int | None = None,
        reward_max: float = DEFAULT_REWARD_MAX,
    ) -> None:
        schedule = np.asarray(reward_schedule, dtype=np.float64)
        if schedule.ndim != 2 or schedule.shape[1] != self.n_actions or schedule.shape[0] < 1:
            raise ValueError("reward_schedule must have shape (T, 4), with T >= 1")
        if not np.isfinite(schedule).all():
            raise ValueError("reward_schedule must contain only finite values")
        if not np.isfinite(reward_max) or reward_max <= 0:
            raise ValueError("reward_max must be a positive finite number")
        if np.any(schedule < 0.0) or np.any(schedule > reward_max):
            raise ValueError(f"reward_schedule values must lie in [0, {reward_max:g}]")

        self.condition = None if condition is None else str(condition)
        self.reward_max = float(reward_max)
        self._rewards = np.array(schedule / self.reward_max, dtype=np.float64, copy=True)
        self._rewards.setflags(write=False)
        self._trial_index = 0
        self.good_arm_history: list[int] = []

    @property
    def n_trials(self) -> int:
        """Number of trial positions in the fixed schedule."""
        return int(self._rewards.shape[0])

    @property
    def trial_index(self) -> int:
        """Zero-based index of the next schedule row to be consumed."""
        return self._trial_index

    @property
    def reward_schedule(self) -> NDArray[np.float64]:
        """Return a defensive copy of the normalized reward schedule."""
        return self._rewards.copy()

    def reset(self, rng: np.random.Generator) -> None:
        """Return the schedule clock and optimal-arm history to trial one."""
        del rng  # The schedule is deterministic; the protocol still accepts an RNG.
        self._trial_index = 0
        self.good_arm_history = []

    def step(self, action: int, rng: np.random.Generator) -> float:
        """Consume one trial and return only the reward for ``action``.

        The RNG is unused because the published payoff schedules are fixed,
        not newly sampled on each trial.
        """
        del rng
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
            raise TypeError("action must be an integer index in [0, 4)")
        action_index = int(action)
        if not 0 <= action_index < self.n_actions:
            raise ValueError("action must be an integer index in [0, 4)")
        if self._trial_index >= self.n_trials:
            raise RuntimeError(f"schedule exhausted after {self.n_trials} trials; call reset() before stepping again")

        row = self._trial_index
        self.good_arm_history.append(int(np.argmax(self._rewards[row])))
        reward = float(self._rewards[row, action_index])
        self._trial_index += 1
        return reward


class BahramiNavajasEnvironmentFactory:
    """Create schedule-replay environments by participant payoff-group label."""

    def __init__(self, schedules: Mapping[str, ArrayLike], reward_max: float = DEFAULT_REWARD_MAX) -> None:
        if not schedules:
            raise ValueError("at least one payoff-group schedule is required")
        self._schedules = {
            str(condition): np.array(schedule, dtype=np.float64, copy=True)
            for condition, schedule in schedules.items()
        }
        self.reward_max = float(reward_max)

    def __call__(self, condition: str | int) -> BahramiNavajasBandit:
        key = str(condition)
        try:
            schedule = self._schedules[key]
        except KeyError as exc:
            raise ValueError(f"unknown Bahrami-Navajas payoff_group {key!r}; available groups: {sorted(self._schedules)}") from exc
        return BahramiNavajasBandit(schedule, condition=key, reward_max=self.reward_max)

    @property
    def conditions(self) -> tuple[str, ...]:
        """Payoff-group labels represented by this factory."""
        return tuple(sorted(self._schedules))


def make_bahrami_navajas_env_factory(
    dataset: BehaviouralDataset,
    *,
    participant_column: str = PARTICIPANT_COLUMN,
    condition_column: str = CONDITION_COLUMN,
    trial_column: str = TRIAL_COLUMN,
    reward_columns: tuple[str, str, str, str] = REWARD_COLUMNS,
    reward_max: float = DEFAULT_REWARD_MAX,
    expected_trials: int = DEFAULT_N_TRIALS,
) -> BahramiNavajasEnvironmentFactory:
    """Build a validated factory from the retained columns of a loaded dataset.

    Every participant must have one condition and a complete 1..T schedule.
    Within a payoff group, all participants must have exactly the same ordered
    reward matrix.  This prevents accidentally treating participant-specific
    or misordered reward trajectories as a shared published schedule.
    """
    frame = dataset.df
    required = {participant_column, condition_column, trial_column, *reward_columns}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"dataset is missing schedule columns: {missing}")
    if frame.empty:
        raise ValueError("cannot build a schedule factory from an empty dataset")
    if frame[participant_column].isna().any():
        raise ValueError("participant identifiers must not be missing")

    schedules: dict[str, NDArray[np.float64]] = {}
    expected_index = np.arange(1, expected_trials + 1, dtype=np.float64)

    for participant_id, participant in frame.groupby(participant_column, sort=False):
        conditions = participant[condition_column].dropna().astype(str).unique()
        if len(conditions) != 1 or participant[condition_column].isna().any():
            raise ValueError(f"participant {participant_id!r} must belong to exactly one non-missing payoff group")
        condition = str(conditions[0])
        ordered = participant.sort_values(trial_column, kind="stable")
        trial_values = pd.to_numeric(ordered[trial_column], errors="coerce").to_numpy(dtype=np.float64)
        if trial_values.shape != expected_index.shape or not np.array_equal(trial_values, expected_index):
            raise ValueError(
                f"participant {participant_id!r} must have exactly trials 1..{expected_trials} "
                "to construct a complete schedule"
            )

        matrix = ordered.loc[:, list(reward_columns)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if matrix.shape != (expected_trials, 4) or not np.isfinite(matrix).all():
            raise ValueError(f"participant {participant_id!r} has an incomplete or non-numeric reward schedule")
        if np.any(matrix < 0.0) or np.any(matrix > reward_max):
            raise ValueError(f"participant {participant_id!r} has schedule values outside [0, {reward_max:g}]")

        reference = schedules.get(condition)
        if reference is None:
            schedules[condition] = matrix.copy()
        elif not np.array_equal(reference, matrix):
            raise ValueError(
                f"participants in payoff group {condition!r} do not share the same ordered reward schedule"
            )

    return BahramiNavajasEnvironmentFactory(schedules, reward_max=reward_max)
