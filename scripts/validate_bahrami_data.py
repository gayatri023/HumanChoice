#!/usr/bin/env python3
"""Validate the Bahrami–Navajas 4-arm bandit CSV without printing participant IDs.

This script is read-only: it does not alter the source CSV or HumanChoice files.
It checks structural integrity, missing-response patterns, condition consistency,
choice coding, reaction times, and whether observed rewards match the selected arm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "id", "choice", "reward", "rt", "payoff_group",
    "reward_c1", "reward_c2", "reward_c3", "reward_c4",
]
CHOICE_COLUMNS = ["choice", "reward", "rt"]
ARM_REWARD_COLUMNS = ["reward_c1", "reward_c2", "reward_c3", "reward_c4"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_int(value: Any) -> int | None:
    if pd.isna(value):
        return None
    return int(value)


def validate(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    frame = pd.read_csv(path, low_memory=False)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    participant_rows = frame.groupby("id", dropna=True).size()
    n_participants = int(frame["id"].nunique(dropna=True))

    # Count missingness patterns without showing any participant-level records.
    missing_patterns: list[dict[str, Any]] = []
    pattern_counts = frame[CHOICE_COLUMNS].isna().value_counts(dropna=False)
    for pattern, count in pattern_counts.items():
        flags = dict(zip(CHOICE_COLUMNS, (bool(value) for value in pattern)))
        missing_patterns.append({"missing": flags, "rows": int(count)})

    # Participant block/order check: a participant should occur in one continuous
    # block if source row order preserves each participant's trial sequence.
    block_number = frame["id"].ne(frame["id"].shift()).cumsum()
    id_block_counts = (
        pd.DataFrame({"id": frame["id"], "block": block_number})
        .dropna(subset=["id"])
        .groupby("id")["block"]
        .nunique()
    )
    participants_in_multiple_blocks = int((id_block_counts > 1).sum())
    participant_blocks = int(frame["id"].ne(frame["id"].shift()).sum()) if len(frame) else 0

    # Each participant should ideally have one payoff group throughout.
    groups_per_participant = frame.groupby("id", dropna=True)["payoff_group"].nunique()
    participants_with_multiple_groups = int((groups_per_participant > 1).sum())
    participant_group_counts: dict[str, int] = {}
    if participants_with_multiple_groups == 0:
        unique_participant_groups = frame[["id", "payoff_group"]].drop_duplicates()
        participant_group_counts = {
            str(group): int(count)
            for group, count in unique_participant_groups["payoff_group"].value_counts().sort_index().items()
        }

    observed_choices = frame["choice"].dropna()
    valid_choice_mask = observed_choices.isin([1, 2, 3, 4])
    invalid_choice_values = sorted(observed_choices.loc[~valid_choice_mask].unique().tolist())

    # Validate reward against the schedule value for the selected arm.
    valid_pair_mask = frame["choice"].notna() & frame["reward"].notna()
    valid_pair_mask &= frame["choice"].isin([1, 2, 3, 4])
    selected_rows = frame.loc[valid_pair_mask]
    choice_indices = selected_rows["choice"].astype(int).to_numpy() - 1
    reward_matrix = selected_rows[ARM_REWARD_COLUMNS].to_numpy(dtype=float)
    expected_rewards = reward_matrix[np.arange(len(selected_rows)), choice_indices]
    observed_rewards = selected_rows["reward"].to_numpy(dtype=float)
    reward_matches = np.isclose(observed_rewards, expected_rewards, rtol=0.0, atol=1e-9)
    reward_mismatches = int((~reward_matches).sum())

    rt = frame["rt"].dropna()
    rt_summary: dict[str, Any] = {
        "observed_count": int(rt.size),
        "minimum_ms": float(rt.min()) if not rt.empty else None,
        "median_ms": float(rt.median()) if not rt.empty else None,
        "maximum_ms": float(rt.max()) if not rt.empty else None,
        "at_or_below_zero_count": int((rt <= 0).sum()),
        "above_4000_ms_count": int((rt > 4000).sum()),
    }

    reward_group_rows = {
        str(group): int(count)
        for group, count in frame["payoff_group"].value_counts(dropna=False).sort_index().items()
    }

    arm_reward_summary: dict[str, dict[str, Any]] = {}
    for column in ARM_REWARD_COLUMNS:
        series = frame[column]
        arm_reward_summary[column] = {
            "missing": int(series.isna().sum()),
            "minimum": float(series.min()) if series.notna().any() else None,
            "maximum": float(series.max()) if series.notna().any() else None,
            "unique_values": int(series.nunique(dropna=True)),
        }

    return {
        "file": path.name,
        "file_size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "structure": {
            "rows": len(frame),
            "columns": [str(column) for column in frame.columns],
            "participant_count": n_participants,
            "rows_per_participant": {
                "minimum": int(participant_rows.min()) if not participant_rows.empty else None,
                "median": float(participant_rows.median()) if not participant_rows.empty else None,
                "maximum": int(participant_rows.max()) if not participant_rows.empty else None,
                "participants_not_equal_to_150_rows": int((participant_rows != 150).sum()),
            },
        },
        "missingness": {
            "counts": {column: int(frame[column].isna().sum()) for column in CHOICE_COLUMNS},
            "patterns": missing_patterns,
        },
        "choice_validation": {
            "observed_choice_count": int(observed_choices.size),
            "valid_choice_values": sorted(
                int(value) for value in observed_choices.loc[valid_choice_mask].unique().tolist()
            ),
            "invalid_choice_count": int((~valid_choice_mask).sum()),
            "invalid_choice_values": [str(value) for value in invalid_choice_values],
        },
        "reward_consistency": {
            "rows_with_observed_choice_and_reward": int(valid_pair_mask.sum()),
            "matches_selected_arm_reward": int(reward_matches.sum()),
            "mismatches_selected_arm_reward": reward_mismatches,
        },
        "reaction_time_ms": rt_summary,
        "payoff_groups": {
            "row_counts": reward_group_rows,
            "participants_with_more_than_one_group": participants_with_multiple_groups,
            "participant_counts_by_group_if_consistent": participant_group_counts,
        },
        "source_row_order": {
            "participant_blocks_in_file": participant_blocks,
            "participants_appearing_in_multiple_blocks": participants_in_multiple_blocks,
            "rows_are_contiguous_by_participant": participants_in_multiple_blocks == 0,
            "note": "Contiguous participant blocks are necessary but do not alone prove chronological trial order.",
        },
        "arm_reward_columns": arm_reward_summary,
        "interpretation_notes": [
            "Missing choice/reward/rt rows may represent missed responses, but compare the joint missingness pattern with the task documentation.",
            "A reward mismatch may indicate coding, timing, or data-definition differences; investigate before excluding rows.",
            "The dataset description reports 975 participants; compare that claim with the CSV's observed participant count.",
            "No participant IDs or raw participant-level observations are printed.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Path to DataAllSubjectsRewards.csv")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path for a JSON report")
    args = parser.parse_args()

    report = validate(args.input)
    output = json.dumps(report, indent=2, ensure_ascii=False)
    print(output)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(output + "\n", encoding="utf-8")
        print(f"\nSaved validation report: {args.json_out}")


if __name__ == "__main__":
    main()
