#!/usr/bin/env python3
"""Verify trial-order consistency in the Bahrami–Navajas 4-arm bandit CSV.

The raw CSV is read-only. The script never prints participant identifiers or
participant-level rows. It checks whether participants assigned to the same
payoff_group share the same ordered sequence of four-arm reward vectors. If
so, that is evidence that within-participant file order represents a common
trial sequence, but it is not proof of the original browser-side chronology.

It also summarizes observed/missed trials and reaction-time flags so the
result can be compared with the published task description.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "id", "choice", "reward", "rt", "payoff_group",
    "reward_c1", "reward_c2", "reward_c3", "reward_c4",
}
ARM_COLUMNS = ["reward_c1", "reward_c2", "reward_c3", "reward_c4"]
RESPONSE_COLUMNS = ["choice", "reward", "rt"]
EXPECTED_TRIALS = 150
TIMEOUT_MS = 4000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sequence_fingerprint(values: np.ndarray) -> str:
    """Stable digest of a participant's ordered trial-by-arm payoff matrix."""
    array = np.asarray(values, dtype="<i8", order="C")
    return hashlib.sha256(array.tobytes()).hexdigest()


def run_audit(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    frame = pd.read_csv(path, low_memory=False)
    missing_columns = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    for column in ["id", "choice", "reward", "rt", "payoff_group", *ARM_COLUMNS]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    participant_rows: list[dict[str, Any]] = []
    group_signatures: dict[str, list[str]] = {}
    group_counts: dict[str, int] = {}
    group_trial_counts: dict[str, dict[str, int]] = {}

    # sort=False preserves the source-file order within each participant.
    for participant_id, participant in frame.groupby("id", sort=False, dropna=False):
        groups = participant["payoff_group"].dropna().unique()
        group_label = str(groups[0]) if len(groups) == 1 else "MIXED_OR_MISSING"
        rows = len(participant)
        schedule_complete = not participant[ARM_COLUMNS].isna().any().any()
        signature = None
        if schedule_complete:
            signature = sequence_fingerprint(participant[ARM_COLUMNS].to_numpy())
            group_signatures.setdefault(group_label, []).append(signature)

        response_missing = participant[RESPONSE_COLUMNS].isna().all(axis=1)
        choice_observed = participant["choice"].notna()
        rt_observed = participant["rt"].notna()
        rt_over_limit = rt_observed & (participant["rt"] > TIMEOUT_MS)
        rt_nonpositive = rt_observed & (participant["rt"] <= 0)

        participant_rows.append(
            {
                "group": group_label,
                "rows": rows,
                "observed_choices": int(choice_observed.sum()),
                "missed_response_rows": int(response_missing.sum()),
                "rt_over_4000": int(rt_over_limit.sum()),
                "rt_nonpositive": int(rt_nonpositive.sum()),
                "schedule_complete": bool(schedule_complete),
            }
        )
        group_counts[group_label] = group_counts.get(group_label, 0) + 1
        group_trial_counts.setdefault(group_label, {})[str(rows)] = (
            group_trial_counts.setdefault(group_label, {}).get(str(rows), 0) + 1
        )

    participant_summary = pd.DataFrame(participant_rows)

    schedule_summary: dict[str, Any] = {}
    unique_group_fingerprints: dict[str, str] = {}
    for group, signatures in sorted(group_signatures.items()):
        unique_signatures = sorted(set(signatures))
        if len(unique_signatures) == 1:
            unique_group_fingerprints[group] = unique_signatures[0]
        schedule_summary[group] = {
            "participants_with_complete_payoff_sequences": len(signatures),
            "unique_ordered_payoff_sequences": len(unique_signatures),
            "same_ordered_sequence_for_all_participants": bool(
                len(signatures) > 0 and len(unique_signatures) == 1
            ),
            "sequence_fingerprint_prefixes": [value[:12] for value in unique_signatures[:10]],
        }

    all_groups_have_one_sequence = bool(schedule_summary) and all(
        item["same_ordered_sequence_for_all_participants"]
        for item in schedule_summary.values()
    )
    group_sequences_are_distinct = (
        len(unique_group_fingerprints) == len(schedule_summary)
        and len(set(unique_group_fingerprints.values())) == len(unique_group_fingerprints)
    )

    observed_rt = frame["rt"].dropna()
    response_missing_rows = frame[RESPONSE_COLUMNS].isna().all(axis=1)
    partial_missing_rows = frame[RESPONSE_COLUMNS].isna().any(axis=1) & ~response_missing_rows

    rows_per_participant = participant_summary["rows"]
    observed_per_participant = participant_summary["observed_choices"]
    missed_per_participant = participant_summary["missed_response_rows"]

    result: dict[str, Any] = {
        "file": path.name,
        "sha256": sha256_file(path),
        "data_shape": {
            "rows": len(frame),
            "participants": len(participant_summary),
            "payoff_groups": sorted(frame["payoff_group"].dropna().astype(int).unique().tolist()),
        },
        "participant_trial_counts": {
            "rows_per_participant_min": int(rows_per_participant.min()),
            "rows_per_participant_median": float(rows_per_participant.median()),
            "rows_per_participant_max": int(rows_per_participant.max()),
            "participants_with_exactly_150_rows": int((rows_per_participant == EXPECTED_TRIALS).sum()),
            "participants_with_observed_choices_min": int(observed_per_participant.min()),
            "participants_with_observed_choices_median": float(observed_per_participant.median()),
            "participants_with_observed_choices_max": int(observed_per_participant.max()),
            "participants_with_all_150_choices_observed": int((observed_per_participant == EXPECTED_TRIALS).sum()),
            "participants_with_at_least_one_missed_response": int((missed_per_participant > 0).sum()),
            "participants_with_fewer_than_80_observed_choices": int((observed_per_participant < 80).sum()),
        },
        "payoff_schedule_order_check": {
            "method": "Hash each participant's ordered 150-by-4 reward_c1..reward_c4 matrix, retaining source row order.",
            "groups": schedule_summary,
            "one_ordered_sequence_per_group": all_groups_have_one_sequence,
            "different_sequence_between_groups": group_sequences_are_distinct,
            "interpretation": (
                "Strong internal evidence that source row order is a common trial sequence within each payoff group."
                if all_groups_have_one_sequence and group_sequences_are_distinct
                else "Source row order is not fully confirmed by payoff-sequence fingerprints; inspect group-level differences before deriving trial indices."
            ),
        },
        "missing_response_check": {
            "fully_missing_choice_reward_rt_rows": int(response_missing_rows.sum()),
            "partially_missing_choice_reward_rt_rows": int(partial_missing_rows.sum()),
        },
        "reaction_time_flags_not_exclusions": {
            "observed_rt_count": int(observed_rt.size),
            "rt_over_4000_ms": int((observed_rt > TIMEOUT_MS).sum()),
            "rt_at_or_below_zero": int((observed_rt <= 0).sum()),
            "rt_over_4000_participant_count": int((participant_summary["rt_over_4000"] > 0).sum()),
            "note": "These are diagnostic flags only. This script does not drop rows or declare the RT values invalid.",
        },
        "group_level_counts": {
            "participants_by_group": {str(k): int(v) for k, v in sorted(group_counts.items())},
            "row_count_per_participant_by_group": group_trial_counts,
        },
        "limitations": [
            "The CSV has no explicit trial column; row position is inferred from source order within participant.",
            "Matching reward sequences support the inferred ordering but do not independently prove the browser-side timing semantics.",
            "The task description states a 4,000 ms response deadline; this script flags RT values outside that range but does not exclude them.",
            "No participant IDs or raw participant-level rows are printed.",
        ],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Path to raw participant CSV")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    report = run_audit(args.input)
    output = json.dumps(report, indent=2, ensure_ascii=False)
    print(output)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(output + "\n", encoding="utf-8")
        print(f"\nSaved audit report: {args.json_out}")


if __name__ == "__main__":
    main()
