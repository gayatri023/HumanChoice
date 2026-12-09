#!/usr/bin/env python3
"""Aggregate follow-up checks for the Bahrami–Navajas 4-arm bandit CSV.

This script reads the raw CSV without modifying it. It reports aggregate
reaction-time, participant-ID, and trial-position diagnostics. It never prints
participant identifiers or raw participant-level rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = {
    "id", "choice", "reward", "rt", "payoff_group",
    "reward_c1", "reward_c2", "reward_c3", "reward_c4",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_rt(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {"observed": 0}
    quantiles = values.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "observed": int(values.size),
        "minimum_ms": float(values.min()),
        "p01_ms": float(quantiles.loc[0.01]),
        "p05_ms": float(quantiles.loc[0.05]),
        "p25_ms": float(quantiles.loc[0.25]),
        "median_ms": float(quantiles.loc[0.50]),
        "p75_ms": float(quantiles.loc[0.75]),
        "p95_ms": float(quantiles.loc[0.95]),
        "p99_ms": float(quantiles.loc[0.99]),
        "maximum_ms": float(values.max()),
        "at_or_below_zero": int((values <= 0).sum()),
        "above_4000_ms": int((values > 4000).sum()),
        "above_4000_fraction": float((values > 4000).mean()),
    }


def audit(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    frame = pd.read_csv(path, low_memory=False)
    missing_columns = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    frame = frame.copy()
    frame["rt"] = pd.to_numeric(frame["rt"], errors="coerce")
    frame["choice"] = pd.to_numeric(frame["choice"], errors="coerce")
    frame["reward"] = pd.to_numeric(frame["reward"], errors="coerce")
    frame["trial_position_in_file"] = frame.groupby("id", sort=False).cumcount() + 1

    observed_rt = frame["rt"].notna()
    over_limit = observed_rt & (frame["rt"] > 4000)
    nonpositive = observed_rt & (frame["rt"] <= 0)
    missing_response = frame[["choice", "reward", "rt"]].isna().all(axis=1)

    rt_by_group: dict[str, Any] = {}
    for group, rows in frame.groupby("payoff_group", dropna=False):
        rt_by_group[str(group)] = describe_rt(rows["rt"])
        rt_by_group[str(group)]["rows"] = len(rows)
        rt_by_group[str(group)]["missing_response_rows"] = int(
            rows[["choice", "reward", "rt"]].isna().all(axis=1).sum()
        )

    participant_outliers = frame.assign(_over_limit=over_limit).groupby("id")[
        "_over_limit"
    ].sum()
    participants_with_outliers = participant_outliers[participant_outliers > 0]

    trial_position_counts = (
        frame.loc[over_limit, "trial_position_in_file"]
        .value_counts()
        .sort_index()
    )

    ids = pd.to_numeric(frame["id"], errors="coerce").dropna()
    id_summary: dict[str, Any] = {"unique_participants": int(ids.nunique())}
    if not ids.empty and (ids % 1 == 0).all():
        min_id = int(ids.min())
        max_id = int(ids.max())
        observed_unique = int(ids.nunique())
        id_summary.update(
            {
                "minimum_id_value": min_id,
                "maximum_id_value": max_id,
                "integer_values_missing_inside_min_max_range": int(
                    max_id - min_id + 1 - observed_unique
                ),
            }
        )

    return {
        "file": path.name,
        "file_size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "rows": len(frame),
        "participant_id_range_check": id_summary,
        "reaction_time_overall": describe_rt(frame["rt"]),
        "reaction_time_by_payoff_group": rt_by_group,
        "over_4000_ms_rows": {
            "count": int(over_limit.sum()),
            "with_choice_and_reward_observed": int(
                (over_limit & frame["choice"].notna() & frame["reward"].notna()).sum()
            ),
            "also_marked_as_missing_response": int((over_limit & missing_response).sum()),
            "participants_with_at_least_one": len(participants_with_outliers),
            "over_limit_rows_per_affected_participant": {
                "minimum": int(participants_with_outliers.min()) if len(participants_with_outliers) else 0,
                "median": float(participants_with_outliers.median()) if len(participants_with_outliers) else 0.0,
                "maximum": int(participants_with_outliers.max()) if len(participants_with_outliers) else 0,
            },
            "counts_by_trial_position": {
                str(int(k)): int(v) for k, v in trial_position_counts.items()
            },
        },
        "nonpositive_rt_rows": {
            "count": int(nonpositive.sum()),
            "with_choice_and_reward_observed": int(
                (nonpositive & frame["choice"].notna() & frame["reward"].notna()).sum()
            ),
        },
        "missing_response_rows": int(missing_response.sum()),
        "notes": [
            "The 4000 ms threshold is taken from the supplied task description; it is a diagnostic, not an automatic exclusion rule.",
            "Trial position is inferred from row order within each participant because the CSV has no explicit trial column.",
            "No participant identifiers or raw participant-level records are printed.",
            "This report does not determine why reaction times exceed 4000 ms or why the description and CSV participant counts differ.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Path to source CSV")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    report = audit(args.input)
    output = json.dumps(report, indent=2, ensure_ascii=False)
    print(output)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(output + "\n", encoding="utf-8")
        print(f"\nSaved audit report: {args.json_out}")


if __name__ == "__main__":
    main()
