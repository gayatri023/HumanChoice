#!/usr/bin/env python3
"""Inspect a downloaded Bahrami–Navajas CSV before mapping it into HumanChoice.

This script does not modify the source CSV and does not guess a final schema.
It prints structural information, candidate column names, missingness, and
participant/trial diagnostics when likely identifier columns can be detected.
Participant identifiers are never printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

ROLE_PATTERNS: dict[str, tuple[str, ...]] = {
    "participant_id": (r"participant", r"subject", r"subj", r"^id$", r"worker"),
    "trial": (r"trial", r"round", r"period", r"time.?step"),
    "choice": (r"choice", r"selected", r"action", r"response", r"arm.?chosen", r"option.?chosen"),
    "reward": (r"reward", r"outcome", r"earned", r"payoff.?obtained", r"points.?won"),
    "reaction_time": (r"reaction", r"response.?time", r"\brt\b", r"latency"),
    "condition": (r"condition", r"schedule", r"drift", r"group", r"block.?type"),
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_columns(columns: list[str]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for role, patterns in ROLE_PATTERNS.items():
        matches = [
            column
            for column in columns
            if any(re.search(pattern, column, flags=re.IGNORECASE) for pattern in patterns)
        ]
        result[role] = matches
    return result


def likely_payoff_columns(columns: list[str]) -> list[str]:
    patterns = (r"payoff", r"reward.?[abcd1-4]", r"[abcd1-4].?payoff", r"arm.?[abcd1-4]", r"option.?[abcd1-4]")
    return [c for c in columns if any(re.search(p, c, flags=re.IGNORECASE) for p in patterns)]


def safe_preview(frame: pd.DataFrame, candidates: dict[str, list[str]]) -> pd.DataFrame:
    # Preview only analytical variables; explicitly exclude likely participant identifiers.
    selected: list[str] = []
    for role in ("trial", "condition", "choice", "reward", "reaction_time"):
        selected.extend(candidates.get(role, []))
    selected.extend(likely_payoff_columns(list(frame.columns)))
    selected = list(dict.fromkeys(selected))[:12]
    if not selected:
        return pd.DataFrame()
    preview = frame[selected].head(5).copy()
    return preview


def inspect(path: Path) -> dict[str, Any]:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    frame = pd.read_csv(path, low_memory=False)
    columns = [str(c) for c in frame.columns]
    candidates = candidate_columns(columns)
    payoff_columns = likely_payoff_columns(columns)

    column_info: list[dict[str, Any]] = []
    for name in columns:
        series = frame[name]
        examples: list[str] = []
        if name not in candidates["participant_id"]:
            examples = [str(x)[:80] for x in series.dropna().drop_duplicates().head(4).tolist()]
        column_info.append(
            {
                "name": name,
                "dtype": str(series.dtype),
                "missing": int(series.isna().sum()),
                "missing_fraction": float(series.isna().mean()),
                "n_unique": int(series.nunique(dropna=True)),
                "example_values": examples,
            }
        )

    participant_candidates = candidates["participant_id"]
    trial_candidates = candidates["trial"]
    diagnostics: dict[str, Any] = {}
    if len(participant_candidates) == 1:
        id_col = participant_candidates[0]
        diagnostics["n_participants"] = int(frame[id_col].nunique(dropna=True))
        diagnostics["rows_per_participant"] = {
            "min": int(frame.groupby(id_col, dropna=True).size().min()),
            "median": float(frame.groupby(id_col, dropna=True).size().median()),
            "max": int(frame.groupby(id_col, dropna=True).size().max()),
        }
        if len(trial_candidates) == 1:
            trial_col = trial_candidates[0]
            diagnostics["trials_per_participant"] = {
                "min": int(frame.groupby(id_col, dropna=True)[trial_col].nunique().min()),
                "median": float(frame.groupby(id_col, dropna=True)[trial_col].nunique().median()),
                "max": int(frame.groupby(id_col, dropna=True)[trial_col].nunique().max()),
            }
            diagnostics["duplicate_participant_trial_rows"] = int(
                frame.duplicated([id_col, trial_col]).sum()
            )

    schedule_info: dict[str, Any] = {}
    for column in candidates["condition"]:
        values = frame[column].dropna().astype(str).value_counts().head(20)
        schedule_info[column] = {str(k): int(v) for k, v in values.items()}

    summary: dict[str, Any] = {
        "file": path.name,
        "file_size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "rows": len(frame),
        "columns_count": len(columns),
        "columns": column_info,
        "candidate_mapping": candidates,
        "candidate_payoff_columns": payoff_columns,
        "possible_schedule_value_counts": schedule_info,
        "participant_trial_diagnostics": diagnostics,
        "notes": [
            "Column suggestions are heuristic only; confirm them against the task documentation.",
            "No participant identifiers or raw participant-level rows are printed.",
            "A column containing schedule labels does not by itself prove that it identifies the three payoff schedules.",
            "Reward range, timeout coding, choice coding, and payoff-vs-reward semantics require source verification.",
        ],
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Path to the downloaded raw CSV")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path for a JSON report")
    args = parser.parse_args()

    report = inspect(args.input)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
        print(f"\nSaved inspection report: {args.json_out}")


if __name__ == "__main__":
    main()
