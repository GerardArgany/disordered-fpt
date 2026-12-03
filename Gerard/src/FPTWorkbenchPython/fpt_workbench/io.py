"""Validated CSV import and export helpers for disorder weights."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

from .core import OptimizationResult, validate_weights


def import_weights_csv(path: str | Path) -> list[float]:
    """Read weights from a CSV with one numeric column and an optional header."""
    values: list[float] = []
    header_seen = False
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        for line_number, row in enumerate(csv.reader(stream), start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) != 1:
                raise ValueError(
                    f"{path}: line {line_number} must contain exactly one weight"
                )
            try:
                values.append(float(row[0].strip()))
            except ValueError as error:
                if values or header_seen:
                    raise ValueError(
                        f"{path}: invalid weight on line {line_number}"
                    ) from error
                # Permit a single, arbitrary column heading before the data.
                header_seen = True
                continue
    if not values:
        raise ValueError(f"{path}: no numeric weights found")
    return validate_weights(values).tolist()


def export_ordering_csv(
    path: str | Path, weights: Sequence[float] | OptimizationResult
) -> Path:
    """Write site order and weight values from a sequence or optimization result."""
    selected = weights.weights if isinstance(weights, OptimizationResult) else weights
    values = validate_weights(selected)
    destination = Path(path)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("site_i", "b_i"))
        writer.writerows(
            (site, f"{weight:.10f}")
            for site, weight in enumerate(values, start=1)
        )
    return destination
