"""Plain CSV I/O for figure data (no pandas dependency).

Every experiment writes the numbers behind its figures as CSV so that figures
can be redrawn by a separate `plot.py` without rerunning the simulations.
Tables are column dictionaries: `{column name: 1D array or list}`.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


def write_table(path: str | Path, columns: Mapping[str, Sequence], *, float_format: str = "{:.10g}") -> Path:
    """Write equal-length columns to a CSV file with a header row."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(columns)
    arrays = [list(columns[name]) for name in names]
    lengths = {len(a) for a in arrays}
    if len(lengths) > 1:
        raise ValueError(f"columns have different lengths: {dict(zip(names, map(len, arrays)))}")

    def fmt(value):
        if isinstance(value, (float, np.floating)):
            return "" if np.isnan(value) else float_format.format(float(value))
        if isinstance(value, (np.integer,)):
            return int(value)
        return value

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(names)
        for row in zip(*arrays):
            writer.writerow([fmt(v) for v in row])
    return path


def read_table(path: str | Path) -> dict[str, np.ndarray]:
    """Read a CSV written by `write_table`.

    Columns that parse as numbers become float arrays (empty cells are NaN);
    other columns stay as string arrays.
    """

    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        names = next(reader)
        rows = list(reader)
    table: dict[str, np.ndarray] = {}
    for index, name in enumerate(names):
        raw = [row[index] for row in rows]
        try:
            table[name] = np.array([float(v) if v != "" else np.nan for v in raw])
        except ValueError:
            table[name] = np.array(raw, dtype=object)
    return table


def select(table: Mapping[str, np.ndarray], **conditions) -> dict[str, np.ndarray]:
    """Rows of `table` whose columns equal the given values."""

    mask = np.ones(len(next(iter(table.values()))), dtype=bool)
    for column, value in conditions.items():
        mask &= table[column] == value
    return {name: values[mask] for name, values in table.items()}


def unique_in_order(values: Sequence) -> list:
    seen: list = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen
