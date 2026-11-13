"""Shared result containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RunResult:
    """Result for one simulation trajectory."""

    seed: int
    config: dict[str, Any]
    history: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchResult:
    """Result bundle for multiple simulation trajectories."""

    results: list[RunResult]
    history: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
