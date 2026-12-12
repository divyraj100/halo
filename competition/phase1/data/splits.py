"""Deterministic grouped split assignment and leakage checks."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence

from .scenario import Scenario


DEFAULT_RATIOS = {"train": 0.70, "dev": 0.15, "test": 0.15}


def validate_group_isolation(scenarios: Sequence[Scenario]) -> None:
    """Raise ValueError if a family or declared source crosses split boundaries."""
    for field in ("family_id", "source_group"):
        assignments: dict[str, set[str]] = defaultdict(set)
        for scenario in scenarios:
            group = getattr(scenario, field)
            if group:
                assignments[group].add(scenario.split)
        leakage = {
            group: sorted(splits)
            for group, splits in assignments.items()
            if len(splits) > 1
        }
        if leakage:
            raise ValueError(f"{field} leakage across splits: {leakage}")


def assign_group_splits(
    scenarios: Sequence[Scenario],
    ratios: Mapping[str, float] = DEFAULT_RATIOS,
    seed: int = 17,
) -> dict[str, str]:
    """Assign connected family/source groups deterministically without splitting them."""
    if set(ratios) != {"train", "dev", "test"}:
        raise ValueError("ratios must define train, dev, and test")
    if any(value <= 0 or not math.isfinite(value) for value in ratios.values()):
        raise ValueError("split ratios must be finite and positive")
    total_ratio = sum(ratios.values())
    if not math.isclose(total_ratio, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("split ratios must sum to 1")
    if len({scenario.scenario_id for scenario in scenarios}) != len(scenarios):
        raise ValueError("scenario_id values must be unique")
    if not scenarios:
        return {}

    parents = list(range(len(scenarios)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    first_for_group: dict[tuple[str, str], int] = {}
    for index, scenario in enumerate(scenarios):
        keys = [("family", scenario.family_id)]
        if scenario.source_group:
            keys.append(("source", scenario.source_group))
        for key in keys:
            if key in first_for_group:
                union(index, first_for_group[key])
            else:
                first_for_group[key] = index

    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(scenarios)):
        components[find(index)].append(index)
    groups = list(components.values())
    random.Random(seed).shuffle(groups)

    target_counts = {
        split: len(scenarios) * ratio for split, ratio in ratios.items()
    }
    assigned_counts = {split: 0 for split in ratios}
    assignments: dict[str, str] = {}
    for group in groups:
        split = max(
            ratios,
            key=lambda name: (target_counts[name] - assigned_counts[name], name),
        )
        for index in group:
            assignments[scenarios[index].scenario_id] = split
        assigned_counts[split] += len(group)
    return assignments
