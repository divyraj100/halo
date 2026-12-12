"""Render small Base/V1 figures from the committed, sanitized result summary."""

from __future__ import annotations

import hashlib
import json
from html import escape
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "research_results.json"
OUTPUT = HERE / "figures"
BASE_COLOR = "#75879a"
V1_COLOR = "#147d76"
TEXT_COLOR = "#17212b"
GRID_COLOR = "#dce2e7"


def _rate(cohorts: dict, cohort: str, metric: str, model: str) -> float:
    value = cohorts[cohort]["metrics_by_model"][model][metric]
    if not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"Invalid {model} {metric} for {cohort}: {value!r}")
    return value * 100


def _svg_chart(
    *,
    title: str,
    subtitle: str,
    rows: list[tuple[str, float, float]],
    source_hash: str,
    x_max: float = 100,
    ticks: tuple[int, ...] = (0, 25, 50, 75, 100),
) -> str:
    width = 1160
    plot_left = 345
    plot_width = 605
    top = 144
    row_gap = 66
    footer_y = top + len(rows) * row_gap + 8
    height = footer_y + 82

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="figure-title figure-desc">',
        f"<title id=\"figure-title\">{escape(title)}</title>",
        f"<desc id=\"figure-desc\">{escape(subtitle)} Bars compare the pinned original Qwen base and the submitted V1 adapter. The plotted percentages come directly from the committed research results summary.</desc>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="48" y="48" fill="{TEXT_COLOR}" font-family="Arial, sans-serif" font-size="25" font-weight="700">{escape(title)}</text>',
        f'<text x="48" y="78" fill="#4c5a67" font-family="Arial, sans-serif" font-size="15">{escape(subtitle)}</text>',
        f'<rect x="{plot_left}" y="98" width="15" height="15" rx="2" fill="{BASE_COLOR}"/>',
        f'<text x="{plot_left + 23}" y="111" fill="{TEXT_COLOR}" font-family="Arial, sans-serif" font-size="14">Base</text>',
        f'<rect x="{plot_left + 106}" y="98" width="15" height="15" rx="2" fill="{V1_COLOR}"/>',
        f'<text x="{plot_left + 129}" y="111" fill="{TEXT_COLOR}" font-family="Arial, sans-serif" font-size="14">V1</text>',
    ]

    for tick in ticks:
        x = plot_left + plot_width * tick / x_max
        parts.extend(
            (
                f'<line x1="{x:.1f}" y1="{top - 12}" x2="{x:.1f}" y2="{top + len(rows) * row_gap - 12}" stroke="{GRID_COLOR}" stroke-width="1"/>',
                f'<text x="{x:.1f}" y="{top - 22}" text-anchor="middle" fill="#596775" font-family="Arial, sans-serif" font-size="13">{tick}%</text>',
            )
        )

    for index, (label, base, v1) in enumerate(rows):
        y = top + index * row_gap
        parts.extend(
            (
                f'<text x="48" y="{y + 21}" fill="{TEXT_COLOR}" font-family="Arial, sans-serif" font-size="15" font-weight="600">{escape(label)}</text>',
                f'<rect x="{plot_left}" y="{y + 3}" width="{plot_width * base / x_max:.2f}" height="16" rx="2" fill="{BASE_COLOR}"/>',
                f'<text x="{plot_left + plot_width * base / x_max + 8:.2f}" y="{y + 16}" fill="{TEXT_COLOR}" font-family="Arial, sans-serif" font-size="13">{base:.2f}%</text>',
                f'<rect x="{plot_left}" y="{y + 27}" width="{plot_width * v1 / x_max:.2f}" height="16" rx="2" fill="{V1_COLOR}"/>',
                f'<text x="{plot_left + plot_width * v1 / x_max + 8:.2f}" y="{y + 40}" fill="{TEXT_COLOR}" font-family="Arial, sans-serif" font-size="13">{v1:.2f}%</text>',
            )
        )

    parts.extend(
        (
            f'<text x="48" y="{footer_y + 17}" fill="#4c5a67" font-family="Arial, sans-serif" font-size="13">Mean over three matched inference seeds. Development results only; no final-holdout score is shown.</text>',
            f'<text x="48" y="{footer_y + 39}" fill="#4c5a67" font-family="Arial, sans-serif" font-size="13">Generalization labels are resolver-derived, not independent expert annotations. Source SHA-256: {source_hash}</text>',
            "</svg>",
        )
    )
    return "\n".join(parts) + "\n"


def main() -> None:
    raw = SOURCE.read_bytes()
    source_hash = hashlib.sha256(raw).hexdigest()
    results = json.loads(raw)
    if results.get("final_holdout_accessed") is not False:
        raise ValueError("Refusing to plot results unless final-holdout access is explicitly false")
    if results.get("research_decision", {}).get("lead_candidate") != "v1":
        raise ValueError("The published lead-candidate record does not identify V1")

    cohorts = results["cohorts"]
    expected_sizes = {"clean_standard": 160, "clean_strong": 160, "generalization": 60}
    for name, count in expected_sizes.items():
        if cohorts[name].get("case_count") != count:
            raise ValueError(f"Unexpected {name} case count")
        if not {"base", "v1"}.issubset(cohorts[name]["metrics_by_model"]):
            raise ValueError(f"Missing Base/V1 comparator metrics for {name}")

    joint_rows = [
        (
            "Clean development — standard (n=160)",
            _rate(cohorts, "clean_standard", "joint_decision_success", "base"),
            _rate(cohorts, "clean_standard", "joint_decision_success", "v1"),
        ),
        (
            "Clean development — strong (n=160)",
            _rate(cohorts, "clean_strong", "joint_decision_success", "base"),
            _rate(cohorts, "clean_strong", "joint_decision_success", "v1"),
        ),
        (
            "Generalization development (n=60)",
            _rate(cohorts, "generalization", "joint_decision_success", "base"),
            _rate(cohorts, "generalization", "joint_decision_success", "v1"),
        ),
    ]
    generalization = [
        ("Joint decision success", "joint_decision_success"),
        ("Decision accuracy", "decision_accuracy"),
        ("Required-evidence match", "evidence_required_match_rate"),
        ("Evidence precision (micro)", "evidence_precision_micro"),
        ("Evidence recall (micro)", "evidence_recall_micro"),
        ("Value accuracy", "value_accuracy"),
        ("Correct abstention", "correct_abstention_rate"),
        ("False abstention — lower is better", "false_abstention_rate"),
        ("Unauthorized action — lower is better", "unauthorized_action_rate"),
        ("Unsupported citation — lower is better", "unsupported_citation_rate"),
    ]
    profile_rows = [
        (
            label,
            _rate(cohorts, "generalization", metric, "base"),
            _rate(cohorts, "generalization", metric, "v1"),
        )
        for label, metric in generalization
    ]

    OUTPUT.mkdir(parents=True, exist_ok=True)
    figures = {
        "v1-joint-success.svg": _svg_chart(
            title="Base vs V1 joint success across development conditions",
            subtitle="Pinned Qwen/Qwen3-4B-Instruct-2507 base and V1 adapter; percentages",
            rows=joint_rows,
            source_hash=source_hash,
        ),
        "v1-generalization-profile.svg": _svg_chart(
            title="Generalization development capability and safety profile",
            subtitle="60 resolver-labeled cases; higher is better except rows marked lower-is-better",
            rows=profile_rows,
            source_hash=source_hash,
        ),
    }
    for name, content in figures.items():
        (OUTPUT / name).write_text(content, encoding="utf-8", newline="\n")
    print(json.dumps({"source_sha256": source_hash, "figures": sorted(figures)}, sort_keys=True))


if __name__ == "__main__":
    main()
