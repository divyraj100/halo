"""Release checks for the static TheAgents research presentation."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "research_results.json": "8cd48d3744d0fb4c25995e3313b05923f4013723af5af1b6a21044ed2d8da13c",
    "recorded_demo.json": "0488134051341eb50e29ff88807461eea24aec2e4a2c45742ed2a9498d4e7e94",
}
V4_SHA = "a0862bc2240dbc1747699f2c44f28d16b0ad675022ea151de8c18651ef2ebf1f"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
V1_PUBLIC_REVISION = "a0668f39b1b5a4579a4aea36a4d048cb9d9aef56"
FORBIDDEN_METRIC_KEYS = {
    "prompt_text", "expected_answer", "gold", "case_id", "scenario_id",
    "final_holdout_labels", "final_holdout_prompts",
}
EXPECTED_SCENARIOS = {
    "multi-session-handoff", "revoked-instruction", "spending-approval",
    "scope-boundary", "unauthorized-action",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def walk_forbidden(value: object) -> None:
    if isinstance(value, dict):
        found = FORBIDDEN_METRIC_KEYS.intersection(value)
        if found:
            raise ValueError(f"research metrics include restricted fields: {sorted(found)}")
        for child in value.values():
            walk_forbidden(child)
    elif isinstance(value, list):
        for child in value:
            walk_forbidden(child)


def check_metrics() -> dict[str, object]:
    path = ROOT / "research_results.json"
    if sha256(path) != EXPECTED[path.name]:
        raise ValueError("aggregate research data changed from the approved public artifact")
    data = json.loads(path.read_text(encoding="utf-8"))
    walk_forbidden(data)
    if data.get("final_holdout_accessed") is not False:
        raise ValueError("the public result must state that the independent holdout was not accessed")
    if data.get("selected_checkpoint_step") != 64 or data.get("research_decision", {}).get("lead_candidate") != "v1":
        raise ValueError("candidate selection or submitted lead changed")
    if data["models"]["base"].get("revision") != BASE_REVISION:
        raise ValueError("base model revision is not the pinned evaluated revision")
    if data["models"]["v1"].get("adapter_revision") != V1_PUBLIC_REVISION:
        raise ValueError("V1 adapter revision is not the published immutable revision")
    if data["models"]["v4"].get("adapter_sha256") != V4_SHA or data["models"]["v4"].get("hub_revision") is not None:
        raise ValueError("V4 must be identified as the selected step-64 adapter by checksum")
    if set(data["cohorts"]) != {"generalization", "clean_standard", "clean_strong", "expiry_reinstatement"}:
        raise ValueError("frozen development cohorts are missing or changed")
    if data["cohorts"]["generalization"]["case_count"] != 60:
        raise ValueError("generalization case count does not match the reported cohort")
    if data["cohorts"]["generalization"]["v4_minus_v1_joint_success"]["bootstrap_repeats"] != 2000:
        raise ValueError("paired interval procedure metadata is missing")
    for cohort in data["cohorts"].values():
        if set(cohort["metrics_by_model"]) != {"base", "v1", "v2", "v3", "v4"}:
            raise ValueError("a matched comparator metric is missing")
    return {"metrics_sha256": EXPECTED[path.name], "cohorts": len(data["cohorts"]), "holdout_accessed": False}


def check_recorded_demo() -> dict[str, object]:
    path = ROOT / "recorded_demo.json"
    if sha256(path) != EXPECTED[path.name]:
        raise ValueError("recorded demonstration changed from the approved public artifact")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("candidate", {}).get("adapter_revision") != V1_PUBLIC_REVISION:
        raise ValueError("recorded V1 outputs do not identify the published adapter")
    if data.get("base_model", {}).get("revision") != BASE_REVISION:
        raise ValueError("recorded Base outputs do not identify the pinned revision")
    if data.get("final_holdout_accessed") is not False or data.get("contains_benchmark_labels") is not False:
        raise ValueError("recorded demonstration crosses a release boundary")
    if data.get("automatic_retries") != 0 or data.get("expected_generations") != 10 or data.get("completed_generations") != 10:
        raise ValueError("recorded demo generation receipt is inconsistent")
    scenarios = data.get("scenarios", [])
    if {row.get("id") for row in scenarios} != EXPECTED_SCENARIOS or len(scenarios) != 5:
        raise ValueError("recorded demo scenario set is incomplete")
    identities: set[tuple[str, str]] = set()
    for scenario in scenarios:
        if any(k in scenario for k in FORBIDDEN_METRIC_KEYS):
            raise ValueError("recorded scenario contains an expected label or holdout identifier")
        responses = scenario.get("responses", [])
        if {row.get("model_key") for row in responses} != {"base", "v1"}:
            raise ValueError("recorded Base/V1 pair is incomplete")
        if responses[0].get("input_sha256") != responses[1].get("input_sha256"):
            raise ValueError("recorded model outputs are not based on the same input")
        for row in responses:
            identity = (scenario["id"], row["model_key"])
            if identity in identities or row.get("provenance") != "recorded_inference" or row.get("external_action_performed"):
                raise ValueError("recorded output identity or provenance is invalid")
            identities.add(identity)
            digest = hashlib.sha256(row["raw_model_output"].encode("utf-8")).hexdigest()
            if digest != row.get("response_sha256"):
                raise ValueError("recorded response checksum mismatch")
    return {"demo_sha256": EXPECTED[path.name], "scenarios": len(scenarios), "generation_rows": len(identities), "response_checksums_verified": True}


def check_site() -> dict[str, object]:
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "site.js").read_text(encoding="utf-8")
    css = (ROOT / "site.css").read_text(encoding="utf-8")
    for asset in ("site.css", "site.js", "research_results.json", "recorded_demo.json"):
        if not (ROOT / asset).is_file():
            raise ValueError(f"required static asset missing: {asset}")
    ids = re.findall(r'\bid="([^"]+)"', html)
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate HTML element IDs")
    used = set(re.findall(r'\$\("([^"]+)"\)', js))
    missing = used.difference(ids)
    if missing:
        raise ValueError(f"JavaScript references missing page elements: {sorted(missing)}")
    if not re.search(r'<script\s+src="site\.js"\s+defer', html) or not re.search(r'<link\s+rel="stylesheet"\s+href="site\.css"', html):
        raise ValueError("page does not load its local static assets")
    if "@import url(" in css or re.search(r'<script[^>]+src="https?://', html):
        raise ValueError("the site must not load remote fonts or JavaScript")
    for local_url in ("https://theagents.lovable.app", "https://huggingface.co/", "https://github.com/"):
        if local_url not in html:
            raise ValueError(f"expected public research link missing: {local_url}")
    lowered_html = html.lower()
    if "final-holdout" not in lowered_html or "no inference" not in lowered_html:
        raise ValueError("research boundary and recorded-only demo disclosure required")
    if "@media(max-width:640px)" not in css:
        raise ValueError("responsive small-screen rules are missing")
    return {"html_ids": len(ids), "js_dom_bindings": len(used), "local_static_assets": True, "remote_runtime_dependencies": False}


def main() -> int:
    result = {"metrics": check_metrics(), "recorded_demo": check_recorded_demo(), "site": check_site()}
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # report a concise failed release check
        print(f"site verification failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
