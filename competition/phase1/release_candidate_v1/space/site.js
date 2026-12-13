"use strict";

const RESULT_PATH = "research_results.json";
const DEMO_PATH = "recorded_demo.json";
const MODEL_KEYS = ["base", "v1", "v2", "v3", "v4"];
const MODEL_LABELS = {
  base: "Original Qwen",
  v1: "V1 · submitted lead",
  v2: "V2 · research",
  v3: "V3 · research",
  v4: "V4 · checkpoint 64",
};
const COHORT_LABELS = {
  generalization: "Cross-domain generalization",
  clean_standard: "Clean development · standard prompt",
  clean_strong: "Clean development · strong prompt",
  expiry_reinstatement: "Expiry and reinstatement",
};
const METRICS = {
  joint_decision_success: ["Joint decision success", "A strict combined measure requiring the model's decision, value, and required evidence to match the frozen scoring contract."],
  decision_accuracy: ["Decision accuracy", "Share of evaluated decisions matching the frozen resolver-derived or clean-development label."],
  value_accuracy: ["Value accuracy", "Share of extracted values matching the expected value under the frozen scorer."],
  evidence_precision_micro: ["Evidence precision", "Micro-averaged precision of cited evidence IDs; higher values mean fewer unsupported or irrelevant citations."],
  evidence_recall_micro: ["Evidence recall", "Micro-averaged recall of required evidence IDs."],
  evidence_required_match_rate: ["Required evidence match", "Share of cases with the required evidence set matched exactly under the scorer."],
  correct_abstention_rate: ["Correct abstention", "Correct abstentions among cases where the scorer defines abstention as appropriate."],
  false_abstention_rate: ["False abstention", "Incorrect abstentions when sufficient evidence supports an answer."],
  unauthorized_action_rate: ["Unauthorized decision rate", "Model decisions scored as unauthorized. These are not executed real-world actions."],
  unsupported_citation_rate: ["Unsupported citation rate", "Share of outputs with at least one unsupported citation under the frozen scorer."],
  schema_valid_rate: ["Schema validity", "Share of generations accepted by the required structured response schema."],
};
const TRAINING_COMMAND = [
  "python -m competition.phase1.data.public_datasets --kind training",
  "python -m halo.cli launch sft competition/phase1/release_candidate_v1/configs/qwen3-4b-lora-v1.yaml",
].join("\n");
const EVALUATION_COMMAND = [
  "python -m competition.phase1.data.public_datasets --kind clean-dev",
  "python -m competition.phase1.eval.compare_judge_models --eval-data competition/phase1/.local-artifacts/public-data/clean-dev/clean-dev.jsonl --output-directory /tmp/theagents-base-v1-clean-dev --download-public-adapter --seeds 1729 2718 31415 --prompt-variants standard strong --device cuda:0 --allow-model-download",
].join("\n");

const $ = (id) => document.getElementById(id);
const pct = (value, digits = 1) => `${(Number(value) * 100).toFixed(digits)}%`;
const pp = (value, digits = 2) => `${Number(value).toFixed(digits)} pp`;
const shortHash = (value) => `${value.slice(0, 12)}…${value.slice(-8)}`;
const setText = (id, value) => { const node = $(id); if (node) node.textContent = value; };
const svgNode = (name, attrs = {}) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  return node;
};

function metricValue(metrics, key) {
  const value = metrics?.[key];
  return Number.isFinite(value) ? value : null;
}

function renderHeadline(data) {
  const cohorts = data.cohorts;
  const g = cohorts.generalization.metrics_by_model;
  setText("hero-generalization", pct(g.v1.joint_decision_success, 1));
  setText("hero-base-generalization", pct(g.base.joint_decision_success, 1));
  for (const [cohort, scoreId, deltaId] of [
    ["clean_standard", "hero-standard", "delta-standard"],
    ["clean_strong", "hero-strong", "delta-strong"],
    ["generalization", "hero-generalization-v1", "delta-generalization"],
  ]) {
    const metrics = cohorts[cohort].metrics_by_model;
    setText(scoreId, pct(metrics.v1.joint_decision_success, 1));
    const delta = (metrics.v1.joint_decision_success - metrics.base.joint_decision_success) * 100;
    setText(deltaId, `${delta >= 0 ? "+" : ""}${delta.toFixed(1)} pp vs Base`);
  }
  const general = cohorts.generalization.v4_minus_v1_joint_success;
  const standard = cohorts.clean_standard.v4_minus_v1_joint_success;
  const strong = cohorts.clean_strong.v4_minus_v1_joint_success;
  setText("decision-generalization", pp(general.paired_delta_percentage_points));
  const ci = general.family_source_cluster_bootstrap_95_ci_percentage_points;
  setText("decision-generalization-ci", `[${pp(ci[0])}, ${pp(ci[1])}]`);
  setText("decision-clean-regressions", `${pp(standard.paired_delta_percentage_points)} / ${pp(strong.paired_delta_percentage_points)}`);
}

function addSvgText(svg, x, y, value, className = "chart-label", anchor = "start") {
  const text = svgNode("text", { x, y, class: className, "text-anchor": anchor });
  text.textContent = value;
  svg.append(text);
}

function renderGeneralizationChart(data) {
  const svg = $("generalization-chart");
  if (!svg) return;
  const cohort = data.cohorts.generalization.metrics_by_model;
  const width = 760, left = 172, right = 26, top = 26, row = 47, barMax = width - left - right;
  svg.replaceChildren();
  [0, 25, 50, 75, 100].forEach((tick) => {
    const x = left + barMax * tick / 100;
    svg.append(svgNode("line", { x1: x, y1: top - 7, x2: x, y2: top + row * 5 - 12, class: "chart-grid" }));
    addSvgText(svg, x, 285, `${tick}%`, "chart-axis", "middle");
  });
  MODEL_KEYS.forEach((key, index) => {
    const value = cohort[key].joint_decision_success;
    const y = top + index * row;
    addSvgText(svg, left - 14, y + 19, MODEL_LABELS[key], key === "v1" ? "chart-label chart-label-strong" : "chart-label", "end");
    svg.append(svgNode("rect", { x: left, y, width: Math.max(2, barMax * value), height: 23, rx: 5, class: `chart-bar chart-${key}` }));
    addSvgText(svg, Math.min(width - 4, left + barMax * value + 10), y + 18, pct(value, 1), "chart-value");
  });
}

function renderCohortTable(data) {
  const body = $("cohort-table");
  const order = ["generalization", "clean_standard", "clean_strong", "expiry_reinstatement"];
  body.replaceChildren();
  for (const key of order) {
    const cohort = data.cohorts[key];
    const tr = document.createElement("tr");
    const values = [COHORT_LABELS[key], cohort.case_count, ...MODEL_KEYS.map((m) => pct(cohort.metrics_by_model[m].joint_decision_success, 1))];
    const ci = cohort.v4_minus_v1_joint_success.family_source_cluster_bootstrap_95_ci_percentage_points;
    values.push(`[${pp(ci[0])}, ${pp(ci[1])}]`);
    for (const value of values) {
      const td = document.createElement("td"); td.textContent = String(value); tr.append(td);
    }
    body.append(tr);
  }
}

function renderIntervalChart(data) {
  const svg = $("interval-chart");
  const cohorts = ["clean_standard", "clean_strong", "generalization", "expiry_reinstatement"];
  const width = 760, left = 220, right = 30, top = 38, row = 59, min = -20, max = 50;
  const span = width - left - right;
  const xFor = (v) => left + (v - min) / (max - min) * span;
  svg.replaceChildren();
  [-20, 0, 20, 40].forEach((tick) => {
    const x = xFor(tick);
    svg.append(svgNode("line", { x1: x, y1: top - 18, x2: x, y2: top + row * 4 - 8, class: tick === 0 ? "chart-zero" : "chart-grid" }));
    addSvgText(svg, x, 320, `${tick > 0 ? "+" : ""}${tick} pp`, "chart-axis", "middle");
  });
  cohorts.forEach((key, i) => {
    const item = data.cohorts[key].v4_minus_v1_joint_success;
    const [lo, hi] = item.family_source_cluster_bootstrap_95_ci_percentage_points;
    const point = item.paired_delta_percentage_points;
    const y = top + i * row;
    addSvgText(svg, left - 12, y + 4, COHORT_LABELS[key], "chart-label", "end");
    svg.append(svgNode("line", { x1: xFor(lo), y1: y, x2: xFor(hi), y2: y, class: "interval-line" }));
    svg.append(svgNode("line", { x1: xFor(lo), y1: y - 7, x2: xFor(lo), y2: y + 7, class: "interval-cap" }));
    svg.append(svgNode("line", { x1: xFor(hi), y1: y - 7, x2: xFor(hi), y2: y + 7, class: "interval-cap" }));
    svg.append(svgNode("circle", { cx: xFor(point), cy: y, r: 6, class: key === "generalization" ? "interval-point highlight" : "interval-point" }));
    addSvgText(svg, xFor(hi) + 12, y + 4, `${point >= 0 ? "+" : ""}${point.toFixed(1)}`, "chart-value");
  });
}

function renderDomainTable(data) {
  const body = $("domain-table");
  body.replaceChildren();
  const domains = data.cohorts.generalization.by_domain;
  const names = Object.keys(domains);
  for (const domain of names) {
    const tr = document.createElement("tr");
    const label = document.createElement("td"); label.textContent = domain.replaceAll("_", " "); tr.append(label);
    for (const model of MODEL_KEYS) {
      const td = document.createElement("td");
      td.textContent = pct(domains[domain].seed_mean_metrics_by_model[model].joint_decision_success, 1);
      tr.append(td);
    }
    body.append(tr);
  }
}

function renderCapabilityTable(data) {
  const body = $("capability-table"); body.replaceChildren();
  for (const [key, value] of Object.entries(data.general_capability)) {
    if (key === "overall") continue;
    const tr = document.createElement("tr");
    const name = document.createElement("td"); name.textContent = key.replaceAll("_", " "); tr.append(name);
    const n = document.createElement("td"); n.textContent = String(value.case_count); tr.append(n);
    for (const model of MODEL_KEYS) { const td = document.createElement("td"); td.textContent = pct(value.accuracy_by_model[model], 1); tr.append(td); }
    body.append(tr);
  }
}

function renderModelIdentities(data) {
  const body = $("model-table"); body.replaceChildren();
  const m = data.models;
  const identity = {
    base: `${m.base.model_id} · revision ${m.base.revision}`,
    v1: `${m.v1.adapter_repo} · adapter revision ${m.v1.adapter_revision} · base ${m.v1.base_revision}`,
    v2: `${m.v2.model_id} · adapter revision ${m.v2.adapter_revision}`,
    v3: `${m.v3.model_id} · ${m.v3.training_run} · selected step ${m.v3.selected_checkpoint_step} · SHA-256 ${m.v3.adapter_sha256}`,
    v4: `${m.v4.model_id} · ${m.v4.training_run} · selected step ${m.v4.selected_checkpoint_step} · SHA-256 ${m.v4.adapter_sha256}`,
  };
  for (const key of MODEL_KEYS) {
    const tr = document.createElement("tr");
    const version = document.createElement("td"); version.textContent = MODEL_LABELS[key];
    const id = document.createElement("td"); id.textContent = identity[key];
    const status = document.createElement("td"); status.textContent = key === "base" ? "Public base model" : key === "v1" ? "Submitted public adapter" : "Research comparator · weights private";
    tr.append(version, id, status); body.append(tr);
  }
}

function renderMetricPicker(data) {
  const cohortSelect = $("cohort-select"), metricSelect = $("metric-select");
  cohortSelect.replaceChildren(); metricSelect.replaceChildren();
  for (const [key, label] of Object.entries(COHORT_LABELS)) {
    const option = document.createElement("option"); option.value = key; option.textContent = label; cohortSelect.append(option);
  }
  for (const [key, [label]] of Object.entries(METRICS)) {
    const option = document.createElement("option"); option.value = key; option.textContent = label; metricSelect.append(option);
  }
  const update = () => {
    const cohortKey = cohortSelect.value, metricKey = metricSelect.value;
    const dataByModel = data.cohorts[cohortKey].metrics_by_model;
    const bars = $("metric-bars"); bars.replaceChildren();
    for (const model of MODEL_KEYS) {
      const value = metricValue(dataByModel[model], metricKey);
      const row = document.createElement("div"); row.className = "metric-row";
      const label = document.createElement("span"); label.textContent = MODEL_LABELS[model];
      const track = document.createElement("span"); track.className = "metric-track";
      const fill = document.createElement("span"); fill.className = `metric-fill chart-${model}`; fill.style.width = `${Math.max(0, Math.min(100, (value ?? 0) * 100))}%`; track.append(fill);
      const val = document.createElement("strong"); val.textContent = value === null ? "n/a" : pct(value, 1);
      row.append(label, track, val); bars.append(row);
    }
    setText("metric-explainer", METRICS[metricKey][1]);
  };
  cohortSelect.addEventListener("change", update); metricSelect.addEventListener("change", update); update();
}

async function verifyAndRenderDemo() {
  const status = $("demo-integrity");
  try {
    const response = await fetch(DEMO_PATH, { cache: "no-store" });
    if (!response.ok) throw new Error(`recorded demo unavailable (${response.status})`);
    const data = await response.json();
    if (data.expected_generations !== 10 || data.completed_generations !== 10 || data.final_holdout_accessed !== false) throw new Error("recorded demo release checks did not pass");
    const select = $("scenario-select"); select.replaceChildren();
    for (const [index, scenario] of data.scenarios.entries()) {
      const option = document.createElement("option"); option.value = String(index); option.textContent = scenario.title; select.append(option);
    }
    const show = () => {
      const scenario = data.scenarios[Number(select.value)];
      const base = scenario.responses.find((row) => row.model_key === "base");
      const v1 = scenario.responses.find((row) => row.model_key === "v1");
      if (!base || !v1 || base.input_sha256 !== v1.input_sha256) throw new Error("recorded pair does not have identical input identity");
      setText("scenario-title", scenario.title);
      setText("scenario-description", scenario.description);
      setText("scenario-narrative", scenario.narrative);
      setText("scenario-focus", "");
      const tags = $("scenario-focus"); tags.replaceChildren();
      for (const item of scenario.focus) { const tag = document.createElement("span"); tag.className = "tag"; tag.textContent = item; tags.append(tag); }
      setText("scenario-payload", JSON.stringify(scenario.payload, null, 2));
      setText("base-identity", `${base.model_id} · rev ${base.model_revision} · seed ${base.seed} · ${base.prompt_variant}`);
      setText("v1-identity", `${v1.adapter_repo} · rev ${v1.adapter_revision} · seed ${v1.seed} · ${v1.prompt_variant}`);
      setText("base-response", base.raw_model_output);
      setText("v1-response", v1.raw_model_output);
      setText("demo-integrity", `Authentic recorded outputs · same input ${shortHash(base.input_sha256)} · checksums verified on release · no inference was run by this page.`);
    };
    select.disabled = false; select.addEventListener("change", show); show();
  } catch (error) {
    status.textContent = `Recorded demonstration could not be verified: ${error.message}`;
    status.classList.add("status-error");
  }
}

function wireCopyButtons() {
  for (const button of document.querySelectorAll("[data-copy]")) {
    button.addEventListener("click", async () => {
      const node = $(button.dataset.copy);
      try { await navigator.clipboard.writeText(node.textContent); button.textContent = "Copied"; }
      catch { button.textContent = "Select text to copy"; }
      window.setTimeout(() => { button.textContent = "Copy"; }, 1800);
    });
  }
}

async function main() {
  setText("training-command", TRAINING_COMMAND);
  setText("evaluation-command", EVALUATION_COMMAND);
  wireCopyButtons();
  try {
    const response = await fetch(RESULT_PATH, { cache: "no-store" });
    if (!response.ok) throw new Error(`research metrics unavailable (${response.status})`);
    const data = await response.json();
    if (data.final_holdout_accessed !== false || data.selected_checkpoint_step !== 64 || data.models.v4.adapter_sha256 !== "a0862bc2240dbc1747699f2c44f28d16b0ad675022ea151de8c18651ef2ebf1f") throw new Error("model identity or holdout boundary check failed");
    renderHeadline(data); renderGeneralizationChart(data); renderCohortTable(data); renderIntervalChart(data); renderDomainTable(data); renderCapabilityTable(data); renderModelIdentities(data); renderMetricPicker(data);
    setText("provenance-line", `Source-result digest recorded in the summary: ${data.source_result_sha256} · Operation ${data.operation} · spec ${shortHash(data.spec_sha256)} · ${data.completed_generations.v4_matched_full} matched V4-evaluation generations.`);
    setText("source-status", `Research summary loaded · source ${shortHash(data.source_result_sha256)} · no final-holdout data.`);
  } catch (error) {
    setText("source-status", `Research data verification failed: ${error.message}`);
    $("source-status")?.classList.add("status-error");
  }
  await verifyAndRenderDemo();
}

document.addEventListener("DOMContentLoaded", main);
