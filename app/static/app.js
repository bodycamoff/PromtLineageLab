const $ = (id) => document.getElementById(id);

let selectedExperiment = null;
let selectedGraph = null;
let selectedNodeId = null;
let selectedNode = null;

let datasetsCache = [];
let templatesCache = null;
let pollTimer = null;
let manualEditorDirty = false;

function fmt(v, digits = 4) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  if (typeof v === "number") return v.toFixed(digits);
  return String(v);
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>'"]/g, (c) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    "'": "&#39;",
    '"': "&quot;",
  }[c]));
}

function textareaValue(s) {
  return escapeHtml(s ?? "");
}

function getValue(id, fallback = "") {
  const el = $(id);
  return el ? el.value : fallback;
}

function setValue(id, value) {
  const el = $(id);
  if (el) el.value = value ?? "";
}

function setDisabled(id, value) {
  const el = $(id);
  if (el) el.disabled = value;
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = await res.text();
    try {
      detail = JSON.parse(detail).detail || detail;
    } catch {}
    throw new Error(Array.isArray(detail) ? detail.map(e => e.msg).join(", ") : detail);
  }
  return await res.json();
}

function isManualPanelFocused() {
  const panel = $("manual-child-panel");
  return Boolean(panel && document.activeElement && panel.contains(document.activeElement));
}

function isManualEditorActive() {
  return manualEditorDirty || isManualPanelFocused();
}

function markManualDirty() {
  manualEditorDirty = true;
}

function clearManualDirty() {
  manualEditorDirty = false;
}

function bindManualEditorEvents() {
  const panel = $("manual-child-panel");
  if (!panel) return;

  panel.querySelectorAll("input, textarea, select").forEach((el) => {
    el.addEventListener("input", markManualDirty);
    el.addEventListener("change", markManualDirty);
  });

  const expertBtn = $("manual-fill-rucos");
  if (expertBtn) {
    expertBtn.onclick = () => {
      fillManualExpertRuCos();
      markManualDirty();
    };
  }

  const createBtn = $("manual-create-child");
  if (createBtn) {
    createBtn.onclick = createManualChild;
  }

  const resetBtn = $("manual-reset-from-node");
  if (resetBtn) {
    resetBtn.onclick = () => {
      if (selectedNode) {
        fillManualFromNode(selectedNode);
        clearManualDirty();
      }
    };
  }
}

async function refreshHealth(initial = false) {
  try {
    const h = await api("/api/health");

    if (initial && h.defaults?.model) {
      $("model").value = h.defaults.model;
      $("sync-neo4j").checked = Boolean(h.defaults.sync_neo4j && h.neo4j?.ok);
    }

    $("health").innerHTML = `
      <div>App: <span class="ok">OK</span></div>
      <div>Ollama: <span class="${h.ollama?.ok ? "ok" : "bad"}">${h.ollama?.ok ? "OK" : "FAIL"}</span></div>
      <div>Neo4j: <span class="${h.neo4j?.ok ? "ok" : "bad"}">${h.neo4j?.ok ? "OK" : "FAIL"}</span></div>
      <div class="muted">${escapeHtml(h.defaults?.ollama_base_url || "")}</div>
    `;
  } catch (err) {
    $("health").innerHTML = `<span class="bad">Health error: ${escapeHtml(err.message)}</span>`;
  }
}

function selectedDataset() {
  return datasetsCache.find(d => d.dataset_id === $("dataset-select").value);
}

function taskPrompt(task) {
  return { instruction: task.description, output_format: task.type === "structured"
    ? "Верни JSON без пояснений." : "Верни только ответ." };
}

async function loadTemplates() {
  templatesCache = await api("/api/prompt-templates");

  $("fill-weak").onclick = () => fillPrompt(templatesCache.weak);

  $("fill-expert").onclick = () => {
    if (selectedDataset()?.task) return fillPrompt(taskPrompt(selectedDataset().task));
    const task = $("task-type").value;
    const template = task === "argument_relation" ? templatesCache.expert_argument : task === "rte"
      ? templatesCache.expert_terra
      : task === "yes_no_qa"
        ? templatesCache.expert_yesno
        : templatesCache.expert_rucos;
    fillPrompt(template);
  };

  $("fill-rucos").onclick = () => {
    $("task-type").value = "extractive_qa";
    fillPrompt(templatesCache.expert_rucos);
  };

  $("fill-terra").onclick = () => {
    $("task-type").value = "rte";
    fillPrompt(templatesCache.expert_terra);
  };

  fillPrompt(templatesCache.weak);
}

function fillPrompt(p) {
  setValue("prompt-role", p?.role || "");
  setValue("prompt-instruction", p?.instruction || "");
  setValue("prompt-context", p?.context || "");
  setValue("prompt-constraints", p?.constraints || "");
  setValue("prompt-format", p?.output_format || "");
}

async function refreshDatasets() {
  datasetsCache = await api("/api/datasets");
  const select = $("dataset-select");

  if (!datasetsCache.length) {
    select.innerHTML = `<option value="">Нет датасетов</option>`;
  } else {
    const previous = select.value || new URLSearchParams(location.search).get("dataset");
    select.innerHTML = datasetsCache.map((d) => (
      `<option value="${escapeHtml(d.dataset_id)}">${escapeHtml(d.name)} · ${d.row_count} rows · ${escapeHtml(d.dataset_id)}</option>`
    )).join("");

    if (previous && datasetsCache.some((d) => d.dataset_id === previous)) {
      select.value = previous;
    }
  }

  updateDatasetInfo();
  select.onchange = updateDatasetInfo;
}

function updateDatasetInfo() {
  const id = $("dataset-select").value;
  const d = datasetsCache.find((x) => x.dataset_id === id);

  const download = $("export-dataset");
  download.hidden = !d;
  for (const field of ["train-size", "dev-size", "test-size", "random-seed", "task-type", "fill-terra", "fill-rucos"]) {
    setDisabled(field, Boolean(d?.task));
  }
  if (d?.task) {
    for (const split of ["train", "dev", "test"]) setValue(split + "-size", d.split_sizes[split]);
    setValue("random-seed", d.split_seed ?? 42);
    fillPrompt(taskPrompt(d.task));
    if (!d.split_sizes.train && $("optimizer").value.startsWith("dspy_")) setValue("optimizer", "none");
  }
  if (d) {
    download.href = "/api/datasets/" + encodeURIComponent(id) + "/export";
    download.download = id + ".json";
    if (d.detected_task_type) $("task-type").value = d.detected_task_type;
    const total = ["train", "dev", "test"].reduce((n, k) => n + Number($(k+"-size").value), 0);
    if (total > d.row_count) {
      const train = Math.floor(d.row_count / 2);
      const dev = Math.max(1, Math.floor(d.row_count / 4));
      setValue("train-size", train);
      setValue("dev-size", dev);
      setValue("test-size", d.row_count - train - dev);
    }
  }
  $("dataset-info").innerHTML = d
    ? `id: <code>${escapeHtml(d.dataset_id)}</code><br>` +
      `file: ${escapeHtml(d.filename)}<br>` +
      `task: ${escapeHtml(d.detected_task_type || "unknown")}<br>` +
      `columns: ${escapeHtml((d.columns || []).join(", "))}`
    : "";
  if (d?.task) {
    const tip = document.createElement("p");
    tip.textContent = "Схема 2.0 · " + d.task.metrics.primary + " · Разбиение закреплено в наборе данных.";
    $("dataset-info").append(tip);
  }
}

async function uploadDataset() {
  const file = $("dataset-file").files[0];
  if (!file) {
    alert("Выбери CSV/TSV/JSONL/JSON файл");
    return;
  }

  const data = new FormData();
  data.append("file", file);
  if ($("column-settings").open) {
    const mapping = Object.fromEntries(["passage", "question", "answer"].map(k => [k, $("map-" + k).value.trim()]));
    if (Object.values(mapping).some(Boolean)) data.append("mapping", JSON.stringify(mapping));
    if ($("upload-task").value) data.append("task_type", $("upload-task").value);
  }

  setDisabled("upload-dataset", true);

  try {
    const uploaded = await api("/api/datasets", { method: "POST", body: data });
    await refreshDatasets();
    $("dataset-select").value = uploaded.dataset_id;
    updateDatasetInfo();
  } catch (err) {
    alert("Ошибка загрузки датасета: " + err.message);
  } finally {
    setDisabled("upload-dataset", false);
  }
}

function labelsForTask(taskType) {
  if (taskType === "argument_relation") return ["support", "attack", "neutral"];
  if (taskType === "rte") return ["entailment", "not_entailment"];
  if (taskType === "yes_no_qa") return ["yes", "no"];
  return [];
}

function experimentPayload() {
  const taskType = $("task-type").value;

  return {
    dataset_id: $("dataset-select").value,
    model: getValue("model").trim(),
    optimizer: $("optimizer").value,
    task_type: taskType,
    labels: selectedDataset()?.task?.output.labels ?? labelsForTask(taskType),
    train_size: Number(getValue("train-size", 0)),
    dev_size: Number(getValue("dev-size", 0)),
    test_size: Number(getValue("test-size", 0)),
    random_seed: Number(getValue("random-seed", 42)),
    temperature: Number(getValue("temperature", 0)),
    max_tokens: Number(getValue("max-tokens", 96)),
    max_metric_calls: Number(getValue("max-metric-calls", 80)),
    sync_neo4j: $("sync-neo4j").checked,
    prompt: {
      role: getValue("prompt-role"),
      instruction: getValue("prompt-instruction"),
      context: getValue("prompt-context"),
      constraints: getValue("prompt-constraints"),
      output_format: getValue("prompt-format"),
      few_shot_examples: [],
    },
  };
}

async function runExperiment() {
  const payload = experimentPayload();

  if (!payload.dataset_id) {
    alert("Сначала загрузи и выбери датасет");
    return;
  }

  if (!payload.prompt.instruction.trim()) {
    alert("Instruction не должен быть пустым");
    return;
  }

  setDisabled("run-experiment", true);

  try {
    const res = await api("/api/experiments", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    selectedNodeId = null;
    selectedNode = null;
    clearManualDirty();

    await refreshExperiments();
    startPolling();
    setTimeout(() => openExperiment(res.experiment_id), 800);
  } catch (err) {
    alert("Ошибка запуска: " + err.message);
  } finally {
    setDisabled("run-experiment", false);
  }
}

async function refreshExperiments() {
  const rows = await api("/api/experiments");
  const table = $("experiments-table");

  table.innerHTML = `
    <thead>
      <tr>
        <th>status</th>
        <th>experiment</th>
        <th>optimizer</th>
        <th>dev исходная → лучшая</th>
        <th>test лучшей</th>
        <th>message</th>
        <th></th>
      </tr>
    </thead>
    <tbody>
      ${rows.map((r) => `
        <tr class="${selectedExperiment?.experiment_id === r.experiment_id ? "selected-row" : ""}">
          <td class="status-${escapeHtml(r.status)}">${escapeHtml(r.status)}</td>
          <td class="codeish">${escapeHtml(r.experiment_id)}<br><span class="muted">${escapeHtml(r.run_id)}</span></td>
          <td>${escapeHtml(r.optimizer)}</td>
          <td>${fmt(r.base_score_dev ?? r.base_accuracy_dev)} → ${fmt(r.optimized_score_dev ?? r.optimized_accuracy_dev)}</td>
          <td>${fmt(r.optimized_score_test ?? r.optimized_accuracy_test)}</td>
          <td>${escapeHtml(r.error || r.progress_message || "")}</td>
          <td><button type="button" onclick="openExperiment('${escapeHtml(r.experiment_id)}')">Открыть</button></td>
        </tr>
      `).join("")}
    </tbody>
  `;

  const hasRunning = rows.some((r) => r.status === "running" || r.status === "queued");
  if (hasRunning) startPolling();
  if (!hasRunning) stopPolling();
}

function startPolling() {
  if (pollTimer) return;

  pollTimer = setInterval(async () => {
    try {
      await refreshExperiments();

      if (selectedExperiment && !isManualEditorActive()) {
        await reloadSelectedExperiment({ keepSelectedNode: true, quiet: true });
      }
    } catch (err) {
      console.warn("Polling error:", err);
    }
  }, 2500);
}

function stopPolling() {
  if (!pollTimer) return;
  clearInterval(pollTimer);
  pollTimer = null;
}

async function openExperiment(experimentId, quiet = false) {
  try {
    const previousExperimentId = selectedExperiment?.experiment_id;
    selectedExperiment = await api(`/api/experiments/${experimentId}`);
    selectedGraph = await api(`/api/experiments/${experimentId}/graph`);

    if (previousExperimentId !== selectedExperiment.experiment_id) {
      selectedNodeId = null;
      selectedNode = null;
      clearManualDirty();
    }

    renderExperiment(selectedExperiment, selectedGraph);
  } catch (err) {
    if (!quiet) alert("Ошибка открытия эксперимента: " + err.message);
  }
}

window.openExperiment = openExperiment;

async function reloadSelectedExperiment({ keepSelectedNode = true, quiet = true } = {}) {
  if (!selectedExperiment?.experiment_id) return;

  const oldNodeId = keepSelectedNode ? selectedNodeId : null;

  selectedExperiment = await api(`/api/experiments/${selectedExperiment.experiment_id}`);
  selectedGraph = await api(`/api/experiments/${selectedExperiment.experiment_id}/graph`);

  selectedNodeId = oldNodeId;
  renderExperiment(selectedExperiment, selectedGraph);
}

function renderExperiment(exp, graph) {
  const r = exp.results || {};

  const metric = exp.config.primary_metric || (exp.config.task_type === "extractive_qa" ? "Token-F1" : "Accuracy");
  $("run-protocol").textContent = metric + " · " + exp.config.task_type + " · " +
    (exp.split_hash || "старый запуск") + " · Лучшая версия выбрана по dev. При равенстве оценок учитывается дополнительная метрика.";
  $("experiment-summary").innerHTML = [
    ["Status", exp.status],
    ["Исходная · dev", fmt(r.base_score_dev ?? r.base_accuracy_dev)],
    ["Исходная · test", fmt(r.base_score_test ?? exp.lineage_tree?.[0]?.metrics?.score_test)],
    ["Кандидат DSPy · dev", fmt(r.optimizer_score_dev)],
    ["Кандидат DSPy · test", fmt(r.optimizer_score_test)],
    ["Лучшая · dev", fmt(r.optimized_score_dev ?? r.optimized_accuracy_dev)],
    ["Лучшая · test", fmt(r.optimized_score_test ?? r.optimized_accuracy_test)],
    ["Изменение лучшей · dev", fmt(r.improvement_dev)],
    ["Изменение лучшей · test", fmt(r.improvement_test)],
    ["Лучшая версия", r.best_node_id || "—"],
    ["Время, с", fmt(r.optimization_time_sec, 2)],
  ].map(([k, v]) => `
    <div class="metric-card">
      <span class="muted">${escapeHtml(k)}</span>
      <strong>${escapeHtml(v)}</strong>
    </div>
  `).join("");

  renderGraph(graph, r.best_node_id);
  renderLineageTable(exp);
  renderErrorsForNode(selectedNode || getBestNode(exp));
  $("raw-json").textContent = JSON.stringify(exp, null, 2);
}

function renderLineageTable(exp) {
  const rows = exp.lineage_tree || [];

  $("lineage-table").innerHTML = `
    <thead>
      <tr>
        <th>gen</th>
        <th>node</th>
        <th>operator</th>
        <th>score dev/test</th>
        <th>reason</th>
      </tr>
    </thead>
    <tbody>
      ${rows.map((n) => `
        <tr onclick="selectNode('${escapeHtml(n.node_id)}')" class="${selectedNodeId === n.node_id ? "selected-row" : ""}">
          <td>${n.generation}</td>
          <td class="codeish">${escapeHtml(n.node_id)}<br><span class="muted">parent: ${escapeHtml(n.parent_id || "null")}</span></td>
          <td>${escapeHtml(n.mutation_operator)}</td>
          <td>${fmt(n.metrics?.score_dev ?? n.metrics?.accuracy_dev)} / ${fmt(n.metrics?.score_test ?? n.metrics?.accuracy_test)}</td>
          <td>${escapeHtml(n.mutation_reason)}</td>
        </tr>
      `).join("")}
    </tbody>
  `;
}

function getBestNode(exp = selectedExperiment) {
  if (!exp) return null;
  const bestId = exp.results?.best_node_id;
  return (exp.lineage_tree || []).find((n) => n.node_id === bestId) || (exp.lineage_tree || [])[0] || null;
}

function getNodeById(nodeId) {
  return selectedGraph?.nodes?.find((n) => n.id === nodeId) || null;
}

function renderErrorsForNode(node) {
  const rows = node?.details?.errors || [];

  $("errors-table").innerHTML = `
    <thead>
      <tr>
        <th>Выборка</th><th>Вход</th>
        <th>gold</th>
        <th>predicted</th>
        <th>parsed</th>
      </tr>
    </thead>
    <tbody>
      ${rows.map((s) => `
        <tr>
          <td>${escapeHtml(s.split || "—")}</td><td>${escapeHtml(selectedExperiment?.dataset?.task ? s.passage : s.question)}</td>
          <td>${escapeHtml(s.gold)}</td>
          <td>${escapeHtml(s.inference_error || s.predicted)}</td>
          <td>${escapeHtml(s.parsed_pred)}</td>
        </tr>
      `).join("")}
    </tbody>
  `;
}

function renderGraph(graph, bestNodeId) {
  const svg = $("lineage-graph");
  svg.innerHTML = "";

  const nodes = graph?.nodes || [];
  const edges = graph?.edges || [];

  if (!nodes.length) {
    svg.innerHTML = `<text x="30" y="40" fill="#94a3b8">Lineage пока пустой</text>`;
    $("node-details").innerHTML = "Выбери эксперимент и узел графа.";
    return;
  }

  if (selectedNodeId && !nodes.some((n) => n.id === selectedNodeId)) {
    selectedNodeId = null;
    selectedNode = null;
    clearManualDirty();
  }

  const gens = [...new Set(nodes.map((n) => n.generation))].sort((a, b) => a - b);
  const byGen = new Map(gens.map((g) => [g, nodes.filter((n) => n.generation === g)]));
  const pos = new Map();
  const width = 900;
  const height = 420;

  gens.forEach((generation, generationIndex) => {
    const group = byGen.get(generation) || [];
    const x = gens.length === 1
      ? width / 2
      : 90 + generationIndex * ((width - 180) / Math.max(1, gens.length - 1));

    group.forEach((node, nodeIndex) => {
      const y = group.length === 1
        ? height / 2
        : 70 + nodeIndex * ((height - 140) / Math.max(1, group.length - 1));

      pos.set(node.id, { x, y });
    });
  });

  for (const edge of edges) {
    const child = pos.get(edge.source);
    const parent = pos.get(edge.target);
    if (!child || !parent) continue;

    const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
    line.setAttribute("x1", parent.x + 38);
    line.setAttribute("y1", parent.y);
    line.setAttribute("x2", child.x - 38);
    line.setAttribute("y2", child.y);
    line.setAttribute("class", "edge");
    svg.appendChild(line);
  }

  for (const node of nodes) {
    const p = pos.get(node.id);
    if (!p) continue;

    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    const classes = ["node"];
    if (node.id === bestNodeId) classes.push("best");
    if (node.id === selectedNodeId) classes.push("selected");
    g.setAttribute("class", classes.join(" "));
    g.setAttribute("transform", `translate(${p.x},${p.y})`);
    g.style.cursor = "pointer";
    g.onclick = () => selectNode(node.id);

    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute("r", "38");

    const title1 = document.createElementNS("http://www.w3.org/2000/svg", "text");
    title1.setAttribute("text-anchor", "middle");
    title1.setAttribute("y", "-5");
    title1.textContent = `gen ${node.generation}`;

    const title2 = document.createElementNS("http://www.w3.org/2000/svg", "text");
    title2.setAttribute("text-anchor", "middle");
    title2.setAttribute("y", "13");
    title2.textContent = fmt(node.score_dev ?? node.accuracy_dev, 2);

    const tooltip = document.createElementNS("http://www.w3.org/2000/svg", "title");
    tooltip.textContent = `${node.id}\n${node.mutation_operator}\ndev=${fmt(node.score_dev ?? node.accuracy_dev)} test=${fmt(node.score_test ?? node.accuracy_test)}`;

    g.appendChild(tooltip);
    g.appendChild(circle);
    g.appendChild(title1);
    g.appendChild(title2);
    svg.appendChild(g);
  }

  if (!isManualEditorActive()) {
    const nodeToShow =
      nodes.find((n) => n.id === selectedNodeId) ||
      nodes.find((n) => n.id === bestNodeId) ||
      nodes[0];

    showNode(nodeToShow);
  }
}

function manualEditorHtml(node) {
  const c = node.details?.components || {};

  return `
    <div id="manual-child-panel" data-parent-node-id="${escapeHtml(node.id)}" class="manual-editor" style="margin-top:16px; border-top:1px solid rgba(148,163,184,.25); padding-top:12px;">
      <h4>Создать ручную дочернюю версию</h4>
      <p class="muted">
        Parent: <code>${escapeHtml(node.id)}</code>.
        Новый узел будет <code>manual_refinement</code>; dev/test будут пересчитаны, diff сохранится.
      </p>

      <label>Причина изменения</label>
      <textarea id="manual-reason" rows="2">Ручная правка промпта.</textarea>

      <label>Role</label>
      <textarea id="manual-role" rows="2">${textareaValue(c.role || "")}</textarea>

      <label>Instruction</label>
      <textarea id="manual-instruction" rows="4">${textareaValue(c.instruction || "")}</textarea>

      <label>Context</label>
      <textarea id="manual-context" rows="3">${textareaValue(c.context || "")}</textarea>

      <label>Constraints</label>
      <textarea id="manual-constraints" rows="5">${textareaValue(c.constraints || "")}</textarea>

      <label>Output format</label>
      <textarea id="manual-format" rows="2">${textareaValue(c.output_format || "")}</textarea>

      <div class="row end" style="margin-top:10px;">
        <button id="manual-reset-from-node" type="button">Сбросить к выбранному узлу</button>
        <button id="manual-fill-rucos" type="button">Вставить экспертный RuCoS prompt</button>
        <button id="manual-create-child" class="primary" type="button">Оценить и добавить в lineage</button>
      </div>
    </div>
  `;
}

function showNode(node) {
  if (!node) return;

  selectedNodeId = node.id;
  selectedNode = node;
  clearManualDirty();

  const details = node.details || {};
  const promptDiff = details.evaluation_summary?.prompt_diff || details.prompt_diff || "";

  $("node-details").innerHTML = `
    <h3>${escapeHtml(node.label)}</h3>
    <p class="codeish">${escapeHtml(node.id)}</p>
    <p><b>operator:</b> ${escapeHtml(node.mutation_operator || "")}</p>
    <p><b>parent:</b> ${escapeHtml(details.parent_id || "null")}</p>
    <p><b>reason:</b> ${escapeHtml(details.mutation_reason || "")}</p>

    <p><b>dev/test score:</b> ${fmt(node.score_dev ?? node.accuracy_dev)} / ${fmt(node.score_test ?? node.accuracy_test)}</p>
    ${selectedExperiment?.config.task_type === "structured" ?
    "<p><b>JSON Exact Match dev/test</b> " + fmt(node.score_dev) + " / " + fmt(node.score_test) + "</p>" :
    ["extractive_qa","text"].includes(selectedExperiment?.config.task_type) ? `
    <p><b>EM dev/test:</b> ${fmt(node.exact_match_dev)} / ${fmt(node.exact_match_test)}</p>
    <p><b>token-F1 dev/test:</b> ${fmt(node.token_f1_dev)} / ${fmt(node.token_f1_test)}</p>` : `
    <p><b>accuracy dev/test:</b> ${fmt(node.accuracy_dev)} / ${fmt(node.accuracy_test)}</p>
    <p><b>macro-F1 dev/test:</b> ${fmt(node.macro_f1_dev)} / ${fmt(node.macro_f1_test)}</p>`}

    <h4>Prompt</h4>
    <pre>${escapeHtml(node.prompt_text)}</pre>

    ${promptDiff ? `<h4>Prompt diff vs parent</h4><pre class="diff">${escapeHtml(promptDiff)}</pre>` : ""}

    <h4>Metrics</h4>
    <pre>${escapeHtml(JSON.stringify(details.metrics || {}, null, 2))}</pre>

    <h4>Execution feedback</h4>
    <pre>${escapeHtml(details.execution_feedback || "")}</pre>

    ${manualEditorHtml(node)}
  `;

  bindManualEditorEvents();
  renderErrorsForNode(node);
  renderLineageTable(selectedExperiment);
  renderGraphSelectionOnly();
}

function renderGraphSelectionOnly() {
  const svg = $("lineage-graph");
  svg.querySelectorAll("g.node").forEach((g) => {
    const title = g.querySelector("title")?.textContent || "";
    const nodeId = title.split("\n")[0];
    if (nodeId === selectedNodeId) g.classList.add("selected");
    else g.classList.remove("selected");
  });
}

window.selectNode = function(nodeId) {
  const node = getNodeById(nodeId);
  if (!node) return;
  showNode(node);
};

function fillManualFromNode(node) {
  const c = node?.details?.components || {};
  setValue("manual-role", c.role || "");
  setValue("manual-instruction", c.instruction || "");
  setValue("manual-context", c.context || "");
  setValue("manual-constraints", c.constraints || "");
  setValue("manual-format", c.output_format || "");
  setValue("manual-reason", "Ручная правка промпта.");
}

window.fillManualExpertRuCos = function() {
  setValue("manual-role", "Строгий решатель RuCoS / extractive QA.");
  setValue("manual-instruction", "Прочитай текст и запрос с @placeholder. Определи, какая сущность или короткий фрагмент из текста должен заменить @placeholder.");
  setValue("manual-context", "Это задача RuCoS: ответ должен быть найден в предоставленном passage. Если дан список кандидатов, выбирай ответ из него.");
  setValue("manual-constraints", "Используй только предоставленный текст. Не используй внешние знания. Верни только одну сущность или короткий фрагмент. Не возвращай всё предложение. Не возвращай @placeholder. Не добавляй объяснений. Учитывай грамматическую форму запроса.");
  setValue("manual-format", "Одна короткая строка: только ответ.");
  setValue("manual-reason", "Ручная экспертная правка: добавлены правила RuCoS, candidate entities, запрет объяснений и требование короткого answer span.");
};

window.createManualChild = async function() {
  const panel = $("manual-child-panel");
  const parentNodeId = panel?.dataset?.parentNodeId || selectedNode?.id || selectedNodeId;

  if (!selectedExperiment?.experiment_id) {
    alert("Сначала выбери эксперимент");
    return;
  }

  if (!parentNodeId) {
    alert("Сначала выбери узел lineage-графа");
    return;
  }

  const instruction = getValue("manual-instruction").trim();
  if (!instruction) {
    alert("Instruction не должен быть пустым");
    return;
  }

  const payload = {
    parent_node_id: parentNodeId,
    mutation_reason: getValue("manual-reason", "Ручная правка промпта."),
    sync_neo4j: $("sync-neo4j")?.checked ?? true,
    prompt: {
      role: getValue("manual-role"),
      instruction: getValue("manual-instruction"),
      context: getValue("manual-context"),
      constraints: getValue("manual-constraints"),
      output_format: getValue("manual-format"),
      few_shot_examples: selectedNode?.details?.components?.few_shot_examples ?? [],
    },
  };

  const btn = $("manual-create-child");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Оцениваю...";
  }

  try {
    const res = await api(`/api/experiments/${selectedExperiment.experiment_id}/manual-child`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    clearManualDirty();
    await refreshExperiments();

    const newNodeId = res.node_id || res.child_node_id || null;
    selectedNodeId = newNodeId || parentNodeId;

    await reloadSelectedExperiment({ keepSelectedNode: true, quiet: true });

    if (newNodeId) {
      setTimeout(() => selectNode(newNodeId), 100);
    }
  } catch (err) {
    alert("Ошибка создания ручной версии: " + err.message);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Оценить и добавить в lineage";
    }
  }
};

async function init() {
  $("upload-dataset").onclick = uploadDataset;
  $("run-experiment").onclick = runExperiment;
  $("refresh-experiments").onclick = refreshExperiments;

  await refreshHealth(true);
  await loadTemplates();
  await refreshDatasets();
  await refreshExperiments();

  setInterval(refreshHealth, 15000);
}

init().catch((err) => alert("Init error: " + err.message));
