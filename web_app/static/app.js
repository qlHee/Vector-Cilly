const editor = document.querySelector("#codeEditor");
const queryEditor = document.querySelector("#queryEditor");
const statusEl = document.querySelector("#status");
const runBtn = document.querySelector("#runBtn");
const clearQueryBtn = document.querySelector("#clearQueryBtn");
const batchBtn = document.querySelector("#batchBtn");
const fileInput = document.querySelector("#fileInput");
const exampleSelect = document.querySelector("#exampleSelect");
const currentExample = document.querySelector("#currentExample");
const stdoutBox = document.querySelector("#stdoutBox");
const tokensBox = document.querySelector("#tokensBox");
const astBox = document.querySelector("#astBox");
const irBox = document.querySelector("#irBox");
const backendSelect = document.querySelector("#backendSelect");
const optStat = document.querySelector("#optStat");
const runState = document.querySelector("#runState");
const queryCount = document.querySelector("#queryCount");
const printCount = document.querySelector("#printCount");
const queryResults = document.querySelector("#queryResults");
const batchSummary = document.querySelector("#batchSummary");
const plotGrid = document.querySelector("#plotGrid");

const snippets = {
  matrix: {
    code: `A = [1, 2; 3, 4]\nB = [5, 6; 7, 8]\n`,
    query: `A * B\ninverse(A)\ndet(A)\n`,
  },
  autodiff: {
    code: `x = variable(3)\ny = x * x + sin(x)\n`,
    query: `value(y)\ngrad(y, x)\n`,
  },
  tensor: {
    code: `T = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]\n`,
    query: `shape(T)\nsum(T)\npermute(T, [2, 1, 0])\n`,
  },
  plot: {
    code: `x = 1:8\ny = x .^ 2\nplot(x, y, "final_task/output/web_plot.svg")\nimshow([1, 2; 3, 4], "final_task/output/web_heatmap.svg")\n`,
    query: `y\n`,
  },
};

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle("error", isError);
}

function activateTab(name) {
  document.querySelectorAll(".tabs button").forEach((button) => {
    button.classList.toggle("active", button.dataset.tab === name);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${name}`);
  });
}

async function postJson(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`);
  }
  return response.json();
}

function renderArtifacts(artifacts) {
  plotGrid.innerHTML = "";
  if (!artifacts || artifacts.length === 0) {
    plotGrid.innerHTML = `<div class="empty">还没有生成 SVG 图像。</div>`;
    return;
  }
  const sorted = [...artifacts].sort((a, b) => b.mtime - a.mtime);
  sorted.forEach((artifact) => {
    const card = document.createElement("article");
    card.className = "plot-card";
    const imgUrl = `${artifact.url}?t=${encodeURIComponent(artifact.mtime)}`;
    card.innerHTML = `<header>${artifact.name}</header><img src="${imgUrl}" alt="${artifact.name}" />`;
    plotGrid.appendChild(card);
  });
}

function renderQueryResults(items) {
  if (!items || items.length === 0) {
    queryResults.className = "query-results empty";
    queryResults.textContent = "没有填写求值表达式。";
    return;
  }
  queryResults.className = "query-results";
  queryResults.innerHTML = "";
  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "query-result-row";
    const expression = document.createElement("code");
    expression.textContent = item.expression;
    const value = document.createElement("strong");
    value.textContent = item.value ?? "null";
    row.appendChild(expression);
    row.appendChild(value);
    queryResults.appendChild(row);
  });
}

async function runCode() {
  setStatus("Running");
  runBtn.disabled = true;
  try {
    const data = await postJson("/api/run", {
      source: editor.value,
      queries: queryEditor.value,
      backend: backendSelect.value,
    });
    runState.textContent = data.ok ? "成功" : "失败";
    queryCount.textContent = String(data.queries?.length || 0);
    printCount.textContent = String((data.stdout || "").split(/\r?\n/).filter((line) => line.trim()).length);
    if (data.optimizer) {
      optStat.textContent = `${data.optimizer.constant_folds} / ${data.optimizer.dead_statements_removed}`;
    } else {
      optStat.textContent = "0 / 0";
    }
    renderQueryResults(data.queries);
    stdoutBox.textContent = data.ok
      ? data.stdout || "(程序没有 print 输出)"
      : `${data.stdout || ""}\n${data.error}\n\n${data.traceback || ""}`.trim();
    tokensBox.textContent = data.tokens?.join("\n") || "";
    astBox.textContent = data.ast || "";
    irBox.textContent = data.ir || "";
    renderArtifacts(data.artifacts);
    activateTab(data.ok ? "output" : "output");
    setStatus(data.ok ? "Done" : "Error", !data.ok);
  } catch (error) {
    runState.textContent = "请求失败";
    queryCount.textContent = "0";
    printCount.textContent = "0";
    stdoutBox.textContent = error.message;
    setStatus("Error", true);
  } finally {
    runBtn.disabled = false;
  }
}

function readFiles(files) {
  return Promise.all(
    [...files].map(
      (file) =>
        new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve({ name: file.name, content: reader.result });
          reader.onerror = () => reject(reader.error);
          reader.readAsText(file, "utf-8");
        }),
    ),
  );
}

async function runBatch() {
  if (!fileInput.files.length) {
    batchSummary.innerHTML = `<div class="empty">请先选择至少一个文件。</div>`;
    activateTab("batch");
    return;
  }
  setStatus("Batch");
  batchBtn.disabled = true;
  try {
    const files = await readFiles(fileInput.files);
    const data = await postJson("/api/batch", { files });
    batchSummary.innerHTML = "";
    data.results.forEach((result) => {
      const item = document.createElement("article");
      item.className = `batch-item ${result.ok ? "ok" : "fail"}`;
      const output = result.ok
        ? `${result.stdout || "(no print output)"}${result.result ? `\n=> ${result.result}` : ""}`
        : `${result.stdout || ""}\n${result.error}\n\n${result.traceback || ""}`.trim();
      item.innerHTML = `<header><strong>${result.name}</strong><span>${result.ok ? "OK" : "ERROR"}</span></header><pre></pre>`;
      item.querySelector("pre").textContent = output;
      batchSummary.appendChild(item);
    });
    renderArtifacts(data.artifacts);
    activateTab("batch");
    setStatus("Done");
  } catch (error) {
    batchSummary.innerHTML = `<div class="empty">${error.message}</div>`;
    activateTab("batch");
    setStatus("Error", true);
  } finally {
    batchBtn.disabled = false;
  }
}

async function loadExamples() {
  const response = await fetch("/api/examples");
  const data = await response.json();
  data.examples.forEach((example, index) => {
    const option = document.createElement("option");
    option.value = String(index);
    option.textContent = example.name;
    exampleSelect.appendChild(option);
  });
  window.vectorCillyExamples = data.examples;
  const preferred = data.examples.find((item) => item.name === "manual_query_demo.vcilly") || data.examples[0];
  if (preferred) {
    editor.value = preferred.content;
    queryEditor.value = defaultQueriesFor(preferred.name);
    currentExample.textContent = preferred.name;
    exampleSelect.value = String(data.examples.indexOf(preferred));
  }
}

document.querySelectorAll(".tabs button").forEach((button) => {
  button.addEventListener("click", () => activateTab(button.dataset.tab));
});

document.querySelectorAll("[data-snippet]").forEach((button) => {
  button.addEventListener("click", () => {
    const snippet = snippets[button.dataset.snippet];
    const start = editor.selectionStart;
    const end = editor.selectionEnd;
    editor.value = `${editor.value.slice(0, start)}${snippet.code}${editor.value.slice(end)}`;
    queryEditor.value = `${queryEditor.value}${queryEditor.value.trim() ? "\n" : ""}${snippet.query}`;
    editor.focus();
    editor.selectionStart = editor.selectionEnd = start + snippet.code.length;
    currentExample.textContent = "自定义输入";
  });
});

exampleSelect.addEventListener("change", () => {
  const examples = window.vectorCillyExamples || [];
  const example = examples[Number(exampleSelect.value)];
  if (!example) return;
  editor.value = example.content;
  queryEditor.value = defaultQueriesFor(example.name);
  currentExample.textContent = example.name;
});

runBtn.addEventListener("click", runCode);
batchBtn.addEventListener("click", runBatch);
clearQueryBtn.addEventListener("click", () => {
  queryEditor.value = "";
  queryEditor.focus();
});

editor.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    runCode();
  }
});

queryEditor.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    runCode();
  }
});

function defaultQueriesFor(name) {
  if (name === "manual_query_demo.vcilly") {
    return "value(y)\ngrad(y, x)\nA * B\ninverse(A)";
  }
  if (name === "autodiff.vcilly") {
    return "value(y)\ngrad(y, x)";
  }
  if (name === "numpy_style.vcilly") {
    return "A * B\n(A * B)'\nones(2, 3) .* 7";
  }
  return "";
}

loadExamples().then(() => {
  renderArtifacts([]);
  setStatus("Ready");
});
