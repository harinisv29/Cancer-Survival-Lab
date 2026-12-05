"use strict";

const byId = (id) => document.getElementById(id);
const form = byId("prediction-form");
const ageInput = byId("age");
const typeInput = byId("cancer-type");
const exampleButton = byId("load-example");
const predictButton = byId("predict-button");
const canvas = byId("survival-curve");
const horizonDays = [183, 365, 548];
const modelNames = ["Logistic-Hazard", "Penalized Cox", "Random Survival Forest"];
const cancerNames = new Map();
let survivalCurve = [];
let evaluationLoaded = false;

function setStatus(message = "") {
  const status = byId("form-status");
  status.textContent = message;
  status.hidden = !message;
}

function setErrors(errors = {}, focus = false) {
  let firstInvalid;
  for (const [key, input] of [["age", ageInput], ["cancer_type", typeInput]]) {
    const message = errors[key];
    const error = byId(`${key}-error`);
    error.hidden = !message;
    error.textContent = message || "";
    if (message) {
      input.setAttribute("aria-invalid", "true");
      firstInvalid ||= input;
    } else {
      input.removeAttribute("aria-invalid");
    }
  }
  if (focus) firstInvalid?.focus();
}

function drawCurve() {
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const left = 38, right = width - 19, top = 12, bottom = height - 27;
  const x = (day) => left + (day / 548) * (right - left);
  const y = (probability) => bottom - probability * (bottom - top);
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#dfe7e1";
  ctx.fillStyle = "#526572";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tick of [0, .25, .5, .75, 1]) {
    ctx.beginPath();
    ctx.moveTo(left, y(tick));
    ctx.lineTo(right, y(tick));
    ctx.stroke();
    ctx.fillText(`${Math.round(tick * 100)}%`, left - 7, y(tick));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  [0, ...horizonDays].forEach((day, index) => {
    ctx.beginPath();
    ctx.moveTo(x(day), top);
    ctx.lineTo(x(day), bottom);
    ctx.stroke();
    ctx.fillText(`${index * 6} mo`, x(day), bottom + 9);
  });
  if (!survivalCurve.length) return;
  function path() {
    ctx.beginPath();
    ctx.moveTo(x(survivalCurve[0].day), y(survivalCurve[0].survival));
    for (let index = 1; index < survivalCurve.length; index += 1) {
      const point = survivalCurve[index];
      ctx.lineTo(x(point.day), y(survivalCurve[index - 1].survival));
      ctx.lineTo(x(point.day), y(point.survival));
    }
  }
  path();
  ctx.lineTo(right, bottom);
  ctx.lineTo(left, bottom);
  ctx.closePath();
  ctx.fillStyle = "#dfede5";
  ctx.fill();
  path();
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = "#22665c";
  ctx.stroke();
  for (const point of survivalCurve.filter((entry) => horizonDays.includes(entry.day))) {
    ctx.beginPath();
    ctx.arc(x(point.day), y(point.survival), 4.5, 0, Math.PI * 2);
    ctx.fillStyle = "#22665c";
    ctx.fill();
    ctx.strokeStyle = "#fffefb";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}

function clearResult() {
  horizonDays.forEach((day) => { byId(`estimate-${day}`).textContent = "—"; });
  byId("result-case").hidden = true;
  byId("curve-empty").textContent = "Enter diagnosis inputs to view the predicted survival curve.";
  byId("curve-empty").hidden = false;
  byId("prediction-announcement").textContent = "";
  survivalCurve = [];
  drawCurve();
}

function setBusy(busy) {
  [ageInput, typeInput, exampleButton, predictButton].forEach((control) => { control.disabled = busy; });
  predictButton.textContent = busy ? "Estimating…" : "Estimate survival";
  byId("results").setAttribute("aria-busy", String(busy));
}

async function loadCohort() {
  try {
    const response = await fetch("/api/cohort");
    if (!response.ok) throw new Error("Cohort unavailable");
    const data = await response.json();
    typeInput.replaceChildren(new Option("Select a cancer type", ""));
    for (const {code, name} of data.cancer_types) {
      cancerNames.set(code, name);
      typeInput.add(new Option(`${name} (${code})`, code));
    }
    byId("test-count").textContent = data.test_patients.toLocaleString("en-US");
    setBusy(false);
  } catch {
    typeInput.replaceChildren(new Option("Cancer types unavailable", ""));
    setStatus("The cohort information could not be loaded. Refresh the page to try again.");
  }
}

exampleButton.addEventListener("click", () => {
  ageInput.value = "62";
  typeInput.value = "LUAD";
  setErrors();
  clearResult();
  byId("prediction-announcement").textContent = "Fictional example loaded: age 62, lung adenocarcinoma.";
  ageInput.focus();
});

form.addEventListener("input", () => {
  setErrors();
  setStatus();
  clearResult();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (predictButton.disabled) return;
  const age = ageInput.valueAsNumber, cancer = typeInput.value;
  const errors = {};
  if (!Number.isFinite(age) || age < 0 || age > 120) errors.age = "Enter an age from 0 to 120 years.";
  if (!cancerNames.has(cancer)) errors.cancer_type = "Choose a supported cancer type.";
  setErrors(errors, true);
  if (Object.keys(errors).length) return;
  clearResult();
  setStatus();
  setBusy(true);
  byId("curve-empty").textContent = "Calculating survival estimates…";
  let responseErrors;
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({age, cancer_type: cancer}),
    });
    const data = await response.json();
    if (!response.ok) {
      responseErrors = data.errors;
      const message = response.status === 503 ? `Model unavailable. ${data.message}` : data.message;
      setStatus(message);
      byId("curve-empty").textContent = "No survival estimate is available for this request.";
      return;
    }
    const summary = [];
    data.horizons.forEach(({day, survival}, index) => {
      const displayed = `${(survival * 100).toFixed(1)}%`;
      byId(`estimate-${day}`).textContent = displayed;
      summary.push(`${(index + 1) * 6} months: ${displayed}`);
    });
    const resultCase = byId("result-case");
    resultCase.textContent = `Age ${age} · ${cancerNames.get(cancer)} (${cancer})`;
    resultCase.hidden = false;
    survivalCurve = data.curve;
    byId("curve-empty").hidden = true;
    byId("prediction-announcement").textContent = `Estimated survival. ${summary.join(", ")}.`;
    drawCurve();
  } catch {
    setStatus("The prediction service could not be reached. Try again.");
    byId("curve-empty").textContent = "No survival estimate is available for this request.";
  } finally {
    setBusy(false);
    if (responseErrors) setErrors(responseErrors, true);
  }
});

function splitCsv(line) {
  return line.split(/,(?=(?:[^"]*"[^"]*")*[^"]*$)/).map((value) =>
    value.startsWith('"') ? value.slice(1, -1).replaceAll('""', '"') : value);
}

async function loadCsv(name) {
  const response = await fetch(`/reports/${name}`);
  if (!response.ok) throw new Error("Report unavailable");
  const [header, ...lines] = (await response.text()).trim().split(/\r?\n/).map(splitCsv);
  return lines.map((values) => Object.fromEntries(header.map((key, i) => [key, values[i]])));
}

function table(container, headers, rows, highlight = () => false) {
  const output = document.createElement("table");
  const heading = output.createTHead().insertRow();
  headers.forEach((text) => {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = text;
    heading.append(th);
  });
  const body = output.createTBody();
  rows.forEach((values, rowIndex) => {
    const row = body.insertRow();
    values.forEach((value, column) => {
      const cell = column ? row.insertCell() : document.createElement("th");
      if (!column) {
        cell.scope = "row";
        row.append(cell);
      }
      if (highlight(rowIndex, column)) cell.classList.add("best");
      cell.textContent = value;
    });
  });
  byId(container).replaceChildren(output);
}

async function renderReport(container, file, render) {
  try {
    render(await loadCsv(file));
  } catch {
    byId(container).textContent = "This report could not be loaded.";
  }
}

function loadEvaluation() {
  renderReport("comparison-table", "metrics.csv", (data) => {
    const measures = [["IPCW Brier", 183], ["IPCW Brier", 365], ["IPCW Brier", 548],
      ["Grouped absolute calibration error", 365], ["Uno concordance", 365]];
    const scores = modelNames.map((model) => measures.map(([metric, day]) =>
      Number(data.find((row) => row.model === model && row.metric === metric && Number(row.day) === day).value)));
    const best = measures.map((_, index) =>
      (index === measures.length - 1 ? Math.max : Math.min)(...scores.map((row) => row[index])));
    table("comparison-table", ["Model", "Brier · 183 d", "Brier · 365 d", "Brier · 548 d",
      "Calibration error · 365 d", "Uno C · 365 d"],
    scores.map((row, index) => [modelNames[index], ...row.map((value) => value.toFixed(5))]),
    (row, column) => column > 0 && scores[row][column - 1] === best[column - 1]);
  });
  renderReport("bootstrap-table", "bootstrap_differences.csv", (data) => {
    const signed = (value) => `${Number(value) > 0 ? "+" : ""}${Number(value).toFixed(6)}`;
    table("bootstrap-table", ["Metric", "Baseline", "Difference", "95% interval", "Valid replicates"],
      data.map((row) => [
        `${row.metric === "IPCW Brier" ? "Brier" : "Uno C"} · ${row.day} d`, row.comparator,
        signed(row.difference_primary_minus_comparator),
        `[${signed(row.ci_95_lower)}, ${signed(row.ci_95_upper)}]`,
        Number(row.valid_replicates).toLocaleString("en-US"),
      ]));
  });
  renderReport("within-table", "within_type_concordance.csv", (data) => {
    const supported = data.filter((row) => row.status === "ok");
    const codes = [...new Set(supported.map((row) => row.cancer_type))];
    table("within-table", ["Cancer type", "Test n", "Deaths before 365 d", ...modelNames],
      codes.map((code) => {
        const group = supported.filter((row) => row.cancer_type === code);
        return [`${cancerNames.get(code) || code}${cancerNames.has(code) ? ` (${code})` : ""}`,
          group[0].n_test, group[0].test_deaths_before_day_365,
          ...modelNames.map((model) => Number(group.find((row) => row.model === model).uno_concordance_within_type).toFixed(3))];
      }));
  });
}

function showScreen(moveFocus = false) {
  const screen = location.hash === "#evaluation" ? "evaluation" : "prediction";
  for (const name of ["prediction", "evaluation"]) {
    byId(name).hidden = name !== screen;
    const link = document.querySelector(`[data-screen="${name}"]`);
    if (name === screen) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (screen === "evaluation" && !evaluationLoaded) {
    evaluationLoaded = true;
    loadEvaluation();
  }
  if (moveFocus) {
    const heading = byId(`${screen}-title`);
    heading.tabIndex = -1;
    heading.focus({preventScroll: true});
    window.scrollTo(0, 0);
  }
  drawCurve();
}

const dialog = byId("calibration-dialog");
const expand = byId("expand-calibration");
expand.addEventListener("click", () => dialog.showModal());
dialog.addEventListener("close", () => expand.focus());
window.addEventListener("hashchange", () => showScreen(true));
new ResizeObserver(drawCurve).observe(canvas);
showScreen();
loadCohort();
