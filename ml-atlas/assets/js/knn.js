// k-NN лабораторія: інтерактивний canvas, області рішень, класифікація довільної точки.
import {
  classify, classifyGrid, leaveOneOutAccuracy, makeDataset, validateK, KnnError,
  CLASS_NAMES, DATASETS, DATASET_LIMITS, METRIC_NAMES,
} from "./knn-logic.js";
import { $ } from "./dom.js";

const MAX_POINTS = 400;
const GRID = 40; // сітка областей рішень GRID × GRID
const COLORS = {
  light: ["#0f766e", "#b45309", "#be123c"],
  dark: ["#2dd4bf", "#fbbf24", "#fb7185"],
};

const canvas = $("#knn-canvas");
const ctx = canvas.getContext("2d");
const errorBox = $("#knn-error");
const resultBox = $("#knn-result");

const state = {
  points: makeDataset("blobs", 60, 7),
  query: null, // { x, y }
  seed: 7,
};

// ---------- Читання налаштувань з форми ----------

const isDark = () => document.documentElement.classList.contains("dark");
const palette = () => (isDark() ? COLORS.dark : COLORS.light);

function readK() {
  const text = $("#k").value.trim();
  return /^\d+$/.test(text) ? Number(text) : NaN;
}

function options() {
  return { k: readK(), metric: $("#metric").value, weighted: $("#weighted").checked };
}

function showError(message, invalidField = null) {
  errorBox.textContent = message;
  errorBox.classList.toggle("hidden", !message);
  $("#k").setAttribute("aria-invalid", message && invalidField === "k" ? "true" : "false");
}

// ---------- Малювання ----------

function resizeCanvas() {
  const size = Math.round(canvas.getBoundingClientRect().width);
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(size * dpr);
  canvas.height = Math.round(size * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return size;
}

const toPx = (p, size) => ({ x: p.x * size, y: (1 - p.y) * size });

function drawShape(label, cx, cy, r, fill, stroke) {
  ctx.beginPath();
  if (label === 0) ctx.arc(cx, cy, r, 0, Math.PI * 2);
  else if (label === 1) ctx.rect(cx - r, cy - r, r * 2, r * 2);
  else {
    ctx.moveTo(cx, cy - r * 1.2);
    ctx.lineTo(cx + r * 1.1, cy + r * 0.8);
    ctx.lineTo(cx - r * 1.1, cy + r * 0.8);
    ctx.closePath();
  }
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = stroke;
  ctx.stroke();
}

function draw() {
  const size = resizeCanvas();
  const colors = palette();
  const dark = isDark();
  const opts = options();

  ctx.clearRect(0, 0, size, size);
  ctx.fillStyle = dark ? "#1c1917" : "#ffffff";
  ctx.fillRect(0, 0, size, size);

  // Сітка координат
  ctx.strokeStyle = dark ? "rgba(231,229,228,0.1)" : "rgba(41,37,36,0.08)";
  ctx.lineWidth = 1;
  for (let i = 1; i < 10; i += 1) {
    const p = (i / 10) * size;
    ctx.beginPath();
    ctx.moveTo(p, 0);
    ctx.lineTo(p, size);
    ctx.moveTo(0, p);
    ctx.lineTo(size, p);
    ctx.stroke();
  }

  // Області рішень
  let kIsValid = true;
  try {
    validateK(opts.k, state.points.length);
  } catch {
    kIsValid = false;
  }
  if ($("#regions").checked && kIsValid) {
    const grid = classifyGrid(state.points, GRID, GRID, opts);
    const cell = size / GRID;
    ctx.globalAlpha = dark ? 0.22 : 0.16;
    grid.forEach((line, row) =>
      line.forEach((label, col) => {
        ctx.fillStyle = colors[label];
        // рядок 0 сітки — нижній край (y = 0), тому віддзеркалюємо
        ctx.fillRect(col * cell, size - (row + 1) * cell, cell + 0.5, cell + 0.5);
      })
    );
    ctx.globalAlpha = 1;
  }

  // Навчальні точки
  const outline = dark ? "#1c1917" : "#ffffff";
  for (const p of state.points) {
    const { x, y } = toPx(p, size);
    drawShape(p.label, x, y, 6, colors[p.label], outline);
  }

  // Запитувана точка, сусіди та радіус пошуку
  if (state.query && kIsValid) {
    const result = classify(state.points, state.query, opts);
    const q = toPx(state.query, size);
    const farthest = result.neighbors[result.neighbors.length - 1].distance;

    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = dark ? "#e7e5e4" : "#292524";
    for (const n of result.neighbors) {
      const np = toPx(n.point, size);
      ctx.beginPath();
      ctx.moveTo(q.x, q.y);
      ctx.lineTo(np.x, np.y);
      ctx.stroke();
    }
    // Межа «околу» k сусідів: коло (Евклід) або ромб (Манхеттен)
    ctx.beginPath();
    if (opts.metric === "euclidean") ctx.arc(q.x, q.y, farthest * size, 0, Math.PI * 2);
    else {
      const d = farthest * size;
      ctx.moveTo(q.x, q.y - d);
      ctx.lineTo(q.x + d, q.y);
      ctx.lineTo(q.x, q.y + d);
      ctx.lineTo(q.x - d, q.y);
      ctx.closePath();
    }
    ctx.stroke();
    ctx.restore();

    // Підсвічуємо сусідів
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = dark ? "#e7e5e4" : "#292524";
    for (const n of result.neighbors) {
      const np = toPx(n.point, size);
      ctx.beginPath();
      ctx.arc(np.x, np.y, 11, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Сама точка — ромб кольору передбаченого класу
    ctx.beginPath();
    ctx.moveTo(q.x, q.y - 11);
    ctx.lineTo(q.x + 11, q.y);
    ctx.lineTo(q.x, q.y + 11);
    ctx.lineTo(q.x - 11, q.y);
    ctx.closePath();
    ctx.fillStyle = colors[result.label];
    ctx.fill();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = dark ? "#fafaf9" : "#1c1917";
    ctx.stroke();
  }
}

// ---------- Оновлення тексту та статистики ----------

function counts() {
  const c = [0, 0, 0];
  state.points.forEach((p) => (c[p.label] += 1));
  return c;
}

function update() {
  showError("");
  const opts = options();
  const c = counts();

  $("#stat-points").textContent = String(state.points.length);
  $("#stat-classes").textContent = CLASS_NAMES.map((n, i) => `${n.replace("Клас ", "")}: ${c[i]}`).join(" · ");

  let kError = "";
  try {
    validateK(opts.k, state.points.length);
  } catch (e) {
    if (!(e instanceof KnnError)) throw e;
    kError = e.message;
  }

  // Точність leave-one-out
  const loo = $("#stat-loo");
  if (kError || state.points.length < 2) loo.textContent = "—";
  else loo.textContent = `${Math.round(leaveOneOutAccuracy(state.points, opts) * 100)}%`;

  // Результат класифікації запитуваної точки
  if (kError) {
    showError(kError, "k");
    resultBox.textContent = "Виправте значення k, щоб побачити результат.";
  } else if (state.query) {
    const r = classify(state.points, state.query, opts);
    const tally = Object.entries(r.votes)
      .sort((a, b) => b[1] - a[1])
      .map(([label, v]) => `${CLASS_NAMES[label]}: ${opts.weighted ? v.toFixed(1) : v}`)
      .join(", ");
    resultBox.textContent =
      `Точка (${Math.round(state.query.x * 100)}; ${Math.round(state.query.y * 100)}) → ${CLASS_NAMES[r.label]}, ` +
      `впевненість ${Math.round(r.confidence * 100)}%. Голоси серед ${opts.k} найближчих: ${tally}.`;
  } else {
    resultBox.textContent = "Оберіть режим «Класифікувати» і клацніть по полю, щоб побачити сусідів.";
  }

  canvas.setAttribute(
    "aria-label",
    `Діаграма розсіювання: ${state.points.length} точок, ${METRIC_NAMES[opts.metric].toLowerCase()}. ` +
      (state.query ? "Є запитувана точка." : "Запитувану точку не задано.")
  );
  draw();
}

// ---------- Взаємодія ----------

function pointFromEvent(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)),
    y: Math.min(1, Math.max(0, 1 - (event.clientY - rect.top) / rect.height)),
  };
}

function addPoint(point, label) {
  if (state.points.length >= MAX_POINTS) {
    showError(`Досягнуто ліміт: не більше ${MAX_POINTS} точок. Видаліть кілька точок.`);
    return false;
  }
  state.points.push({ ...point, label });
  return true;
}

canvas.addEventListener("pointerdown", (event) => {
  const point = pointFromEvent(event);
  const mode = document.querySelector('input[name="mode"]:checked').value;
  if (mode === "add") {
    const label = Number(document.querySelector('input[name="cls"]:checked').value);
    if (!addPoint(point, label)) return;
  } else {
    state.query = point;
  }
  update();
});

$("#generate").addEventListener("click", () => {
  const text = $("#count").value.trim();
  const count = /^\d+$/.test(text) ? Number(text) : NaN;
  try {
    state.seed += 1;
    state.points = makeDataset($("#dataset").value, count, state.seed);
    state.query = null;
    update();
  } catch (e) {
    if (!(e instanceof KnnError)) throw e;
    showError(e.message);
    $("#count").setAttribute("aria-invalid", "true");
    return;
  }
  $("#count").setAttribute("aria-invalid", "false");
});

$("#undo").addEventListener("click", () => {
  state.points.pop();
  update();
});
$("#clear-points").addEventListener("click", () => {
  state.points = [];
  state.query = null;
  update();
});
$("#clear-query").addEventListener("click", () => {
  state.query = null;
  update();
});

for (const id of ["k", "metric", "weighted", "regions"]) {
  $(`#${id}`).addEventListener("input", update);
  $(`#${id}`).addEventListener("change", update);
}

// Додавання точок за координатами — доступна альтернатива кліку мишею
$("#coords-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const x = Number($("#cx").value);
  const y = Number($("#cy").value);
  const submitter = event.submitter?.value ?? "add";
  const valid = (v, raw) => raw.trim() !== "" && Number.isFinite(v) && v >= 0 && v <= 100;
  if (!valid(x, $("#cx").value) || !valid(y, $("#cy").value)) {
    showError("Координати мають бути числами від 0 до 100.");
    $("#cx").focus();
    return;
  }
  const point = { x: x / 100, y: y / 100 };
  if (submitter === "query") state.query = point;
  else if (!addPoint(point, Number($("#cclass").value))) return;
  update();
});

window.addEventListener("resize", draw);
new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });

// Підказка про діапазон у полі кількості точок
$("#count").min = String(DATASET_LIMITS.min);
$("#count").max = String(DATASET_LIMITS.max);
// Назви наборів даних беруться з логіки — одне джерело правди
const datasetSelect = $("#dataset");
for (const [value, label] of Object.entries(DATASETS)) datasetSelect.add(new Option(label, value));

update();
