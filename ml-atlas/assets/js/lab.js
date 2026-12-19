// Лабораторія алгоритмів: інтерфейс, canvas-візуалізація та Python-приклади.
// Усі обчислення — у ml-core.js; тут лише з'єднання логіки з DOM.
import { $, $$, el, showError } from "./dom.js";
import { loadAlgorithms, loadLab, loadExample, TASK_LABELS } from "./data.js";
import {
  ALGORITHMS, DATASETS, makeData, splitTrainTest, predictGrid, accuracy, regressionMetrics,
  isTestIndex, cutTree, dendrogramLayout, projectOnPc1, LabError,
} from "./ml-core.js";

const GRID = 44; // сітка областей рішень GRID × GRID
const MAX_POINTS = 300;
const NN_MAX_EPOCHS = 3000;
const KIND_ORDER = ["classification", "regression", "clustering", "dimensionality"];
const SHAPES = ["circle", "square", "triangle", "diamond"];
const COLORS = {
  light: ["#0f766e", "#b45309", "#be123c", "#4338ca", "#15803d", "#a21caf", "#0369a1", "#854d0e"],
  dark: ["#2dd4bf", "#fbbf24", "#fb7185", "#a5b4fc", "#86efac", "#e879f9", "#7dd3fc", "#fde68a"],
};
const INK = { light: "#1c1917", dark: "#f5f5f4" };
const MUTED = { light: "#57534e", dark: "#a8a29e" };
const SURFACE = { light: "#ffffff", dark: "#1c1917" };
const GRIDLINE = { light: "rgba(120,113,108,0.18)", dark: "rgba(168,162,158,0.18)" };
const SYMBOLS = ["●", "■", "▲", "◆"];
const FOCUS = "focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-teal-700 dark:focus-visible:outline-teal-300";
const BTN = `rounded-lg border border-stone-400 px-3 py-1.5 text-sm font-medium hover:bg-stone-100 ${FOCUS} dark:border-stone-600 dark:hover:bg-stone-800`;
const BTN_PRIMARY = `inline-flex items-center justify-center rounded-lg bg-teal-700 px-4 py-2 text-sm font-semibold text-white hover:bg-teal-800 ${FOCUS} dark:bg-teal-400 dark:text-stone-950 dark:hover:bg-teal-300`;
const SELECT = `w-full rounded-lg border border-stone-400 bg-white px-3 py-2 text-stone-900 ${FOCUS} dark:border-stone-600 dark:bg-stone-900 dark:text-stone-100`;
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const canvas = $("#lab-canvas");
const ctx = canvas.getContext("2d");
const dendroCanvas = $("#dendro-canvas");
const dctx = dendroCanvas.getContext("2d");

let algos = [];
let lab = null;

const state = {
  id: null,
  def: null,
  meta: null,
  dataset: null,
  count: 80,
  noise: 0.3,
  seed: 7,
  points: [],
  params: {},
  cls: 0,
  result: null,
  trainer: null,
  training: false,
  frameIdx: null,
  stepTimer: null,
  codeToken: 0,
  codeText: "",
};
let paramEls = {};
let pendingUpdate = false;
let rafTrain = 0;

// ---------- Допоміжні ----------

const isDark = () => document.documentElement.classList.contains("dark");
const theme = () => (isDark() ? "dark" : "light");
const palette = () => COLORS[theme()];
const pct = (v) => (v === null || v === undefined ? "—" : `${Math.round(v * 100)}%`);
const fmtLoss = (v) => (v === null || v === undefined ? "—" : v < 0.001 ? v.toExponential(1) : v.toFixed(3));
const fmt = (v, d = 3) => (v === null || v === undefined || !Number.isFinite(v) ? "—" : Number(v.toFixed(d)).toString());

function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function realValue(param, raw) {
  return param.transform === "pow10" ? 10 ** raw : raw;
}

function displayValue(param, raw) {
  if (param.type === "checkbox") return raw ? "увімкнено" : "вимкнено";
  if (param.type === "select") return String(raw);
  const v = realValue(param, raw);
  if (param.transform === "pow10") return String(Number(v.toPrecision(2)));
  const decimals = (String(param.step).split(".")[1] || "").length;
  return v.toFixed(decimals);
}

/** Параметри для алгоритмів: слайдери з логарифмічною шкалою перетворюються на справжні значення. */
function realParams() {
  const out = {};
  for (const p of state.def.params) out[p.key] = p.type === "range" ? realValue(p, Number(state.params[p.key])) : state.params[p.key];
  return out;
}

const isVisible = (p) => !p.showIf || Object.entries(p.showIf).every(([k, v]) => state.params[k] === v);

function showLabError(message) {
  const box = $("#lab-error");
  box.textContent = message ?? "";
  box.classList.toggle("hidden", !message);
}

// ---------- Побудова інтерфейсу ----------

function buildNav() {
  const nav = $("#algo-nav");
  const groups = KIND_ORDER.map((kind) => {
    const ids = lab.order.filter((id) => lab.algorithms[id]?.kind === kind);
    if (!ids.length) return null;
    return el(
      "div",
      { class: "flex flex-wrap items-center gap-2" },
      el("span", { class: "w-full text-sm font-semibold text-stone-600 dark:text-stone-400 sm:w-44" }, lab.kinds[kind].label),
      ids.map((id) => {
        const meta = algos.find((a) => a.id === id);
        return el(
          "button",
          {
            type: "button",
            "data-algo": id,
            class: `rounded-lg border border-stone-400 px-3 py-1.5 text-sm font-medium hover:bg-stone-100 aria-[current=true]:border-teal-700 aria-[current=true]:bg-teal-700 aria-[current=true]:text-white ${FOCUS} dark:border-stone-600 dark:hover:bg-stone-800 dark:aria-[current=true]:border-teal-400 dark:aria-[current=true]:bg-teal-400 dark:aria-[current=true]:text-stone-950`,
            onClick: () => {
              selectAlgorithm(id);
              // на вузьких екранах демо розташоване нижче вибору — прокручуємо до нього
              if (window.innerWidth < 1024) $("#algo-title").scrollIntoView({ block: "start", behavior: reduceMotion ? "auto" : "smooth" });
            },
          },
          meta?.name ?? id
        );
      })
    );
  }).filter(Boolean);
  nav.replaceChildren(...groups);
}

function buildHeader() {
  const { meta, def, id } = state;
  $("#algo-title").textContent = meta.name;
  $("#algo-group").textContent = `${meta.nameEn} · ${TASK_LABELS[def.kind] ?? def.kind}`;
  $("#algo-summary").textContent = meta.summary;
  $("#algo-idea").textContent = def.idea;
  $("#catalog-link").setAttribute("href", `catalog.html#${id}`);
  $("#knn-link").hidden = id !== "knn";
  $$("#algo-nav [data-algo]").forEach((b) => b.setAttribute("aria-current", String(b.dataset.algo === id)));
  document.title = `${meta.name} — Лабораторія алгоритмів — ML Atlas`;

  $("#watch").replaceChildren(
    ...def.watch.map((text, i) =>
      el(
        "li",
        { class: "rounded-2xl border border-stone-200 bg-white p-5 dark:border-stone-800 dark:bg-stone-900" },
        el("p", { class: "font-serif text-2xl font-bold text-teal-800 dark:text-teal-300", "aria-hidden": "true" }, String(i + 1)),
        el("p", { class: "mt-1 text-stone-700 dark:text-stone-300" }, text)
      )
    )
  );

  const kindInfo = lab.kinds[def.kind];
  const hint = def.kind === "classification"
    ? "Клік по полю додає точку обраного класу. Порожні точки — тестові: модель їх не бачить."
    : def.kind === "regression"
      ? "Клік по полю додає точку. Порожні точки — тестові: модель їх не бачить."
      : "Клік по полю додає нову точку.";
  $("#click-hint").textContent = `${kindInfo.hint} ${hint}`;
  $("#class-picker").hidden = def.kind !== "classification";
  $("#cclass-wrap").hidden = def.kind !== "classification";
}

function buildDatasetSelect() {
  const select = $("#dataset");
  select.replaceChildren(...state.def.datasets.map((name) => el("option", { value: name }, DATASETS[state.def.kind][name])));
  select.value = state.dataset;

  const max = state.def.maxPoints ?? MAX_POINTS;
  const count = $("#count");
  count.max = String(max);
  state.count = Math.min(state.count, max);
  count.value = String(state.count);
  $("#count-out").textContent = String(state.count);
  $("#noise").value = String(state.noise);
  $("#noise-out").textContent = state.noise.toFixed(2);
}

function buildParams() {
  paramEls = {};
  const host = $("#params");
  const nodes = state.def.params.map((p) => {
    const id = `param-${p.key}`;
    const wrap = el("div", { "data-param": p.key });
    let input;
    if (p.type === "range") {
      const out = el("output", { for: id, class: "tabular-nums text-stone-600 dark:text-stone-400" });
      input = el("input", { id, type: "range", min: p.min, max: p.max, step: p.step, value: state.params[p.key], class: "w-full accent-teal-700 dark:accent-teal-400" });
      wrap.append(el("label", { for: id, class: "mb-1 flex justify-between gap-2 font-medium" }, el("span", {}, p.label), out), input);
      paramEls[p.key] = { wrap, input, out };
    } else if (p.type === "select") {
      input = el("select", { id, class: SELECT }, p.options.map((o) => el("option", { value: o.value }, o.label)));
      input.value = state.params[p.key];
      wrap.append(el("label", { for: id, class: "mb-1 block font-medium" }, p.label), input);
      paramEls[p.key] = { wrap, input };
    } else {
      input = el("input", { id, type: "checkbox", class: "h-5 w-5 rounded accent-teal-700" });
      input.checked = Boolean(state.params[p.key]);
      wrap.append(el("label", { for: id, class: "flex cursor-pointer items-center gap-2 font-medium" }, input, p.label));
      paramEls[p.key] = { wrap, input };
    }
    input.addEventListener("input", () => onParamChange(p, input));
    return wrap;
  });
  host.replaceChildren(...nodes);
  syncParams();
}

function syncParams() {
  for (const p of state.def.params) {
    const entry = paramEls[p.key];
    entry.wrap.hidden = !isVisible(p);
    if (entry.out) entry.out.textContent = displayValue(p, Number(state.params[p.key]));
  }
}

function onParamChange(p, input) {
  state.params[p.key] = p.type === "range" ? Number(input.value) : p.type === "checkbox" ? input.checked : input.value;
  state.frameIdx = null;
  syncParams();
  scheduleUpdate();
}

function buildExtraControls() {
  const host = $("#extra-controls");
  host.replaceChildren();
  if (state.id === "neural-network") {
    const toggle = el("button", { type: "button", id: "train-toggle", class: BTN_PRIMARY, onClick: () => (state.training ? stopTraining() : startTraining()) }, "Навчати");
    const reset = el("button", { type: "button", class: BTN, onClick: () => { stopTraining(); update(); } }, "Скинути ваги");
    host.append(
      el("div", { class: "flex flex-wrap gap-2" }, toggle, reset),
      el("p", { class: "text-sm text-stone-600 dark:text-stone-400" }, `Навчання зупиниться на ${NN_MAX_EPOCHS} епосі. Зміна даних чи параметрів починає навчання заново.`)
    );
    syncTrainButton();
  }
  if (state.id === "k-means") {
    const slider = el("input", { id: "frame", type: "range", min: 0, max: 0, step: 1, value: 0, class: "w-full accent-teal-700 dark:accent-teal-400" });
    slider.addEventListener("input", () => { stopStepPlay(); state.frameIdx = Number(slider.value); render(); });
    const play = el("button", { type: "button", id: "frame-play", class: BTN, onClick: toggleStepPlay }, "Показати кроки");
    host.append(
      el("div", {}, el("label", { for: "frame", class: "mb-1 flex justify-between font-medium" }, el("span", {}, "Крок ітерації"), el("output", { id: "frame-out", for: "frame", class: "tabular-nums text-stone-600 dark:text-stone-400" })), slider),
      play
    );
  }
}

function syncTrainButton() {
  const btn = $("#train-toggle");
  if (btn) btn.textContent = state.training ? "Пауза" : "Навчати";
}

function buildLegend() {
  const { def, id } = state;
  const items = [];
  const sym = (text, cls = "") => el("span", { "aria-hidden": "true", class: `font-bold ${cls}` }, text);
  if (def.kind === "classification") {
    const classTone = ["text-teal-700 dark:text-teal-400", "text-amber-700 dark:text-amber-400", "text-rose-700 dark:text-rose-400"];
    ["A", "B", "C"].forEach((name, i) => items.push(el("li", {}, sym(SYMBOLS[i], classTone[i]), ` Клас ${name}`)));
    items.push(el("li", {}, sym("○"), " Порожня — тестова точка"));
    if (id === "svm") items.push(el("li", {}, sym("◎"), " Опорний вектор"));
    if (id === "naive-bayes") items.push(el("li", {}, sym("⬭"), " Еліпс — 1σ класу"));
  } else if (def.kind === "regression") {
    items.push(el("li", {}, sym("●", "text-teal-700 dark:text-teal-400"), " Навчальна точка"), el("li", {}, sym("○"), " Тестова точка"), el("li", {}, sym("━", "text-amber-700 dark:text-amber-400"), " Модель"));
  } else if (def.kind === "clustering") {
    items.push(el("li", {}, sym("●■▲◆", "text-teal-700 dark:text-teal-400"), " Колір і форма — номер кластера"));
    if (id === "k-means") items.push(el("li", {}, sym("✚"), " Центроїд"), el("li", {}, sym("┈"), " Шлях центроїда"));
    if (id === "dbscan") items.push(el("li", {}, sym("×", "text-stone-600 dark:text-stone-400"), " Шум"), el("li", {}, sym("●"), " Велика — ядрова, мала — прикордонна"), el("li", {}, sym("◌"), " Радіус ε (зразок)"));
  } else {
    items.push(el("li", {}, sym("●", "text-teal-700 dark:text-teal-400"), " Точка даних"), el("li", {}, sym("━", "text-amber-700 dark:text-amber-400"), " PC1"), el("li", {}, sym("━", "text-rose-700 dark:text-rose-400"), " PC2"));
  }
  $("#legend").replaceChildren(...items);
}

// ---------- Дані й обчислення ----------

function regenerate() {
  try {
    state.points = makeData(state.def.kind, state.dataset, { count: state.count, noise: state.noise, seed: state.seed });
  } catch (error) {
    if (!(error instanceof LabError)) throw error;
    state.points = [];
    showLabError(error.message);
    return;
  }
  state.frameIdx = null;
  update();
}

function compute({ keepTrainer = false } = {}) {
  const { id, def } = state;
  const algo = ALGORITHMS[id];
  const params = realParams();
  const r = { error: null };
  try {
    if (def.kind === "classification") {
      const { train, test } = splitTrainTest(state.points);
      let model;
      if (id === "neural-network") {
        if (!keepTrainer || !state.trainer) state.trainer = algo.trainer(train, params);
        model = state.trainer.model();
      } else {
        model = algo.fit(train, params);
      }
      Object.assign(r, { model, train, test, grid: predictGrid(model, GRID, GRID), trainAcc: accuracy(model, train), testAcc: accuracy(model, test) });
    } else if (def.kind === "regression") {
      const { train, test } = splitTrainTest(state.points);
      const model = algo.fit(train, params);
      Object.assign(r, { model, trainM: regressionMetrics(model.predict, train), testM: regressionMetrics(model.predict, test), nTrain: train.length, nTest: test.length });
    } else if (def.kind === "clustering") {
      if (id === "hierarchical") {
        const tree = algo.run(state.points, params);
        const k = Math.min(params.k, state.points.length);
        r.labels = cutTree(tree, k);
        r.layout = dendrogramLayout(tree, k);
        r.k = new Set(r.labels).size;
      } else {
        const out = algo.run(state.points, params);
        Object.assign(r, out);
        if (id === "k-means") {
          const last = out.frames.length - 1;
          if (state.frameIdx === null || state.frameIdx > last) state.frameIdx = last;
        }
      }
    } else {
      const out = algo.run(state.points, params);
      r.pca = out;
      if (params.projection) r.projected = projectOnPc1(state.points, out);
    }
  } catch (error) {
    if (!(error instanceof LabError)) throw error;
    r.error = error.message;
  }
  state.result = r;
}

function update(options) {
  compute(options);
  render();
}

function scheduleUpdate() {
  if (pendingUpdate) return;
  pendingUpdate = true;
  requestAnimationFrame(() => {
    pendingUpdate = false;
    update();
  });
}

// ---------- Навчання нейронної мережі та покроковий k-means ----------

function startTraining() {
  if (!state.trainer || state.training) return;
  state.training = true;
  syncTrainButton();
  const loop = () => {
    if (!state.training) return;
    if (!state.trainer || state.trainer.epoch >= NN_MAX_EPOCHS) { stopTraining(); return; }
    state.trainer.step(6);
    compute({ keepTrainer: true });
    render();
    rafTrain = requestAnimationFrame(loop);
  };
  rafTrain = requestAnimationFrame(loop);
}

function stopTraining() {
  state.training = false;
  cancelAnimationFrame(rafTrain);
  syncTrainButton();
}

function stopStepPlay() {
  clearInterval(state.stepTimer);
  state.stepTimer = null;
  const btn = $("#frame-play");
  if (btn) btn.textContent = "Показати кроки";
}

function toggleStepPlay() {
  if (state.stepTimer) { stopStepPlay(); return; }
  const frames = state.result?.frames;
  if (!frames) return;
  state.frameIdx = 0;
  $("#frame-play").textContent = "Зупинити";
  render();
  state.stepTimer = setInterval(() => {
    if (!state.result?.frames || state.frameIdx >= state.result.frames.length - 1) { stopStepPlay(); return; }
    state.frameIdx += 1;
    render();
  }, 700);
}

// ---------- Малювання ----------

function setupCanvas(cv, c) {
  const rect = cv.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(h * dpr);
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { w, h };
}

const toPx = (p, size) => ({ x: p.x * size, y: (1 - p.y) * size });

function marker(c, shape, cx, cy, r, fill, stroke, lw = 1.5) {
  c.beginPath();
  if (shape === "square") c.rect(cx - r, cy - r, 2 * r, 2 * r);
  else if (shape === "triangle") { c.moveTo(cx, cy - r * 1.2); c.lineTo(cx + r * 1.15, cy + r * 0.9); c.lineTo(cx - r * 1.15, cy + r * 0.9); c.closePath(); }
  else if (shape === "diamond") { c.moveTo(cx, cy - r * 1.3); c.lineTo(cx + r * 1.3, cy); c.lineTo(cx, cy + r * 1.3); c.lineTo(cx - r * 1.3, cy); c.closePath(); }
  else c.arc(cx, cy, r, 0, Math.PI * 2);
  if (fill) { c.fillStyle = fill; c.fill(); }
  if (stroke) { c.lineWidth = lw; c.strokeStyle = stroke; c.stroke(); }
}

function drawBase(size) {
  const t = theme();
  ctx.clearRect(0, 0, size, size);
  ctx.fillStyle = SURFACE[t];
  ctx.fillRect(0, 0, size, size);
  ctx.strokeStyle = GRIDLINE[t];
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i += 1) {
    const p = (size * i) / 4;
    ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, size); ctx.moveTo(0, p); ctx.lineTo(size, p); ctx.stroke();
  }
  ctx.strokeStyle = MUTED[t];
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, size - 1, size - 1);
}

function drawRegions(size, grid, K) {
  const cell = size / GRID;
  const cols = palette().map(hexToRgb);
  for (let r = 0; r < GRID; r += 1) {
    for (let c = 0; c < GRID; c += 1) {
      const { label, confidence } = grid[r * GRID + c];
      const strength = Math.max(0, Math.min(1, (confidence - 1 / K) / (1 - 1 / K)));
      const [R, G, B] = cols[label % cols.length];
      ctx.fillStyle = `rgba(${R},${G},${B},${0.1 + 0.32 * strength})`;
      // межі клітинок округлюємо до цілих пікселів, щоб прозорі прямокутники не перекривалися й не давали «швів»
      const x0 = Math.round(c * cell);
      const y1 = Math.round(size - r * cell);
      const y0 = Math.round(size - (r + 1) * cell);
      ctx.fillRect(x0, y0, Math.round((c + 1) * cell) - x0, y1 - y0);
    }
  }
}

function drawLabel(c, text, x, y, color) {
  const t = theme();
  c.font = "600 13px system-ui, sans-serif";
  c.lineWidth = 4;
  c.strokeStyle = SURFACE[t];
  c.strokeText(text, x, y);
  c.fillStyle = color;
  c.fillText(text, x, y);
}

function drawClassification(size, r) {
  const t = theme();
  const cols = palette();
  if (r.grid) drawRegions(size, r.grid, r.model.K);

  if (state.id === "naive-bayes" && r.model?.gaussians) {
    r.model.gaussians.forEach((g, k) => {
      if (!g.count) return;
      ctx.beginPath();
      ctx.ellipse(g.mean[0] * size, (1 - g.mean[1]) * size, g.sd[0] * size, g.sd[1] * size, 0, 0, Math.PI * 2);
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = SURFACE[t];
      ctx.stroke();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = cols[k % cols.length];
      ctx.setLineDash([5, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
    });
  }

  const r0 = Math.max(4, size / 90);
  state.points.forEach((p, i) => {
    const { x, y } = toPx(p, size);
    const test = state.points.length >= 8 && isTestIndex(i);
    const color = cols[p.label % cols.length];
    const shape = SHAPES[Math.min(p.label, SHAPES.length - 1)];
    if (test) marker(ctx, shape, x, y, r0 + 0.5, SURFACE[t], color, 2.4);
    else marker(ctx, shape, x, y, r0, color, SURFACE[t], 1.5);
  });

  if (state.id === "svm" && r.model?.supportVectors) {
    for (const p of r.model.supportVectors) {
      const { x, y } = toPx(p, size);
      ctx.beginPath();
      ctx.arc(x, y, r0 + 5, 0, Math.PI * 2);
      ctx.lineWidth = 1.8;
      ctx.strokeStyle = INK[t];
      ctx.stroke();
    }
  }
}

function drawRegression(size, r) {
  const t = theme();
  drawBase(size);
  const r0 = Math.max(4, size / 90);
  if (r.model) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, size, size);
    ctx.clip();
    ctx.beginPath();
    for (let i = 0; i <= 240; i += 1) {
      const x = i / 240;
      const px = x * size;
      const py = (1 - r.model.predict(x)) * size;
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.lineWidth = 5;
    ctx.strokeStyle = SURFACE[t];
    ctx.stroke();
    ctx.lineWidth = 3;
    ctx.strokeStyle = COLORS[t][1];
    ctx.stroke();
    ctx.restore();
  }
  state.points.forEach((p, i) => {
    const { x, y } = toPx(p, size);
    const test = state.points.length >= 8 && isTestIndex(i);
    if (test) marker(ctx, "circle", x, y, r0 + 0.5, SURFACE[t], COLORS[t][0], 2.4);
    else marker(ctx, "circle", x, y, r0, COLORS[t][0], SURFACE[t], 1.5);
  });
}

function drawClustering(size, r) {
  const t = theme();
  const cols = palette();
  const r0 = Math.max(4, size / 90);
  const labels = state.id === "k-means" ? r.frames?.[state.frameIdx]?.labels : r.labels;

  if (state.id === "dbscan" && r.eps) {
    const rad = r.eps * size;
    ctx.beginPath();
    ctx.arc(rad + 12, size - rad - 12, rad, 0, Math.PI * 2);
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = MUTED[t];
    ctx.stroke();
    ctx.setLineDash([]);
    drawLabel(ctx, "ε", rad + 8, size - rad - 8, INK[t]);
  }

  state.points.forEach((p, i) => {
    const { x, y } = toPx(p, size);
    const lab_ = labels?.[i];
    if (lab_ === undefined) { marker(ctx, "circle", x, y, r0, MUTED[t], SURFACE[t]); return; }
    if (lab_ === -1) {
      ctx.lineWidth = 2;
      ctx.strokeStyle = MUTED[t];
      ctx.beginPath(); ctx.moveTo(x - 4, y - 4); ctx.lineTo(x + 4, y + 4); ctx.moveTo(x + 4, y - 4); ctx.lineTo(x - 4, y + 4); ctx.stroke();
      return;
    }
    const radius = state.id === "dbscan" ? (r.core?.[i] ? r0 + 1.5 : r0 - 1) : r0;
    marker(ctx, SHAPES[lab_ % SHAPES.length], x, y, radius, cols[lab_ % cols.length], SURFACE[t], 1.5);
  });

  if (state.id === "k-means" && r.frames) {
    const upto = state.frameIdx;
    for (let c = 0; c < r.k; c += 1) {
      ctx.beginPath();
      for (let f = 0; f <= upto; f += 1) {
        const q = toPx(r.frames[f].centroids[c], size);
        if (f === 0) ctx.moveTo(q.x, q.y); else ctx.lineTo(q.x, q.y);
      }
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = cols[c % cols.length];
      ctx.stroke();
      ctx.setLineDash([]);
      const q = toPx(r.frames[upto].centroids[c], size);
      for (const [w, color] of [[7, SURFACE[t]], [3.5, INK[t]]]) {
        ctx.lineWidth = w;
        ctx.strokeStyle = color;
        ctx.beginPath(); ctx.moveTo(q.x - 9, q.y); ctx.lineTo(q.x + 9, q.y); ctx.moveTo(q.x, q.y - 9); ctx.lineTo(q.x, q.y + 9); ctx.stroke();
      }
      ctx.lineWidth = 2;
      ctx.strokeStyle = cols[c % cols.length];
      ctx.beginPath(); ctx.moveTo(q.x - 9, q.y); ctx.lineTo(q.x + 9, q.y); ctx.moveTo(q.x, q.y - 9); ctx.lineTo(q.x, q.y + 9); ctx.stroke();
    }
  }
}

function drawPca(size, r) {
  const t = theme();
  const cols = palette();
  const r0 = Math.max(4, size / 90);
  const out = r.pca;
  if (out && r.projected) {
    ctx.lineWidth = 1;
    ctx.strokeStyle = MUTED[t];
    state.points.forEach((p, i) => {
      const a = toPx(p, size);
      const b = toPx(r.projected[i], size);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    });
  }
  state.points.forEach((p) => {
    const { x, y } = toPx(p, size);
    marker(ctx, "circle", x, y, r0, cols[0], SURFACE[t], 1.5);
  });
  if (out) {
    if (r.projected) r.projected.forEach((p) => { const { x, y } = toPx(p, size); marker(ctx, "circle", x, y, r0 - 1, SURFACE[t], cols[1], 2); });
    const [mx, my] = out.mean;
    out.vectors.forEach((v, i) => {
      const len = 2 * Math.sqrt(out.values[i]);
      const a = toPx({ x: mx - v[0] * len, y: my - v[1] * len }, size);
      const b = toPx({ x: mx + v[0] * len, y: my + v[1] * len }, size);
      const color = cols[i === 0 ? 1 : 2];
      for (const [w, c] of [[i === 0 ? 7 : 5, SURFACE[t]], [i === 0 ? 3.5 : 2.5, color]]) {
        ctx.lineWidth = w; ctx.strokeStyle = c;
        ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      }
      drawLabel(ctx, `PC${i + 1} · ${pct(out.ratio[i])}`, Math.min(Math.max(b.x + 6, 4), size - 90), Math.min(Math.max(b.y - 6, 14), size - 6), color);
    });
    const m = toPx({ x: mx, y: my }, size);
    marker(ctx, "diamond", m.x, m.y, 4.5, INK[t], SURFACE[t], 1.5);
  }
}

function drawDendrogram(r) {
  const t = theme();
  const cols = palette();
  const { w, h } = setupCanvas(dendroCanvas, dctx);
  dctx.clearRect(0, 0, w, h);
  dctx.fillStyle = SURFACE[t];
  dctx.fillRect(0, 0, w, h);
  if (!r.layout) return;
  const { order, nodes, maxHeight, cutHeight } = r.layout;
  const n = order.length;
  const padX = 10;
  const top = 12;
  const bottom = 12;
  const X = (x) => padX + ((x + 0.5) / n) * (w - 2 * padX);
  const Y = (height) => h - bottom - (height / (maxHeight * 1.1)) * (h - top - bottom);
  const colorOf = (node) => (node.h <= cutHeight ? cols[r.labels[node.leaf] % cols.length] : MUTED[t]);

  dctx.lineWidth = n > 100 ? 1 : 1.6;
  for (const node of nodes.values()) {
    if (node.a === undefined) continue;
    const a = nodes.get(node.a);
    const b = nodes.get(node.b);
    dctx.strokeStyle = colorOf(node);
    dctx.beginPath();
    dctx.moveTo(X(a.x), Y(a.h)); dctx.lineTo(X(a.x), Y(node.h)); dctx.lineTo(X(b.x), Y(node.h)); dctx.lineTo(X(b.x), Y(b.h));
    dctx.stroke();
  }
  dctx.setLineDash([6, 4]);
  dctx.lineWidth = 1.5;
  dctx.strokeStyle = INK[t];
  dctx.beginPath(); dctx.moveTo(0, Y(cutHeight)); dctx.lineTo(w, Y(cutHeight)); dctx.stroke();
  dctx.setLineDash([]);
}

function describe(r) {
  const { id, def } = state;
  const stats = [];
  let text = "";
  const gap = (a, b) => (a !== null && b !== null && a - b > 0.12 ? " Велика різниця між навчальною та тестовою точністю — ознака перенавчання." : "");

  if (r.error) return { text: r.error, stats: [["—", "—"], ["—", "—"], ["—", "—"]] };

  if (def.kind === "classification") {
    const m = r.model;
    let extra = ["Навчальних / тестових", `${r.train.length} / ${r.test.length}`];
    text = `Навчальна точність ${pct(r.trainAcc)}, тестова ${r.testAcc === null ? "недоступна (замало точок)" : pct(r.testAcc)}.${gap(r.trainAcc, r.testAcc)}`;
    if (id === "decision-tree") { extra = ["Глибина / листків", `${m.depth} / ${m.leaves}`]; text = `Дерево має глибину ${m.depth} і ${m.leaves} листків. ${text}`; }
    else if (id === "random-forest") { extra = ["Дерев у лісі", String(m.trees)]; }
    else if (id === "gradient-boosting") { extra = ["Дерев у бустингу", String(m.stages)]; }
    else if (id === "svm") { extra = ["Опорних векторів", `${m.supportVectors.length} з ${r.train.length}`]; text = `${m.supportVectors.length} опорних векторів визначають межу. ${text}`; }
    else if (id === "naive-bayes") { extra = ["Класів", String(m.gaussians.filter((g) => g.count).length)]; }
    else if (id === "neural-network") {
      extra = ["Епоха / втрата", `${m.epoch} / ${fmtLoss(m.loss)}`];
      text = `${m.epoch === 0 ? "Ваги випадкові — натисніть «Навчати». " : ""}Епоха ${m.epoch}, втрата ${fmtLoss(m.loss)}. ${text}`;
    }
    stats.push([pct(r.trainAcc), "точність (навчання)"], [pct(r.testAcc), "точність (тест)"], extra);
  } else if (def.kind === "regression") {
    const eq = r.model.equation;
    text = `R² на навчальних точках ${fmt(r.trainM?.r2)}, на тестових ${fmt(r.testM?.r2)}. R² = 1 — ідеальний збіг, ≈ 0 — модель не краща за середнє.`;
    if (r.trainM && r.testM && r.trainM.r2 !== null && r.testM.r2 !== null && r.trainM.r2 - r.testM.r2 > 0.1) text += " Тестова якість помітно гірша — ознака перенавчання.";
    stats.push([fmt(r.trainM?.r2), "R² (навчання)"], [fmt(r.testM?.r2), "R² (тест)"], eq ? [`y = ${fmt(eq.slope, 2)}·x ${eq.intercept < 0 ? "−" : "+"} ${fmt(Math.abs(eq.intercept), 2)}`, "рівняння прямої"] : [String(r.model.degree), "степінь полінома"]);
  } else if (def.kind === "clustering") {
    if (id === "k-means") {
      const f = state.frameIdx;
      text = `Ітерація ${f} із ${r.iterations}. Інерція (сума квадратів відстаней до центроїдів) — ${fmt(r.inertia, 2)}. ${r.converged ? "Алгоритм збігся: призначення більше не змінюються." : "Досягнуто ліміт ітерацій."}`;
      stats.push([`${f} / ${r.iterations}`, "ітерація"], [fmt(r.inertia, 2), "інерція"], [r.converged ? "так" : "ні", "збіжність"]);
    } else if (id === "dbscan") {
      text = `Знайдено кластерів: ${r.clusters}, точок шуму: ${r.noise}. Ядрових точок: ${r.core.filter(Boolean).length}.`;
      stats.push([String(r.clusters), "кластерів"], [String(r.noise), "точок шуму"], [String(r.core.filter(Boolean).length), "ядрових точок"]);
    } else {
      text = `Дендрограму розрізано на ${r.k} кластерів на висоті ${fmt(r.layout.cutHeight, 3)}. Тип зв'язку: ${state.params.linkage}.`;
      stats.push([String(r.k), "кластерів"], [fmt(r.layout.cutHeight, 3), "висота розрізу"], [String(state.params.linkage), "зв'язок"]);
    }
  } else {
    const [a, b] = r.pca.ratio;
    text = `PC1 пояснює ${pct(a)} дисперсії, PC2 — ${pct(b)}. Стиснувши дані до однієї компоненти, ми втрачаємо ${pct(b)} інформації (дисперсії).`;
    stats.push([pct(a), "пояснює PC1"], [pct(b), "пояснює PC2"], [pct(b), "втрата при 1D"]);
  }
  return { text, stats };
}

function render() {
  const r = state.result;
  if (!r) return;
  const { w } = setupCanvas(canvas, ctx);
  const size = w;
  const { kind } = state.def;

  if (kind === "classification") {
    drawBase(size);
    drawClassification(size, r);
  } else if (kind === "regression") drawRegression(size, r);
  else if (kind === "clustering") { drawBase(size); drawClustering(size, r); }
  else { drawBase(size); drawPca(size, r); }

  $("#dendro-card").hidden = state.id !== "hierarchical";
  if (state.id === "hierarchical") drawDendrogram(r);

  const { text, stats } = describe(r);
  showLabError(r.error);
  $("#lab-result").textContent = r.error ? "Результат недоступний, поки не виправлено дані." : text;
  $("#lab-stats").replaceChildren(
    ...stats.map(([value, label]) =>
      el("div", { class: "flex flex-col-reverse rounded-2xl border border-stone-200 bg-white p-3 dark:border-stone-800 dark:bg-stone-900" },
        el("dt", { class: "text-xs text-stone-600 dark:text-stone-400" }, label),
        el("dd", { class: `font-bold tabular-nums ${String(value).length > 9 ? "text-sm" : "text-xl"}` }, value))
    )
  );
  canvas.setAttribute("aria-label", `${state.meta.name}: ${state.points.length} точок. ${r.error ? r.error : text}`);

  const frame = $("#frame");
  if (frame && r.frames) {
    frame.max = String(r.frames.length - 1);
    frame.value = String(state.frameIdx);
    $("#frame-out").textContent = `${state.frameIdx} / ${r.frames.length - 1}`;
  }
  renderParamSummary();
}

// ---------- Python-приклад ----------

const PY_KEYWORDS = new Set(["import", "from", "as", "for", "in", "if", "else", "elif", "print", "return", "def", "class", "with", "not", "and", "or", "is", "None", "True", "False", "range", "len", "int", "round", "enumerate", "set"]);
const PY_TOKEN = /(#.*)|("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')|(\b\d+(?:\.\d+)?(?:e-?\d+)?\b)|([A-Za-z_]\w*)/g;

function highlightPython(code) {
  const frag = document.createDocumentFragment();
  let last = 0;
  for (const m of code.matchAll(PY_TOKEN)) {
    if (m.index > last) frag.append(code.slice(last, m.index));
    const [text, comment, string, number, ident] = m;
    let cls = "";
    if (comment) cls = "italic text-stone-600 dark:text-stone-400";
    else if (string) cls = "text-amber-800 dark:text-amber-300";
    else if (number) cls = "text-rose-800 dark:text-rose-300";
    else if (ident) {
      const next = code[m.index + text.length];
      if (PY_KEYWORDS.has(ident)) cls = "font-semibold text-teal-800 dark:text-teal-300";
      else if (/^[A-Z]/.test(ident) && ident.length > 1 && /[a-z]/.test(ident)) cls = "text-indigo-800 dark:text-indigo-300";
      else if (next === "(") cls = "text-sky-800 dark:text-sky-300";
    }
    frag.append(cls ? el("span", { class: cls }, text) : text);
    last = m.index + text.length;
  }
  if (last < code.length) frag.append(code.slice(last));
  return frag;
}

async function loadCode() {
  const token = ++state.codeToken;
  const id = state.id;
  $("#code-file").textContent = `${id}.py`;
  $("#code-error").replaceChildren();
  $("#code").textContent = "Завантаження прикладу…";
  const a = $("#download-code");
  a.setAttribute("href", `data/examples/${id}.py`);
  a.setAttribute("download", `${id}.py`);

  const path = state.meta.sklearn;
  $("#code-sub").replaceChildren(
    "Клас у scikit-learn: ",
    /^sklearn\.[\w.]+$/.test(path)
      ? el("a", { href: `https://scikit-learn.org/stable/modules/generated/${path}.html`, target: "_blank", rel: "noopener noreferrer", class: `rounded font-mono underline underline-offset-4 ${FOCUS}` }, path)
      : el("code", {}, path)
  );
  try {
    const text = await loadExample(id);
    if (token !== state.codeToken) return;
    state.codeText = text;
    $("#code").replaceChildren(highlightPython(text));
  } catch (error) {
    if (token !== state.codeToken) return;
    state.codeText = "";
    $("#code").textContent = "";
    showError($("#code-error"), error.message, loadCode);
  }
}

function renderParamSummary() {
  const box = $("#code-params");
  const parts = [];
  if (state.id === "neural-network") parts.push(`hidden_layer_sizes=(${new Array(Number(state.params.layers)).fill(state.params.hidden).join(", ")})`);
  for (const p of state.def.params) {
    if (!p.sk || !isVisible(p)) continue;
    const raw = state.params[p.key];
    let value;
    if (p.skMap) value = p.skMap[String(raw)];
    else if (p.type === "select") value = JSON.stringify(raw);
    else value = String(Number(realValue(p, Number(raw)).toPrecision(3)));
    parts.push(p.sk.includes("…") ? p.sk.replace("…", value) : `${p.sk}=${value}`);
  }
  box.hidden = parts.length === 0;
  box.replaceChildren("Поточні налаштування демо, переведені на scikit-learn: ", el("code", { class: "break-words rounded bg-stone-100 px-1.5 py-0.5 dark:bg-stone-800" }, parts.join(", ")), ". Підставте їх у код, щоб відтворити картинку.");
}

async function copyCode() {
  const status = $("#copy-status");
  let ok = false;
  try {
    await navigator.clipboard.writeText(state.codeText);
    ok = true;
  } catch {
    const area = el("textarea", { "aria-hidden": "true", style: "position:fixed;opacity:0;top:0;left:0" });
    area.value = state.codeText;
    document.body.append(area);
    area.select();
    try { ok = document.execCommand("copy"); } catch { ok = false; }
    area.remove();
  }
  status.textContent = !state.codeText ? "Код ще не завантажено" : ok ? "Скопійовано" : "Не вдалося скопіювати — виділіть код вручну";
  setTimeout(() => { status.textContent = ""; }, 3000);
}

// ---------- Вибір алгоритму ----------

function selectAlgorithm(id, { updateHash = true } = {}) {
  const def = lab.algorithms[id];
  if (!def || !ALGORITHMS[id]) return;
  stopTraining();
  stopStepPlay();
  state.id = id;
  state.def = def;
  state.meta = algos.find((a) => a.id === id) ?? { id, name: id, nameEn: id, summary: "", sklearn: "" };
  state.dataset = def.datasets[0];
  state.noise = def.defaultNoise ?? 0.3;
  state.seed = 7;
  state.frameIdx = null;
  state.trainer = null;
  state.params = Object.fromEntries(def.params.map((p) => [p.key, p.default]));

  buildHeader();
  buildDatasetSelect();
  buildParams();
  buildExtraControls();
  buildLegend();
  showLabError("");
  loadCode();
  regenerate();
  if (updateHash && location.hash !== `#${id}`) history.replaceState(null, "", `#${id}`);
  if (id === "neural-network" && !reduceMotion) startTraining();
}

// ---------- Додавання точок ----------

function addPoint(x, y, label) {
  const max = state.def.maxPoints ?? MAX_POINTS;
  if (state.points.length >= max) {
    showLabError(`Досягнуто ліміт ${max} точок. Приберіть частину точок кнопками «Скасувати» або «Очистити».`);
    return false;
  }
  const point = { x: Math.min(1, Math.max(0, x)), y: Math.min(1, Math.max(0, y)) };
  if (state.def.kind === "classification") point.label = label;
  state.points.push(point);
  state.frameIdx = null;
  showLabError("");
  update();
  return true;
}

function parseCoord(text) {
  const t = text.trim().replace(",", ".");
  if (!/^\d{1,3}(\.\d+)?$/.test(t)) return NaN;
  const v = Number(t);
  return v >= 0 && v <= 100 ? v : NaN;
}

function bindEvents() {
  canvas.addEventListener("pointerdown", (e) => {
    if (e.button !== undefined && e.button > 0) return;
    const rect = canvas.getBoundingClientRect();
    addPoint((e.clientX - rect.left) / rect.width, 1 - (e.clientY - rect.top) / rect.height, state.cls);
  });
  $$('input[name="cls"]').forEach((r) => r.addEventListener("change", () => { state.cls = Number(r.value); }));

  $("#dataset").addEventListener("change", (e) => { state.dataset = e.target.value; state.seed = 7; regenerate(); });
  $("#count").addEventListener("input", (e) => { state.count = Number(e.target.value); $("#count-out").textContent = String(state.count); regenerate(); });
  $("#noise").addEventListener("input", (e) => { state.noise = Number(e.target.value); $("#noise-out").textContent = state.noise.toFixed(2); regenerate(); });
  $("#generate").addEventListener("click", () => { state.seed += 1; showLabError(""); regenerate(); });
  $("#undo").addEventListener("click", () => { state.points.pop(); state.frameIdx = null; showLabError(""); update(); });
  $("#clear").addEventListener("click", () => { state.points = []; state.frameIdx = null; showLabError(""); update(); });

  $("#coords-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const x = parseCoord($("#cx").value);
    const y = parseCoord($("#cy").value);
    $("#cx").setAttribute("aria-invalid", String(Number.isNaN(x)));
    $("#cy").setAttribute("aria-invalid", String(Number.isNaN(y)));
    if (Number.isNaN(x) || Number.isNaN(y)) {
      showLabError("Координати мають бути числами від 0 до 100 (наприклад, 42 або 37.5).");
      return;
    }
    addPoint(x / 100, y / 100, Number($("#cclass").value));
  });

  $("#copy-code").addEventListener("click", copyCode);

  new ResizeObserver(() => render()).observe(canvas);
  new MutationObserver(() => render()).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  window.addEventListener("hashchange", () => {
    const id = decodeURIComponent(location.hash.slice(1));
    if (lab.algorithms[id] && id !== state.id) selectAlgorithm(id, { updateHash: false });
  });
  document.addEventListener("visibilitychange", () => { if (document.hidden) { stopTraining(); stopStepPlay(); } });
}

async function init() {
  try {
    [algos, lab] = await Promise.all([loadAlgorithms(), loadLab()]);
  } catch (error) {
    showError($("#lab-loading"), error.message, () => location.reload());
    return;
  }
  $("#lab-loading").remove();
  $("#lab").hidden = false;
  buildNav();
  bindEvents();
  const fromHash = decodeURIComponent(location.hash.slice(1));
  selectAlgorithm(lab.algorithms[fromHash] ? fromHash : "knn", { updateHash: Boolean(lab.algorithms[fromHash]) });
}

init();
