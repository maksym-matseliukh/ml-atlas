// Ядро лабораторії: 13 алгоритмів машинного навчання на чистому JavaScript.
// Модуль без DOM — його перевіряють unit-тести в Node. Усі координати нормалізовані: x, y ∈ [0, 1].
// Алгоритми навмисно прості й читабельні (навчальні версії), а не оптимізовані промислові реалізації.
import { createRng, classify as knnClassify } from "./knn-logic.js";

export class LabError extends Error {
  constructor(message) {
    super(message);
    this.name = "LabError";
  }
}

const EPS = 1e-9;
const clamp01 = (v) => Math.min(0.98, Math.max(0.02, v));
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

/** Безпечно читає число-параметр: нескінченні/нечислові значення замінюються на def, решта — обрізаються до [lo, hi]. */
function num(value, def, lo, hi) {
  const v = Number(value);
  return Number.isFinite(v) ? clamp(v, lo, hi) : def;
}
const int = (value, def, lo, hi) => Math.round(num(value, def, lo, hi));

function gauss(rng) {
  const u = Math.max(rng(), EPS);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

// ============================================================================
// 1. Набори даних
// ============================================================================

export const DATASETS = {
  classification: {
    blobs3: "Три гуртки",
    two: "Два гуртки",
    moons: "Два півмісяці",
    circles: "Кільце та ядро",
    xor: "XOR (діагональні квадрати)",
    spiral: "Подвійна спіраль",
  },
  regression: { line: "Майже пряма", parabola: "Парабола", sine: "Синусоїда" },
  clustering: {
    blobs4: "Чотири гуртки",
    moons: "Два півмісяці",
    circles: "Кільце та ядро",
    outliers: "Гуртки з викидами",
  },
  dimensionality: { diag: "Діагональна хмара", steep: "Крута хмара", round: "Майже кругла хмара" },
};

export const DATASET_LIMITS = { min: 10, max: 300 };

const BLOB3 = [[0.25, 0.3], [0.72, 0.28], [0.5, 0.75]];
const BLOB4 = [[0.22, 0.28], [0.76, 0.25], [0.27, 0.76], [0.75, 0.73]];

function classificationPoints(name, count, noise, rng) {
  const pts = [];
  for (let i = 0; i < count; i += 1) {
    const label = name === "blobs3" ? i % 3 : i % 2;
    let x;
    let y;
    if (name === "blobs3" || name === "two") {
      const c = name === "blobs3" ? BLOB3[label] : [[0.3, 0.35], [0.7, 0.65]][label];
      const s = 0.04 + 0.09 * noise;
      x = c[0] + gauss(rng) * s;
      y = c[1] + gauss(rng) * s;
    } else if (name === "xor") {
      const qx = rng() < 0.5 ? 0 : 1;
      const qy = label === 0 ? qx : 1 - qx;
      const s = 0.04 + 0.09 * noise;
      x = 0.27 + qx * 0.46 + gauss(rng) * s;
      y = 0.27 + qy * 0.46 + gauss(rng) * s;
    } else if (name === "circles") {
      const a = rng() * 2 * Math.PI;
      const r = (label === 0 ? 0.12 : 0.34) + gauss(rng) * (0.01 + 0.07 * noise);
      x = 0.5 + Math.cos(a) * r;
      y = 0.5 + Math.sin(a) * r;
    } else if (name === "moons") {
      const t = rng() * Math.PI;
      const mx = label === 0 ? Math.cos(t) : 1 - Math.cos(t);
      const my = label === 0 ? Math.sin(t) : 0.5 - Math.sin(t);
      const s = 0.01 + 0.08 * noise;
      x = 0.3 + mx * 0.22 + gauss(rng) * s;
      y = 0.35 + my * 0.35 + gauss(rng) * s;
    } else {
      // spiral: дві гілки, що закручуються від центру
      const t = 0.08 + rng() * 0.92;
      const a = 2.6 * Math.PI * t + label * Math.PI;
      const r = 0.05 + 0.4 * t;
      const s = 0.005 + 0.03 * noise;
      x = 0.5 + Math.cos(a) * r + gauss(rng) * s;
      y = 0.5 + Math.sin(a) * r + gauss(rng) * s;
    }
    pts.push({ x: clamp01(x), y: clamp01(y), label });
  }
  return pts;
}

/**
 * Створює навчальний набір. kind: classification | regression | clustering | dimensionality.
 * Для classification точки мають поле label, для решти — лише x, y.
 */
export function makeData(kind, name, { count = 80, noise = 0.3, seed = 7 } = {}) {
  if (!Object.hasOwn(DATASETS, kind) || !Object.hasOwn(DATASETS[kind], name)) {
    throw new LabError(`Невідомий набір даних: ${kind}/${name}.`);
  }
  if (!Number.isInteger(count) || count < DATASET_LIMITS.min || count > DATASET_LIMITS.max) {
    throw new LabError(`Кількість точок має бути цілим числом від ${DATASET_LIMITS.min} до ${DATASET_LIMITS.max}.`);
  }
  const nz = num(noise, 0.3, 0, 1);
  const rng = createRng(seed);

  if (kind === "classification") return classificationPoints(name, count, nz, rng);

  if (kind === "regression") {
    const pts = [];
    for (let i = 0; i < count; i += 1) {
      const x = 0.04 + 0.92 * rng();
      const f = name === "line" ? 0.15 + 0.7 * x : name === "parabola" ? 0.9 - 3 * (x - 0.5) ** 2 : 0.5 + 0.3 * Math.sin(2 * Math.PI * x);
      pts.push({ x, y: clamp01(f + gauss(rng) * (0.01 + 0.1 * nz)) });
    }
    return pts;
  }

  if (kind === "clustering") {
    if (name === "moons" || name === "circles") {
      return classificationPoints(name, count, nz, rng).map(({ x, y }) => ({ x, y }));
    }
    const pts = [];
    const centers = name === "blobs4" ? BLOB4 : BLOB3;
    const s = 0.04 + 0.08 * nz;
    for (let i = 0; i < count; i += 1) {
      if (name === "outliers" && rng() < 0.12) {
        pts.push({ x: 0.03 + 0.94 * rng(), y: 0.03 + 0.94 * rng() });
      } else {
        const c = centers[i % centers.length];
        pts.push({ x: clamp01(c[0] + gauss(rng) * s), y: clamp01(c[1] + gauss(rng) * s) });
      }
    }
    return pts;
  }

  // dimensionality: еліптична хмара, повернута на кут
  const angle = ((name === "diag" ? 35 : name === "steep" ? 115 : 0) * Math.PI) / 180;
  const major = 0.17;
  const minor = name === "round" ? 0.15 : 0.03 + 0.09 * nz;
  const pts = [];
  for (let i = 0; i < count; i += 1) {
    const a = gauss(rng) * major;
    const b = gauss(rng) * minor;
    pts.push({
      x: clamp01(0.5 + a * Math.cos(angle) - b * Math.sin(angle)),
      y: clamp01(0.5 + a * Math.sin(angle) + b * Math.cos(angle)),
    });
  }
  return pts;
}

// ============================================================================
// 2. Допоміжні функції класифікації
// ============================================================================

export const numClasses = (points) => Math.max(2, ...points.map((p) => p.label + 1));

function argmax(arr) {
  let best = 0;
  for (let i = 1; i < arr.length; i += 1) if (arr[i] > arr[best]) best = i;
  return best;
}

function softmax(z) {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

const sigmoid = (z) => 1 / (1 + Math.exp(-clamp(z, -30, 30)));

/** Обгортка моделі: scores(x, y) повертає ймовірності класів, predict — найімовірніший клас. */
function makeModel(K, scores, extra = {}) {
  return { K, scores, predict: (x, y) => argmax(scores(x, y)), ...extra };
}

/**
 * Поділ на навчальну й тестову вибірки: приблизно кожна 4-та точка — тестова.
 * Вибір детермінований (хеш індексу), але не збігається з порядком генерації класів.
 * Модель тестових точок не бачить, тому тестова точність чесно показує перенавчання.
 */
export const isTestIndex = (i) => (Math.imul(i + 1, 2654435761) >>> 28) < 4;

export function splitTrainTest(points) {
  if (points.length < 8) return { train: points, test: [] };
  return {
    train: points.filter((_, i) => !isTestIndex(i)),
    test: points.filter((_, i) => isTestIndex(i)),
  };
}

export function accuracy(model, points) {
  if (!points.length) return null;
  return points.filter((p) => model.predict(p.x, p.y) === p.label).length / points.length;
}

/** Сітка передбачень для малювання областей рішень. Рядок r відповідає y = (r + 0.5) / rows. */
export function predictGrid(model, cols, rows) {
  const cells = new Array(cols * rows);
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      const s = model.scores((c + 0.5) / cols, (r + 0.5) / rows);
      const label = argmax(s);
      cells[r * cols + c] = { label, confidence: s[label] };
    }
  }
  return cells;
}

function requireTrain(train, min = 2) {
  if (train.length < min) throw new LabError(`Замало точок для навчання: потрібно щонайменше ${min}.`);
  if (new Set(train.map((p) => p.label)).size < 2) {
    throw new LabError("Потрібні точки щонайменше двох різних класів.");
  }
}

// ============================================================================
// 3. Регресія: лінійна (поліноміальна) регресія методом найменших квадратів
// ============================================================================

/** Розв'язує систему A·w = b методом Гаусса з вибором головного елемента. */
function solveLinear(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col += 1) {
    let piv = col;
    for (let r = col + 1; r < n; r += 1) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    [M[col], M[piv]] = [M[piv], M[col]];
    if (Math.abs(M[col][col]) < 1e-14) throw new LabError("Система виродилась: спробуйте менший степінь полінома.");
    for (let r = col + 1; r < n; r += 1) {
      const f = M[r][col] / M[col][col];
      for (let c = col; c <= n; c += 1) M[r][c] -= f * M[col][c];
    }
  }
  const w = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i -= 1) {
    let s = M[i][n];
    for (let j = i + 1; j < n; j += 1) s -= M[i][j] * w[j];
    w[i] = s / M[i][i];
  }
  return w;
}

export function fitLinearRegression(points, params = {}) {
  const degree = int(params.degree, 1, 1, 9);
  if (points.length < degree + 1) throw new LabError(`Для степеня ${degree} потрібно щонайменше ${degree + 1} точок.`);
  const t = (x) => (x - 0.5) * 2; // центрування покращує обумовленість системи
  const feats = (x) => Array.from({ length: degree + 1 }, (_, j) => t(x) ** j);
  const size = degree + 1;
  const A = Array.from({ length: size }, () => new Array(size).fill(0));
  const b = new Array(size).fill(0);
  for (const p of points) {
    const f = feats(p.x);
    for (let i = 0; i < size; i += 1) {
      b[i] += f[i] * p.y;
      for (let j = 0; j < size; j += 1) A[i][j] += f[i] * f[j];
    }
  }
  for (let i = 0; i < size; i += 1) A[i][i] += 1e-9; // мінімальна регуляризація
  const coef = solveLinear(A, b);
  const predict = (x) => feats(x).reduce((s, v, j) => s + v * coef[j], 0);
  // Для прямої повертаємо рівняння в початкових координатах: y = a·x + c
  const equation = degree === 1 ? { slope: 2 * coef[1], intercept: coef[0] - coef[1] } : null;
  return { degree, coef, predict, equation };
}

/** MSE і R² для функції predict на наборі точок. */
export function regressionMetrics(predict, points) {
  if (!points.length) return null;
  const mean = points.reduce((s, p) => s + p.y, 0) / points.length;
  let sse = 0;
  let sst = 0;
  for (const p of points) {
    sse += (p.y - predict(p.x)) ** 2;
    sst += (p.y - mean) ** 2;
  }
  return { mse: sse / points.length, r2: sst < EPS ? null : 1 - sse / sst };
}

// ============================================================================
// 4. Логістична регресія (градієнтний спуск, один-проти-решти)
// ============================================================================

export function fitLogisticRegression(train, params = {}) {
  requireTrain(train);
  const epochs = int(params.epochs, 300, 1, 3000);
  const poly2 = Boolean(params.poly2);
  const lr = 0.5;
  const l2 = 1e-3;
  const K = numClasses(train);
  const feats = (x, y) => {
    const a = (x - 0.5) * 4;
    const b = (y - 0.5) * 4;
    return poly2 ? [1, a, b, a * a, a * b, b * b] : [1, a, b];
  };
  const X = train.map((p) => feats(p.x, p.y));
  const heads = K === 2 ? [1] : Array.from({ length: K }, (_, k) => k);
  const weights = heads.map((cls) => {
    const w = new Array(X[0].length).fill(0);
    for (let e = 0; e < epochs; e += 1) {
      const grad = new Array(w.length).fill(0);
      X.forEach((f, i) => {
        const err = sigmoid(f.reduce((s, v, j) => s + v * w[j], 0)) - (train[i].label === cls ? 1 : 0);
        for (let j = 0; j < w.length; j += 1) grad[j] += (err * f[j]) / X.length;
      });
      for (let j = 0; j < w.length; j += 1) w[j] -= lr * (grad[j] + (j === 0 ? 0 : l2 * w[j]));
    }
    return w;
  });
  const scores = (x, y) => {
    const f = feats(x, y);
    const p = weights.map((w) => sigmoid(f.reduce((s, v, j) => s + v * w[j], 0)));
    if (K === 2) return [1 - p[0], p[0]];
    const sum = p.reduce((a, b) => a + b, 0) || 1;
    return p.map((v) => v / sum);
  };
  return makeModel(K, scores, { weights });
}

// ============================================================================
// 5. k найближчих сусідів (використовує логіку сторінки k-NN)
// ============================================================================

export function fitKnn(train, params = {}) {
  requireTrain(train, 1);
  const K = numClasses(train);
  const k = int(params.k, 5, 1, train.length);
  const metric = params.metric === "manhattan" ? "manhattan" : "euclidean";
  const weighted = Boolean(params.weighted);
  const scores = (x, y) => {
    const r = knnClassify(train, { x, y }, { k, metric, weighted });
    const total = Object.values(r.votes).reduce((a, b) => a + b, 0) || 1;
    const s = new Array(K).fill(0);
    for (const [label, v] of Object.entries(r.votes)) s[Number(label)] = v / total;
    s[r.label] += 1e-6; // нічия вирішується за найближчим сусідом — так само, як у k-NN лабораторії
    return s;
  };
  return makeModel(K, scores);
}

// ============================================================================
// 6. Дерево рішень (CART, критерій Джині)
// ============================================================================

function shuffled(arr, rng) {
  const a = [...arr];
  for (let i = a.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

const gini = (counts, n) => (n === 0 ? 0 : 1 - counts.reduce((s, c) => s + (c / n) ** 2, 0));

function bestClassSplit(rows, K, feature, minLeaf) {
  const key = feature === 0 ? "x" : "y";
  const sorted = [...rows].sort((a, b) => a[key] - b[key]);
  const total = new Array(K).fill(0);
  sorted.forEach((p) => { total[p.label] += 1; });
  const left = new Array(K).fill(0);
  let best = null;
  for (let i = 0; i < sorted.length - 1; i += 1) {
    left[sorted[i].label] += 1;
    const nl = i + 1;
    const nr = sorted.length - nl;
    if (sorted[i][key] === sorted[i + 1][key] || nl < minLeaf || nr < minLeaf) continue;
    const right = total.map((c, k) => c - left[k]);
    const score = (nl * gini(left, nl) + nr * gini(right, nr)) / sorted.length;
    if (!best || score < best.score) best = { feature, threshold: (sorted[i][key] + sorted[i + 1][key]) / 2, score };
  }
  return best;
}

function buildClassTree(rows, K, opts, depth = 0) {
  const counts = new Array(K).fill(0);
  rows.forEach((p) => { counts[p.label] += 1; });
  const node = { leaf: true, counts };
  const pure = counts.filter((c) => c > 0).length <= 1;
  if (depth >= opts.maxDepth || pure || rows.length < 2 * opts.minLeaf) return node;

  const order = opts.rng && opts.mtry < 2 ? shuffled([0, 1], opts.rng) : [0, 1];
  const tryFeatures = (list) => list.map((f) => bestClassSplit(rows, K, f, opts.minLeaf)).filter(Boolean);
  let candidates = tryFeatures(order.slice(0, opts.mtry));
  if (!candidates.length) candidates = tryFeatures(order.slice(opts.mtry)); // як у scikit-learn: шукаємо далі, поки є розбиття
  if (!candidates.length) return node;
  const best = candidates.reduce((a, b) => (b.score < a.score ? b : a));
  const key = best.feature === 0 ? "x" : "y";
  return {
    leaf: false,
    feature: best.feature,
    threshold: best.threshold,
    left: buildClassTree(rows.filter((p) => p[key] <= best.threshold), K, opts, depth + 1),
    right: buildClassTree(rows.filter((p) => p[key] > best.threshold), K, opts, depth + 1),
  };
}

function leafOf(node, x, y) {
  let n = node;
  while (!n.leaf) n = (n.feature === 0 ? x : y) <= n.threshold ? n.left : n.right;
  return n;
}

export function treeDepth(node) {
  return node.leaf ? 0 : 1 + Math.max(treeDepth(node.left), treeDepth(node.right));
}
export function treeLeaves(node) {
  return node.leaf ? 1 : treeLeaves(node.left) + treeLeaves(node.right);
}

export function fitDecisionTree(train, params = {}) {
  requireTrain(train);
  const K = numClasses(train);
  const tree = buildClassTree(train, K, { maxDepth: int(params.maxDepth, 4, 1, 12), minLeaf: int(params.minLeaf, 1, 1, 20), mtry: 2, rng: null });
  const scores = (x, y) => {
    const c = leafOf(tree, x, y).counts;
    const n = c.reduce((a, b) => a + b, 0) || 1;
    return c.map((v) => v / n);
  };
  return makeModel(K, scores, { tree, depth: treeDepth(tree), leaves: treeLeaves(tree) });
}

// ============================================================================
// 7. Випадковий ліс (бутстреп + випадкова ознака в кожному розбитті)
// ============================================================================

export function fitRandomForest(train, params = {}) {
  requireTrain(train);
  const K = numClasses(train);
  const nTrees = int(params.nTrees, 30, 1, 150);
  const maxDepth = int(params.maxDepth, 6, 1, 12);
  const seed = int(params.seed, 11, 0, 1e6);
  const trees = [];
  for (let t = 0; t < nTrees; t += 1) {
    const rng = createRng(seed + t * 101);
    const sample = Array.from({ length: train.length }, () => train[Math.floor(rng() * train.length)]);
    trees.push(buildClassTree(sample, K, { maxDepth, minLeaf: 1, mtry: 1, rng }));
  }
  const scores = (x, y) => {
    const s = new Array(K).fill(0);
    for (const tree of trees) {
      const c = leafOf(tree, x, y).counts;
      const n = c.reduce((a, b) => a + b, 0) || 1;
      for (let k = 0; k < K; k += 1) s[k] += c[k] / n / nTrees;
    }
    return s;
  };
  return makeModel(K, scores, { trees: nTrees });
}

// ============================================================================
// 8. Градієнтний бустинг (дерева-регресори на градієнті логістичних втрат)
// ============================================================================

function buildRegTree(rows, opts, depth = 0) {
  const sumR = rows.reduce((s, p) => s + p.r, 0);
  const sumH = rows.reduce((s, p) => s + p.h, 0);
  const value = clamp(sumR / (sumH + EPS), -4, 4) * opts.scale;
  const node = { leaf: true, value };
  if (depth >= opts.maxDepth || rows.length < 2 * opts.minLeaf) return node;

  let best = null;
  for (const feature of [0, 1]) {
    const key = feature === 0 ? "x" : "y";
    const sorted = [...rows].sort((a, b) => a[key] - b[key]);
    let left = 0;
    for (let i = 0; i < sorted.length - 1; i += 1) {
      left += sorted[i].r;
      const nl = i + 1;
      const nr = sorted.length - nl;
      if (sorted[i][key] === sorted[i + 1][key] || nl < opts.minLeaf || nr < opts.minLeaf) continue;
      const right = sumR - left;
      const gain = (left * left) / nl + (right * right) / nr; // максимізація = мінімізація MSE залишків
      if (!best || gain > best.gain) best = { feature, threshold: (sorted[i][key] + sorted[i + 1][key]) / 2, gain };
    }
  }
  if (!best) return node;
  const key = best.feature === 0 ? "x" : "y";
  return {
    leaf: false,
    feature: best.feature,
    threshold: best.threshold,
    left: buildRegTree(rows.filter((p) => p[key] <= best.threshold), opts, depth + 1),
    right: buildRegTree(rows.filter((p) => p[key] > best.threshold), opts, depth + 1),
  };
}

export function fitGradientBoosting(train, params = {}) {
  requireTrain(train);
  const K = numClasses(train);
  const nEstimators = int(params.nEstimators, 40, 1, 200);
  const lr = num(params.learningRate, 0.3, 0.01, 1);
  const maxDepth = int(params.maxDepth, 2, 1, 5);
  const heads = K === 2 ? 1 : K;
  const scale = K === 2 ? 1 : (K - 1) / K;
  const n = train.length;
  const F = Array.from({ length: n }, () => new Array(heads).fill(0));
  const stages = []; // stages[m][head] = дерево

  const probs = (f) => (K === 2 ? [sigmoid(f[0])] : softmax(f));

  for (let m = 0; m < nEstimators; m += 1) {
    const P = F.map(probs);
    const stage = [];
    for (let h = 0; h < heads; h += 1) {
      const target = K === 2 ? 1 : h;
      const rows = train.map((p, i) => ({
        x: p.x,
        y: p.y,
        r: (p.label === target ? 1 : 0) - P[i][h],
        h: P[i][h] * (1 - P[i][h]),
      }));
      const tree = buildRegTree(rows, { maxDepth, minLeaf: 1, scale }, 0);
      stage.push(tree);
      train.forEach((p, i) => { F[i][h] += lr * leafOf(tree, p.x, p.y).value; });
    }
    stages.push(stage);
  }

  const scores = (x, y) => {
    const f = new Array(heads).fill(0);
    for (const stage of stages) for (let h = 0; h < heads; h += 1) f[h] += lr * leafOf(stage[h], x, y).value;
    if (K === 2) {
      const p = sigmoid(f[0]);
      return [1 - p, p];
    }
    return softmax(f);
  };
  return makeModel(K, scores, { stages: nEstimators });
}

// ============================================================================
// 9. Метод опорних векторів (спрощений SMO, ядра: лінійне та RBF)
// ============================================================================

function smo(kernel, y, C, rng) {
  const n = y.length;
  const alpha = new Float64Array(n);
  let b = 0;
  const tol = 1e-3;
  const f = (i) => {
    let s = b;
    for (let j = 0; j < n; j += 1) if (alpha[j] !== 0) s += alpha[j] * y[j] * kernel[j * n + i];
    return s;
  };
  let passes = 0;
  for (let iter = 0; iter < 60 && passes < 5; iter += 1) {
    let changed = 0;
    for (let i = 0; i < n; i += 1) {
      const Ei = f(i) - y[i];
      if (!((y[i] * Ei < -tol && alpha[i] < C) || (y[i] * Ei > tol && alpha[i] > 0))) continue;
      let j = Math.floor(rng() * (n - 1));
      if (j >= i) j += 1;
      const Ej = f(j) - y[j];
      const ai = alpha[i];
      const aj = alpha[j];
      const [L, H] = y[i] !== y[j] ? [Math.max(0, aj - ai), Math.min(C, C + aj - ai)] : [Math.max(0, ai + aj - C), Math.min(C, ai + aj)];
      if (L === H) continue;
      const eta = 2 * kernel[i * n + j] - kernel[i * n + i] - kernel[j * n + j];
      if (eta >= 0) continue;
      const ajNew = clamp(aj - (y[j] * (Ei - Ej)) / eta, L, H);
      if (Math.abs(ajNew - aj) < 1e-5) continue;
      const aiNew = ai + y[i] * y[j] * (aj - ajNew);
      const b1 = b - Ei - y[i] * (aiNew - ai) * kernel[i * n + i] - y[j] * (ajNew - aj) * kernel[i * n + j];
      const b2 = b - Ej - y[i] * (aiNew - ai) * kernel[i * n + j] - y[j] * (ajNew - aj) * kernel[j * n + j];
      b = aiNew > 0 && aiNew < C ? b1 : ajNew > 0 && ajNew < C ? b2 : (b1 + b2) / 2;
      alpha[i] = aiNew;
      alpha[j] = ajNew;
      changed += 1;
    }
    passes = changed === 0 ? passes + 1 : 0;
  }
  return { alpha, b };
}

export function fitSvm(train, params = {}) {
  requireTrain(train);
  const K = numClasses(train);
  const kernelName = params.kernel === "linear" ? "linear" : "rbf";
  const C = num(params.C, 1, 0.01, 1000);
  const gamma = num(params.gamma, 10, 0.1, 500);
  const rng = createRng(int(params.seed, 5, 0, 1e6));
  const n = train.length;
  const pt = (p) => [(p.x - 0.5) * 2, (p.y - 0.5) * 2];
  const U = train.map(pt);
  const k = (a, b) => (kernelName === "linear" ? a[0] * b[0] + a[1] * b[1] : Math.exp(-gamma * ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)));

  const gram = new Float64Array(n * n);
  for (let i = 0; i < n; i += 1) for (let j = i; j < n; j += 1) gram[i * n + j] = gram[j * n + i] = k(U[i], U[j]);

  const heads = K === 2 ? [1] : Array.from({ length: K }, (_, c) => c);
  const machines = heads.map((cls) => {
    const y = train.map((p) => (p.label === cls ? 1 : -1));
    return { ...smo(gram, y, C, rng), y };
  });
  const decision = (m, u) => {
    let s = m.b;
    for (let j = 0; j < n; j += 1) if (m.alpha[j] > 1e-6) s += m.alpha[j] * m.y[j] * k(U[j], u);
    return s;
  };
  const scores = (x, y) => {
    const u = pt({ x, y });
    const f = machines.map((m) => decision(m, u));
    if (K === 2) {
      const p = sigmoid(2 * f[0]);
      return [1 - p, p];
    }
    return softmax(f.map((v) => 2 * v));
  };
  const supportVectors = [];
  for (let i = 0; i < n; i += 1) if (machines.some((m) => m.alpha[i] > 1e-6)) supportVectors.push(train[i]);
  return makeModel(K, scores, { supportVectors });
}

// ============================================================================
// 10. Наївний баєсів класифікатор (гаусів)
// ============================================================================

export function fitNaiveBayes(train, params = {}) {
  requireTrain(train);
  const K = numClasses(train);
  const smoothing = num(params.varSmoothing, 1e-3, 1e-6, 0.1);
  const gaussians = Array.from({ length: K }, (_, k) => {
    const rows = train.filter((p) => p.label === k);
    if (!rows.length) return { count: 0, prior: 1e-9, mean: [0.5, 0.5], sd: [1, 1] };
    const mean = ["x", "y"].map((a) => rows.reduce((s, p) => s + p[a], 0) / rows.length);
    const sd = ["x", "y"].map((a, i) => Math.sqrt(rows.reduce((s, p) => s + (p[a] - mean[i]) ** 2, 0) / rows.length + smoothing));
    return { count: rows.length, prior: rows.length / train.length, mean, sd };
  });
  const scores = (x, y) => {
    const logp = gaussians.map((g) => {
      const lx = -Math.log(g.sd[0]) - (x - g.mean[0]) ** 2 / (2 * g.sd[0] ** 2);
      const ly = -Math.log(g.sd[1]) - (y - g.mean[1]) ** 2 / (2 * g.sd[1] ** 2);
      return Math.log(g.prior) + lx + ly;
    });
    return softmax(logp);
  };
  return makeModel(K, scores, { gaussians });
}

// ============================================================================
// 11. Нейронна мережа (багатошаровий перцептрон, Adam, повний батч)
// ============================================================================

export function createMlpTrainer(train, params = {}) {
  requireTrain(train);
  const K = numClasses(train);
  const hidden = int(params.hidden, 8, 2, 24);
  const layers = int(params.layers, 2, 1, 3);
  const lr = num(params.learningRate, 0.03, 0.001, 0.3);
  const rng = createRng(int(params.seed, 3, 0, 1e6));
  const sizes = [2, ...new Array(layers).fill(hidden), K];
  const L = sizes.length - 1;

  const W = [];
  const B = [];
  for (let l = 0; l < L; l += 1) {
    const limit = Math.sqrt(6 / (sizes[l] + sizes[l + 1]));
    W.push(Float64Array.from({ length: sizes[l] * sizes[l + 1] }, () => (rng() * 2 - 1) * limit));
    B.push(new Float64Array(sizes[l + 1]));
  }
  const zeros = (arrs) => arrs.map((a) => new Float64Array(a.length));
  const mW = zeros(W); const vW = zeros(W); const mB = zeros(B); const vB = zeros(B);
  const inputs = train.map((p) => [(p.x - 0.5) * 3, (p.y - 0.5) * 3]);

  function forward(u) {
    const acts = [Float64Array.from(u)];
    for (let l = 0; l < L; l += 1) {
      const a = acts[l];
      const out = new Float64Array(sizes[l + 1]);
      for (let o = 0; o < out.length; o += 1) {
        let s = B[l][o];
        for (let i = 0; i < a.length; i += 1) s += W[l][o * a.length + i] * a[i];
        out[o] = l === L - 1 ? s : Math.tanh(s);
      }
      acts.push(l === L - 1 ? Float64Array.from(softmax(Array.from(out))) : out);
    }
    return acts;
  }

  const trainer = {
    epoch: 0,
    loss: null,
    K,
    step(epochs = 1) {
      for (let e = 0; e < epochs; e += 1) {
        const gW = zeros(W);
        const gB = zeros(B);
        let loss = 0;
        train.forEach((p, idx) => {
          const acts = forward(inputs[idx]);
          let delta = Float64Array.from(acts[L]);
          loss -= Math.log(Math.max(acts[L][p.label], EPS));
          delta[p.label] -= 1;
          for (let l = L - 1; l >= 0; l -= 1) {
            const a = acts[l];
            const next = new Float64Array(a.length);
            for (let o = 0; o < delta.length; o += 1) {
              gB[l][o] += delta[o];
              for (let i = 0; i < a.length; i += 1) {
                gW[l][o * a.length + i] += delta[o] * a[i];
                next[i] += W[l][o * a.length + i] * delta[o];
              }
            }
            if (l > 0) for (let i = 0; i < next.length; i += 1) next[i] *= 1 - a[i] * a[i];
            delta = next;
          }
        });
        this.epoch += 1;
        const t = this.epoch;
        const adam = (param, grad, m, v) => {
          for (let i = 0; i < param.length; i += 1) {
            const g = grad[i] / train.length;
            m[i] = 0.9 * m[i] + 0.1 * g;
            v[i] = 0.999 * v[i] + 0.001 * g * g;
            param[i] -= (lr * (m[i] / (1 - 0.9 ** t))) / (Math.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8);
          }
        };
        for (let l = 0; l < L; l += 1) { adam(W[l], gW[l], mW[l], vW[l]); adam(B[l], gB[l], mB[l], vB[l]); }
        this.loss = loss / train.length;
      }
      return this;
    },
    model() {
      return makeModel(K, (x, y) => Array.from(forward([(x - 0.5) * 3, (y - 0.5) * 3])[L]), { epoch: this.epoch, loss: this.loss });
    },
  };
  return trainer;
}

export function fitNeuralNetwork(train, params = {}) {
  const trainer = createMlpTrainer(train, params);
  trainer.step(int(params.epochs, 400, 1, 3000));
  return trainer.model();
}

// ============================================================================
// 12. Кластеризація: k-means, DBSCAN, ієрархічна
// ============================================================================

const dist2 = (a, b) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;

export function kMeans(points, params = {}) {
  const n = points.length;
  if (n < 2) throw new LabError("Для кластеризації потрібно щонайменше 2 точки.");
  const k = int(params.k, 3, 1, 8);
  if (k > n) throw new LabError(`k = ${k} більше за кількість точок (${n}).`);
  const rng = createRng(int(params.seed, 1, 0, 1e6));
  const maxIter = int(params.maxIter, 60, 1, 300);

  let centroids;
  if (params.init === "random") {
    centroids = shuffled(points.map((_, i) => i), rng).slice(0, k).map((i) => ({ x: points[i].x, y: points[i].y }));
  } else {
    // k-means++: кожен наступний центр обирається з імовірністю, пропорційною D²
    const first = points[Math.floor(rng() * n)];
    centroids = [{ x: first.x, y: first.y }];
    while (centroids.length < k) {
      const d = points.map((p) => Math.min(...centroids.map((c) => dist2(p, c))));
      const total = d.reduce((a, b) => a + b, 0);
      let r = rng() * total;
      let idx = 0;
      for (; idx < n - 1; idx += 1) { r -= d[idx]; if (r <= 0) break; }
      centroids.push({ x: points[idx].x, y: points[idx].y });
    }
  }

  const assign = (cs) => points.map((p) => {
    let best = 0;
    for (let c = 1; c < cs.length; c += 1) if (dist2(p, cs[c]) < dist2(p, cs[best])) best = c;
    return best;
  });

  const frames = [];
  let labels = assign(centroids);
  let converged = false;
  for (let it = 0; it < maxIter; it += 1) {
    frames.push({ centroids: centroids.map((c) => ({ ...c })), labels: [...labels] });
    const next = centroids.map((c, ci) => {
      const members = points.filter((_, i) => labels[i] === ci);
      if (!members.length) {
        // порожній кластер: переносимо центр у найвіддаленішу від своїх центрів точку
        const far = points.reduce((a, p) => (Math.min(...centroids.map((cc) => dist2(p, cc))) > Math.min(...centroids.map((cc) => dist2(a, cc))) ? p : a));
        return { x: far.x, y: far.y };
      }
      return { x: members.reduce((s, p) => s + p.x, 0) / members.length, y: members.reduce((s, p) => s + p.y, 0) / members.length };
    });
    const nextLabels = assign(next);
    const same = nextLabels.every((l, i) => l === labels[i]);
    centroids = next;
    labels = nextLabels;
    if (same) { converged = true; break; }
  }
  frames.push({ centroids: centroids.map((c) => ({ ...c })), labels: [...labels] });
  const inertia = points.reduce((s, p, i) => s + dist2(p, centroids[labels[i]]), 0);
  return { k, labels, centroids, frames, inertia, iterations: frames.length - 1, converged };
}

export function dbscan(points, params = {}) {
  const n = points.length;
  if (n < 2) throw new LabError("Для кластеризації потрібно щонайменше 2 точки.");
  const eps = num(params.eps, 0.06, 0.005, 0.5);
  const minPts = int(params.minPts, 4, 1, 30);
  const neighbors = (i) => {
    const out = [];
    for (let j = 0; j < n; j += 1) if (dist2(points[i], points[j]) <= eps * eps) out.push(j);
    return out;
  };
  const labels = new Array(n).fill(undefined);
  const core = points.map((_, i) => neighbors(i).length >= minPts); // ядрові точки: у радіусі ε є ≥ minPts сусідів
  let cluster = 0;
  for (let i = 0; i < n; i += 1) {
    if (labels[i] !== undefined) continue;
    const nb = neighbors(i);
    if (nb.length < minPts) { labels[i] = -1; continue; } // тимчасово шум
    labels[i] = cluster;
    const queue = [...nb];
    while (queue.length) {
      const j = queue.pop();
      if (labels[j] === -1) labels[j] = cluster; // прикордонна точка
      if (labels[j] !== undefined) continue;
      labels[j] = cluster;
      const nj = neighbors(j);
      if (nj.length >= minPts) queue.push(...nj);
    }
    cluster += 1;
  }
  return { labels, core, clusters: cluster, noise: labels.filter((l) => l === -1).length, eps, minPts };
}

/** Агломеративна кластеризація (формули Ланса–Вільямса): single, complete, average, ward. */
export function agglomerative(points, params = {}) {
  const n = points.length;
  if (n < 2) throw new LabError("Для кластеризації потрібно щонайменше 2 точки.");
  if (n > 200) throw new LabError("Ієрархічна кластеризація в лабораторії обмежена 200 точками.");
  const linkage = ["single", "complete", "average", "ward"].includes(params.linkage) ? params.linkage : "ward";
  const D = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i += 1) {
    for (let j = 0; j < n; j += 1) D[i][j] = linkage === "ward" ? dist2(points[i], points[j]) : Math.sqrt(dist2(points[i], points[j]));
  }
  const ids = Array.from({ length: n }, (_, i) => i);
  const size = new Array(n).fill(1);
  const active = new Array(n).fill(true);
  const merges = [];

  for (let step = 0; step < n - 1; step += 1) {
    let bi = -1; let bj = -1; let best = Infinity;
    for (let i = 0; i < n; i += 1) {
      if (!active[i]) continue;
      for (let j = i + 1; j < n; j += 1) if (active[j] && D[i][j] < best) { best = D[i][j]; bi = i; bj = j; }
    }
    const ni = size[bi]; const nj = size[bj];
    for (let k = 0; k < n; k += 1) {
      if (!active[k] || k === bi || k === bj) continue;
      const nk = size[k];
      let d;
      if (linkage === "single") d = Math.min(D[bi][k], D[bj][k]);
      else if (linkage === "complete") d = Math.max(D[bi][k], D[bj][k]);
      else if (linkage === "average") d = (ni * D[bi][k] + nj * D[bj][k]) / (ni + nj);
      else d = ((ni + nk) * D[bi][k] + (nj + nk) * D[bj][k] - nk * best) / (ni + nj + nk);
      D[bi][k] = D[k][bi] = d;
    }
    merges.push({ a: ids[bi], b: ids[bj], height: linkage === "ward" ? Math.sqrt(best) : best, size: ni + nj });
    ids[bi] = n + step;
    size[bi] = ni + nj;
    active[bj] = false;
  }
  return { n, merges, linkage };
}

/** Розрізає дендрограму на k кластерів. Мітки нумеруються за порядком першої появи. */
export function cutTree({ n, merges }, k) {
  const kk = int(k, 3, 1, n);
  const parent = Array.from({ length: 2 * n - 1 }, (_, i) => i);
  const find = (i) => { let r = i; while (parent[r] !== r) r = parent[r]; return r; };
  for (let m = 0; m < n - kk; m += 1) {
    parent[find(merges[m].a)] = n + m;
    parent[find(merges[m].b)] = n + m;
  }
  const map = new Map();
  return Array.from({ length: n }, (_, i) => {
    const root = find(i);
    if (!map.has(root)) map.set(root, map.size);
    return map.get(root);
  });
}

/** Розкладка дендрограми: порядок листків, координати вузлів і висота лінії розрізу. */
export function dendrogramLayout({ n, merges }, k) {
  const root = 2 * n - 2;
  const nodes = new Map();
  const order = [];
  const walk = (id) => {
    if (id < n) {
      nodes.set(id, { x: order.length, h: 0, leaf: id });
      order.push(id);
      return;
    }
    const m = merges[id - n];
    walk(m.a); walk(m.b);
    nodes.set(id, { x: (nodes.get(m.a).x + nodes.get(m.b).x) / 2, h: m.height, a: m.a, b: m.b, leaf: nodes.get(m.a).leaf });
  };
  // ітеративний обхід не потрібен: глибина ≤ n ≤ 200
  walk(root);
  const kk = int(k, 3, 1, n);
  const maxH = merges[merges.length - 1].height;
  let cut;
  if (kk >= n) cut = 0;
  else if (kk === 1) cut = maxH * 1.05;
  else cut = (merges[n - kk - 1].height + merges[n - kk].height) / 2;
  return { order, nodes, maxHeight: maxH, cutHeight: cut };
}

// ============================================================================
// 13. Метод головних компонент (PCA) для двовимірних даних
// ============================================================================

export function pca(points) {
  const n = points.length;
  if (n < 3) throw new LabError("Для PCA потрібно щонайменше 3 точки.");
  const mx = points.reduce((s, p) => s + p.x, 0) / n;
  const my = points.reduce((s, p) => s + p.y, 0) / n;
  let a = 0; let b = 0; let c = 0;
  for (const p of points) {
    a += (p.x - mx) ** 2;
    b += (p.x - mx) * (p.y - my);
    c += (p.y - my) ** 2;
  }
  a /= n - 1; b /= n - 1; c /= n - 1;
  const mid = (a + c) / 2;
  const rad = Math.sqrt(((a - c) / 2) ** 2 + b * b);
  const l1 = mid + rad;
  const l2 = Math.max(mid - rad, 0);
  let v1;
  if (Math.abs(b) < 1e-12) v1 = a >= c ? [1, 0] : [0, 1];
  else { const len = Math.hypot(l1 - c, b); v1 = [(l1 - c) / len, b / len]; }
  if (v1[0] < 0 || (Math.abs(v1[0]) < 1e-12 && v1[1] < 0)) v1 = [-v1[0], -v1[1]]; // стабільний знак
  const v2 = [-v1[1], v1[0]];
  const total = l1 + l2 || 1;
  return { mean: [mx, my], values: [l1, l2], vectors: [v1, v2], ratio: [l1 / total, l2 / total] };
}

/** Проєкція на першу головну компоненту: повертає точки на прямій. */
export function projectOnPc1(points, result) {
  const [mx, my] = result.mean;
  const [vx, vy] = result.vectors[0];
  return points.map((p) => {
    const t = (p.x - mx) * vx + (p.y - my) * vy;
    return { x: mx + t * vx, y: my + t * vy, t };
  });
}

// ============================================================================
// 14. Реєстр алгоритмів (id збігаються з data/algorithms.json)
// ============================================================================

export const ALGORITHMS = {
  "linear-regression": { kind: "regression", fit: fitLinearRegression },
  "logistic-regression": { kind: "classification", fit: fitLogisticRegression },
  knn: { kind: "classification", fit: fitKnn },
  "decision-tree": { kind: "classification", fit: fitDecisionTree },
  "random-forest": { kind: "classification", fit: fitRandomForest },
  "gradient-boosting": { kind: "classification", fit: fitGradientBoosting },
  svm: { kind: "classification", fit: fitSvm },
  "naive-bayes": { kind: "classification", fit: fitNaiveBayes },
  "neural-network": { kind: "classification", fit: fitNeuralNetwork, trainer: createMlpTrainer },
  "k-means": { kind: "clustering", run: kMeans },
  dbscan: { kind: "clustering", run: dbscan },
  hierarchical: { kind: "clustering", run: agglomerative },
  pca: { kind: "dimensionality", run: pca },
};
