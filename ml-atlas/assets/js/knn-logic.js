// Логіка інтерактивної k-NN лабораторії. Чисті функції без DOM.
// Усі координати нормалізовані: x, y ∈ [0, 1].

export class KnnError extends Error {
  constructor(message) {
    super(message);
    this.name = "KnnError";
  }
}

export const CLASS_NAMES = ["Клас A", "Клас B", "Клас C"];
export const METRICS = {
  euclidean: (a, b) => Math.hypot(a.x - b.x, a.y - b.y),
  manhattan: (a, b) => Math.abs(a.x - b.x) + Math.abs(a.y - b.y),
};
export const METRIC_NAMES = {
  euclidean: "Евклідова відстань",
  manhattan: "Манхеттенська відстань",
};

const EPSILON = 1e-9;

function isValidPoint(p) {
  return p && Number.isFinite(p.x) && Number.isFinite(p.y);
}

/** Перевіряє k: ціле число від 1 до кількості точок. */
export function validateK(k, pointCount) {
  if (!Number.isInteger(k) || k < 1) {
    throw new KnnError("k має бути цілим числом, не меншим за 1.");
  }
  if (pointCount === 0) {
    throw new KnnError("Додайте хоча б одну точку навчальної вибірки.");
  }
  if (k > pointCount) {
    throw new KnnError(`k = ${k} більше за кількість точок (${pointCount}). Зменште k або додайте точки.`);
  }
}

/**
 * Класифікує точку query за навчальною вибіркою points.
 * Повертає { label, neighbors, votes, confidence }.
 * Нічия вирішується на користь класу, чий найближчий сусід розташований ближче.
 */
export function classify(points, query, { k = 3, metric = "euclidean", weighted = false } = {}) {
  if (!isValidPoint(query)) throw new KnnError("Координати точки мають бути скінченними числами.");
  if (!Object.hasOwn(METRICS, metric)) throw new KnnError(`Невідома метрика: ${metric}.`);
  validateK(k, points.length);

  const distance = METRICS[metric];
  const neighbors = points
    .map((point, index) => ({ point, index, distance: distance(point, query) }))
    .sort((a, b) => a.distance - b.distance || a.index - b.index)
    .slice(0, k);

  const votes = {};
  for (const n of neighbors) {
    const weight = weighted ? 1 / (n.distance + EPSILON) : 1;
    votes[n.point.label] = (votes[n.point.label] ?? 0) + weight;
  }

  const best = Math.max(...Object.values(votes));
  // Кандидати — класи з максимальною кількістю голосів; сусіди вже відсортовані за відстанню
  const tied = new Set(
    Object.entries(votes)
      .filter(([, v]) => Math.abs(v - best) < 1e-12)
      .map(([label]) => Number(label))
  );
  const winner = neighbors.find((n) => tied.has(n.point.label)).point.label;
  const total = Object.values(votes).reduce((s, v) => s + v, 0);

  return { label: winner, neighbors, votes, confidence: votes[winner] / total };
}

/** Точність за методом leave-one-out: кожну точку класифікуємо за всіма іншими. */
export function leaveOneOutAccuracy(points, options = {}) {
  if (points.length < 2) return null;
  const k = Math.min(options.k ?? 3, points.length - 1);
  let correct = 0;
  points.forEach((point, i) => {
    const rest = points.filter((_, j) => j !== i);
    if (classify(rest, point, { ...options, k }).label === point.label) correct += 1;
  });
  return correct / points.length;
}

/** Мітки для сітки cols×rows — використовується для малювання областей рішень. */
export function classifyGrid(points, cols, rows, options = {}) {
  if (!points.length) return [];
  const k = Math.min(options.k ?? 3, points.length);
  const grid = [];
  for (let r = 0; r < rows; r += 1) {
    const line = [];
    for (let c = 0; c < cols; c += 1) {
      const query = { x: (c + 0.5) / cols, y: (r + 0.5) / rows };
      line.push(classify(points, query, { ...options, k }).label);
    }
    grid.push(line);
  }
  return grid;
}

// ---------- Генерація навчальних наборів ----------

/** Детермінований генератор випадкових чисел (mulberry32). */
export function createRng(seed = 1) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng) {
  const u = Math.max(rng(), EPSILON);
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

const clamp01 = (v) => Math.min(0.98, Math.max(0.02, v));

export const DATASETS = {
  blobs: "Три гуртки",
  xor: "XOR (діагональні квадрати)",
  circles: "Кільце та ядро",
  moons: "Два півмісяці",
};

export const DATASET_LIMITS = { min: 6, max: 300 };

export function makeDataset(name, count = 60, seed = 7) {
  if (!Object.hasOwn(DATASETS, name)) throw new KnnError(`Невідомий набір даних: ${name}.`);
  if (!Number.isInteger(count) || count < DATASET_LIMITS.min || count > DATASET_LIMITS.max) {
    throw new KnnError(`Кількість точок має бути цілим числом від ${DATASET_LIMITS.min} до ${DATASET_LIMITS.max}.`);
  }
  const rng = createRng(seed);
  const pts = [];

  for (let i = 0; i < count; i += 1) {
    if (name === "blobs") {
      const centers = [[0.25, 0.3], [0.72, 0.28], [0.5, 0.75]];
      const label = i % 3;
      pts.push({
        x: clamp01(centers[label][0] + gaussian(rng) * 0.08),
        y: clamp01(centers[label][1] + gaussian(rng) * 0.08),
        label,
      });
    } else if (name === "xor") {
      const label = i % 2;
      const qx = rng() < 0.5 ? 0 : 1;
      const qy = label === 0 ? qx : 1 - qx;
      pts.push({
        x: clamp01(0.27 + qx * 0.46 + gaussian(rng) * 0.07),
        y: clamp01(0.27 + qy * 0.46 + gaussian(rng) * 0.07),
        label,
      });
    } else if (name === "circles") {
      const label = i % 2;
      const angle = rng() * 2 * Math.PI;
      const radius = (label === 0 ? 0.12 : 0.34) + gaussian(rng) * 0.03;
      pts.push({
        x: clamp01(0.5 + Math.cos(angle) * radius),
        y: clamp01(0.5 + Math.sin(angle) * radius),
        label,
      });
    } else {
      const label = i % 2;
      const t = rng() * Math.PI;
      const x = label === 0 ? Math.cos(t) : 1 - Math.cos(t);
      const y = label === 0 ? Math.sin(t) : 0.5 - Math.sin(t);
      pts.push({
        x: clamp01(0.3 + x * 0.22 + gaussian(rng) * 0.035),
        y: clamp01(0.35 + y * 0.35 + gaussian(rng) * 0.035),
        label,
      });
    }
  }
  return pts;
}
