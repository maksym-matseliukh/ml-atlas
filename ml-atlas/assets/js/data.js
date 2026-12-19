// Асинхронне завантаження даних із data/*.json та текстових прикладів коду.

export const TASK_LABELS = {
  classification: "Класифікація",
  regression: "Регресія",
  clustering: "Кластеризація",
  dimensionality: "Зменшення розмірності",
};

const FILE_HINT = "Якщо ви відкрили сторінку як файл (file://), запустіть локальний сервер: npm run serve.";

async function fetchResource(path, kind) {
  let response;
  try {
    response = await fetch(path, { headers: { Accept: kind === "json" ? "application/json" : "text/plain" } });
  } catch {
    throw new Error(`Мережева помилка. ${FILE_HINT}`);
  }
  if (!response.ok) throw new Error(`Сервер відповів зі статусом ${response.status} для ${path}.`);
  if (kind === "text") return response.text();
  try {
    return await response.json();
  } catch {
    throw new Error(`Файл ${path} пошкоджений (некоректний JSON).`);
  }
}

let cache = null;

export async function loadAlgorithms() {
  if (cache) return cache;
  const json = await fetchResource("data/algorithms.json", "json");
  if (!Array.isArray(json?.algorithms) || json.algorithms.length === 0) {
    throw new Error("Файл даних має неочікуваний формат.");
  }
  cache = json.algorithms;
  return cache;
}

let labCache = null;

/** Опис лабораторії: порядок алгоритмів, параметри, підказки (data/lab.json). */
export async function loadLab() {
  if (labCache) return labCache;
  const json = await fetchResource("data/lab.json", "json");
  if (!Array.isArray(json?.order) || typeof json?.algorithms !== "object" || json.algorithms === null) {
    throw new Error("Файл data/lab.json має неочікуваний формат.");
  }
  labCache = json;
  return labCache;
}

const codeCache = new Map();

/** Python-приклад для алгоритму: data/examples/<id>.py */
export async function loadExample(id) {
  if (!/^[a-z0-9-]+$/.test(id)) throw new Error("Некоректний ідентифікатор алгоритму.");
  if (codeCache.has(id)) return codeCache.get(id);
  const text = await fetchResource(`data/examples/${id}.py`, "text");
  codeCache.set(id, text);
  return text;
}
