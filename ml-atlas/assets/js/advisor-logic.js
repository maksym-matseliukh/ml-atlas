// Логіка підбору алгоритму ML. Чисті функції без DOM — їх легко тестувати.

export const TASKS = {
  classification: "Передбачити категорію (клас)",
  regression: "Передбачити число",
  clustering: "Знайти групи у даних без міток",
  dimensionality: "Зменшити кількість ознак",
};

export const LIMITS = {
  rows: { min: 10, max: 1_000_000_000 },
  features: { min: 1, max: 100_000 },
  priority: { min: 1, max: 5 },
};

const HIGH_DIM_THRESHOLD = 50;
const LARGE_DATA_THRESHOLD = 100_000;

/**
 * Перетворює текст з поля вводу на ціле число.
 * Повертає NaN, якщо рядок порожній або містить зайві символи ("12abc", "1e3", "3.5").
 */
export function parseInteger(value) {
  const text = String(value ?? "").trim().replace(/[\s_]/g, "");
  if (!/^\d+$/.test(text)) return NaN;
  return Number(text);
}

/**
 * Перевіряє введені користувачем параметри.
 * Повертає { valid, errors, values } — errors містить повідомлення по полях.
 */
export function validateInput(raw) {
  const errors = {};
  const values = {};

  if (!Object.hasOwn(TASKS, raw.task)) {
    errors.task = "Оберіть тип задачі зі списку.";
  } else {
    values.task = raw.task;
  }

  const rows = parseInteger(raw.rows);
  if (Number.isNaN(rows)) {
    errors.rows = "Введіть кількість рядків цілим числом, наприклад 5000.";
  } else if (rows < LIMITS.rows.min) {
    errors.rows = `Замало даних: потрібно щонайменше ${LIMITS.rows.min} рядків.`;
  } else if (rows > LIMITS.rows.max) {
    errors.rows = "Занадто велике значення. Введіть реалістичну кількість рядків.";
  } else {
    values.rows = rows;
  }

  const features = parseInteger(raw.features);
  if (Number.isNaN(features)) {
    errors.features = "Введіть кількість ознак цілим числом, наприклад 12.";
  } else if (features < LIMITS.features.min || features > LIMITS.features.max) {
    errors.features = `Кількість ознак має бути від ${LIMITS.features.min} до ${LIMITS.features.max}.`;
  } else {
    values.features = features;
  }

  for (const key of ["interpretability", "speed"]) {
    const n = parseInteger(raw[key]);
    if (Number.isNaN(n) || n < LIMITS.priority.min || n > LIMITS.priority.max) {
      errors[key] = "Оберіть значення від 1 до 5.";
    } else {
      values[key] = n;
    }
  }

  if (!["yes", "no", "unknown"].includes(raw.nonlinear)) {
    errors.nonlinear = "Оберіть один із варіантів.";
  } else {
    values.nonlinear = raw.nonlinear;
  }

  return { valid: Object.keys(errors).length === 0, errors, values };
}

const NEUTRAL = 0.6;

/**
 * Змішує нейтральну оцінку з реальною залежно від пріоритету (1–5).
 * Пріоритет 1 → завжди NEUTRAL; пріоритет 5 → повністю реальне значення.
 */
export function blendByPriority(priority, value) {
  const p = (priority - 1) / 4;
  return (1 - p) * NEUTRAL + p * value;
}

/** Наскільки обсяг даних підходить алгоритму: 1 — ідеально, <1 — гірше. */
export function sizeFit(rows, minRows, maxRows) {
  if (rows < minRows) return rows / minRows;
  if (maxRows !== null && rows > maxRows) return maxRows / rows;
  return 1;
}

/** Оцінка відповідності алгоритму вимогам (0–100) разом з поясненнями. */
export function scoreAlgorithm(algorithm, input) {
  const reasons = [];
  const warnings = [];
  const parts = []; // [вага, значення 0..1]

  // 1. Обсяг даних
  const fit = sizeFit(input.rows, algorithm.minRows, algorithm.maxRows);
  parts.push([3, fit]);
  if (fit === 1) {
    reasons.push("Обсяг даних підходить для цього алгоритму.");
  } else if (input.rows < algorithm.minRows) {
    warnings.push(`Даних замало: рекомендовано від ${algorithm.minRows} рядків.`);
  } else {
    warnings.push(
      `Алгоритм повільний або неефективний на таких обсягах (практична межа — близько ${algorithm.maxRows.toLocaleString("uk-UA")} рядків).`
    );
  }

  // 2. Нелінійність
  let nonlinearFit;
  if (input.nonlinear === "yes") {
    nonlinearFit = algorithm.scores.flexibility / 5;
    if (algorithm.nonlinear) reasons.push("Здатний моделювати нелінійні залежності.");
    else warnings.push("Лінійний алгоритм: може не вловити складні залежності.");
  } else if (input.nonlinear === "no") {
    nonlinearFit = 1 - (algorithm.scores.flexibility - 1) / 8;
    if (!algorithm.nonlinear) reasons.push("Для простих залежностей достатньо простої моделі.");
  } else {
    nonlinearFit = 0.6;
  }
  parts.push([2, nonlinearFit]);

  // 3. Інтерпретованість: чим вищий пріоритет, тим більше значення залежить від алгоритму;
  //    при пріоритеті 1 усі алгоритми отримують однакову нейтральну оцінку
  parts.push([2, blendByPriority(input.interpretability, algorithm.scores.interpretability / 5)]);
  if (input.interpretability >= 4) {
    if (algorithm.scores.interpretability >= 4) reasons.push("Результат легко пояснити.");
    else warnings.push("Складно пояснити, чому модель дала саме такий результат.");
  }

  // 4. Швидкість (на великих даних враховуємо масштабованість)
  const speedScore =
    input.rows >= LARGE_DATA_THRESHOLD
      ? (algorithm.scores.speed + algorithm.scores.scalability) / 2
      : algorithm.scores.speed;
  parts.push([2, blendByPriority(input.speed, speedScore / 5)]);
  if (input.speed >= 4) {
    if (speedScore >= 4) reasons.push("Швидко навчається та працює.");
    else warnings.push("Може вимагати багато часу на навчання або передбачення.");
  }

  // 5. Багато ознак
  if (input.features > HIGH_DIM_THRESHOLD) {
    parts.push([1.5, algorithm.highDimOk ? 1 : 0.35]);
    if (!algorithm.highDimOk) {
      warnings.push(
        "Погано працює, коли ознак багато («прокляття розмірності»). Спершу застосуйте PCA або відберіть ознаки."
      );
    }
  }

  const totalWeight = parts.reduce((sum, [w]) => sum + w, 0);
  const weighted = parts.reduce((sum, [w, v]) => sum + w * v, 0);
  const score = Math.round((weighted / totalWeight) * 100);

  return { algorithm, score, reasons, warnings };
}

/** Повертає відсортований за збігом список алгоритмів, що вирішують задачу. */
export function recommend(algorithms, rawInput) {
  const check = validateInput(rawInput);
  if (!check.valid) {
    const error = new Error("Невалідні вхідні дані");
    error.fieldErrors = check.errors;
    throw error;
  }
  const { values } = check;
  return algorithms
    .filter((a) => a.tasks.includes(values.task))
    .map((a) => scoreAlgorithm(a, values))
    .sort((x, y) => y.score - x.score || x.algorithm.name.localeCompare(y.algorithm.name, "uk"));
}
