// Інтерактивний підбір алгоритму: форма → валідація → рейтинг з поясненнями.
import { loadAlgorithms } from "./data.js";
import { recommend, validateInput, TASKS } from "./advisor-logic.js";
import { el, $, $$, showError } from "./dom.js";

const PRESETS = {
  churn: { task: "classification", rows: "20000", features: "25", interpretability: 4, speed: 3, nonlinear: "unknown" },
  housing: { task: "regression", rows: "3000", features: "12", interpretability: 4, speed: 3, nonlinear: "yes" },
  segments: { task: "clustering", rows: "8000", features: "6", interpretability: 3, speed: 4, nonlinear: "no" },
  images: { task: "classification", rows: "500000", features: "784", interpretability: 1, speed: 2, nonlinear: "yes" },
};

const form = $("#advisor-form");
const results = $("#advisor-results");
let algorithms = [];

function readForm() {
  const data = new FormData(form);
  return Object.fromEntries(["task", "rows", "features", "interpretability", "speed", "nonlinear"].map((k) => [k, data.get(k) ?? ""]));
}

function writeForm(values) {
  for (const [key, value] of Object.entries(values)) {
    if (key === "nonlinear") {
      const radio = form.querySelector(`input[name="nonlinear"][value="${value}"]`);
      if (radio) radio.checked = true;
    } else {
      const field = form.elements[key];
      if (field) field.value = String(value);
    }
  }
  syncOutputs();
}

function syncOutputs() {
  for (const key of ["interpretability", "speed"]) {
    $(`#${key}-value`).textContent = form.elements[key].value;
  }
}

function setFieldError(name, message) {
  const field = name === "nonlinear" ? $("#nonlinear-group") : form.elements[name];
  const errorEl = $(`#${name}-error`);
  if (!errorEl) return;
  errorEl.textContent = message ?? "";
  errorEl.classList.toggle("hidden", !message);
  if (name !== "nonlinear" && field) field.setAttribute("aria-invalid", message ? "true" : "false");
}

function clearErrors() {
  for (const name of ["task", "rows", "features", "interpretability", "speed", "nonlinear"]) setFieldError(name, "");
}

function resultCard(item, rank) {
  const { algorithm: a, score, reasons, warnings } = item;
  const top = rank === 0;
  return el(
    "li",
    {},
    el(
      "article",
      {
        class: `rounded-2xl border p-5 ${top ? "border-teal-700 bg-teal-50 dark:border-teal-400 dark:bg-teal-950/40" : "border-stone-200 bg-white dark:border-stone-800 dark:bg-stone-900"}`,
      },
      el(
        "div",
        { class: "flex flex-wrap items-start justify-between gap-3" },
        el(
          "div",
          {},
          top && el("p", { class: "text-xs font-bold uppercase tracking-wide text-teal-800 dark:text-teal-300" }, "Найкращий збіг"),
          el("h3", { class: "font-serif text-xl font-bold" }, `${rank + 1}. ${a.name}`),
          el("p", { class: "text-sm text-stone-600 dark:text-stone-400" }, a.nameEn)
        ),
        el("p", { class: "text-2xl font-bold tabular-nums" }, `${score}%`, el("span", { class: "sr-only" }, " відповідності"))
      ),
      el(
        "div",
        {
          role: "meter",
          "aria-label": `Відповідність: ${a.name}`,
          "aria-valuemin": "0",
          "aria-valuemax": "100",
          "aria-valuenow": String(score),
          class: "mt-3 h-2 overflow-hidden rounded-full bg-stone-200 dark:bg-stone-700",
        },
        el("div", { class: "h-full rounded-full bg-teal-700 dark:bg-teal-400", style: `width:${score}%` })
      ),
      reasons.length > 0 &&
        el(
          "div",
          { class: "mt-4" },
          el("h4", { class: "text-sm font-semibold" }, "Чому підходить"),
          el("ul", { class: "mt-1 list-disc space-y-1 pl-5 text-sm text-stone-700 dark:text-stone-300" }, reasons.map((r) => el("li", {}, r)))
        ),
      warnings.length > 0 &&
        el(
          "div",
          { class: "mt-3" },
          el("h4", { class: "text-sm font-semibold" }, "На що зважити"),
          el("ul", { class: "mt-1 list-disc space-y-1 pl-5 text-sm text-stone-700 dark:text-stone-300" }, warnings.map((w) => el("li", {}, w)))
        ),
      el(
        "a",
        {
          href: `catalog.html#${a.id}`,
          class: "mt-4 inline-block text-sm font-medium text-teal-800 underline underline-offset-4 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-teal-700 dark:text-teal-300",
        },
        "Відкрити в каталозі",
        el("span", { class: "sr-only" }, `: ${a.name}`)
      )
    )
  );
}

function onSubmit(event) {
  event.preventDefault();
  clearErrors();

  const raw = readForm();
  const check = validateInput(raw);
  if (!check.valid) {
    for (const [name, message] of Object.entries(check.errors)) setFieldError(name, message);
    const first = Object.keys(check.errors)[0];
    (first === "nonlinear" ? form.querySelector('input[name="nonlinear"]') : form.elements[first])?.focus();
    results.replaceChildren(
      el("p", { role: "alert", class: "rounded-xl border border-red-300 bg-red-50 p-4 text-red-900 dark:border-red-900 dark:bg-red-950 dark:text-red-100" }, "Виправте виділені поля, і ми підберемо алгоритм.")
    );
    return;
  }

  const ranked = recommend(algorithms, raw);
  const { values } = check;
  results.replaceChildren(
    el(
      "p",
      { class: "mb-4 text-stone-700 dark:text-stone-300" },
      `Задача: ${TASKS[values.task].toLowerCase()}; ${values.rows.toLocaleString("uk-UA")} рядків; ${values.features.toLocaleString("uk-UA")} ознак.`
    ),
    el("ol", { class: "space-y-4" }, ranked.map(resultCard))
  );
  results.focus();
}

function onReset() {
  // Дочекаємося, поки браузер скине значення, потім оновлюємо підписи
  setTimeout(() => {
    syncOutputs();
    clearErrors();
    results.replaceChildren(el("p", { class: "text-stone-600 dark:text-stone-400" }, "Заповніть форму й натисніть «Підібрати алгоритм»."));
  }, 0);
}

async function init() {
  form.addEventListener("submit", onSubmit);
  form.addEventListener("reset", onReset);
  form.addEventListener("input", syncOutputs);
  $$("[data-preset]").forEach((button) =>
    button.addEventListener("click", () => {
      clearErrors();
      writeForm(PRESETS[button.dataset.preset]);
    })
  );
  syncOutputs();

  try {
    algorithms = await loadAlgorithms();
  } catch (error) {
    $("#advisor-submit").disabled = true;
    showError(results, error.message, () => location.reload());
  }
}

init();
