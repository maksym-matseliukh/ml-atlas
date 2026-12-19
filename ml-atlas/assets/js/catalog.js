// Каталог алгоритмів: пошук, фільтри, сортування, модальне вікно з деталями та радар-діаграмою (Chart.js).
import { loadAlgorithms, TASK_LABELS } from "./data.js";
import { el, $, $$, dots, showError } from "./dom.js";

const SCORE_LABELS = {
  speed: "Швидкість",
  interpretability: "Інтерпретованість",
  scalability: "Масштабованість",
  flexibility: "Гнучкість",
};
const LEVEL_ORDER = { "Початківець": 0, "Середній": 1, "Просунутий": 2 };

const state = { query: "", task: "all", onlyClear: false, sort: "name" };
let algorithms = [];
let chart = null;
let lastFocused = null;

const grid = $("#catalog-grid");
const status = $("#catalog-status");
const dialog = $("#algo-dialog");

// ---------- Фільтрація та сортування ----------

export function applyFilters(list, { query, task, onlyClear, sort }) {
  const q = query.trim().toLowerCase();
  const result = list.filter((a) => {
    if (task !== "all" && !a.tasks.includes(task)) return false;
    if (onlyClear && a.scores.interpretability < 4) return false;
    if (!q) return true;
    const haystack = [a.name, a.nameEn, a.group, a.summary, ...a.useCases].join(" ").toLowerCase();
    return haystack.includes(q);
  });
  const sorters = {
    name: (x, y) => x.name.localeCompare(y.name, "uk"),
    speed: (x, y) => y.scores.speed - x.scores.speed || x.name.localeCompare(y.name, "uk"),
    interpretability: (x, y) => y.scores.interpretability - x.scores.interpretability || x.name.localeCompare(y.name, "uk"),
    level: (x, y) => LEVEL_ORDER[x.level] - LEVEL_ORDER[y.level] || x.name.localeCompare(y.name, "uk"),
  };
  return result.sort(sorters[sort] ?? sorters.name);
}

function card(a) {
  return el(
    "li",
    {},
    el(
      "article",
      { class: "flex h-full flex-col rounded-2xl border border-stone-200 bg-white p-5 shadow-sm dark:border-stone-800 dark:bg-stone-900" },
      el(
        "div",
        { class: "flex flex-wrap items-center gap-2 text-xs font-medium" },
        el("span", { class: "rounded-full bg-teal-100 px-2.5 py-1 text-teal-900 dark:bg-teal-950 dark:text-teal-200" }, a.group),
        el("span", { class: "rounded-full bg-stone-100 px-2.5 py-1 text-stone-800 dark:bg-stone-800 dark:text-stone-200" }, a.level)
      ),
      el("h3", { class: "mt-3 font-serif text-xl font-bold" }, a.name),
      el("p", { class: "text-sm text-stone-600 dark:text-stone-400" }, a.nameEn),
      el("p", { class: "mt-3 flex-1 text-stone-700 dark:text-stone-300" }, a.summary),
      el(
        "dl",
        { class: "mt-4 grid grid-cols-[auto_1fr] items-center gap-x-3 gap-y-1 text-sm" },
        el("dt", { class: "text-stone-600 dark:text-stone-400" }, "Швидкість"),
        el("dd", {}, dots(a.scores.speed, "Швидкість")),
        el("dt", { class: "text-stone-600 dark:text-stone-400" }, "Інтерпретованість"),
        el("dd", {}, dots(a.scores.interpretability, "Інтерпретованість"))
      ),
      el(
        "button",
        {
          type: "button",
          class: "mt-5 rounded-lg border border-teal-700 px-4 py-2 font-medium text-teal-800 hover:bg-teal-50 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-teal-700 dark:border-teal-400 dark:text-teal-300 dark:hover:bg-teal-950",
          onClick: (event) => openDialog(a.id, event.currentTarget),
        },
        "Докладніше",
        el("span", { class: "sr-only" }, `: ${a.name}`)
      )
    )
  );
}

function render() {
  const list = applyFilters(algorithms, state);
  if (list.length === 0) {
    grid.replaceChildren(
      el(
        "li",
        { class: "col-span-full rounded-2xl border border-dashed border-stone-400 p-8 text-center dark:border-stone-600" },
        el("p", { class: "font-semibold" }, "Нічого не знайдено"),
        el("p", { class: "mt-1 text-stone-600 dark:text-stone-400" }, "Спробуйте змінити запит або скинути фільтри."),
        el(
          "button",
          { type: "button", class: "mt-4 rounded-lg bg-teal-700 px-4 py-2 font-medium text-white hover:bg-teal-800 dark:bg-teal-400 dark:text-stone-950 dark:hover:bg-teal-300", onClick: resetFilters },
          "Скинути фільтри"
        )
      )
    );
  } else {
    grid.replaceChildren(...list.map(card));
  }
  status.textContent = list.length === 0 ? "Алгоритмів не знайдено." : `Знайдено алгоритмів: ${list.length} із ${algorithms.length}.`;
}

function syncChips() {
  $$("[data-task]").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.task === state.task)));
}

function resetFilters() {
  Object.assign(state, { query: "", task: "all", onlyClear: false, sort: "name" });
  $("#search").value = "";
  $("#only-clear").checked = false;
  $("#sort").value = "name";
  syncChips();
  render();
}

// ---------- Модальне вікно ----------

function list(items, label) {
  return el(
    "div",
    {},
    el("h4", { class: "font-semibold" }, label),
    el("ul", { class: "mt-1 list-disc space-y-1 pl-5 text-stone-700 dark:text-stone-300" }, items.map((t) => el("li", {}, t)))
  );
}

function themeColors() {
  const dark = document.documentElement.classList.contains("dark");
  return {
    line: dark ? "#2dd4bf" : "#0f766e",
    fill: dark ? "rgba(45,212,191,0.25)" : "rgba(15,118,110,0.2)",
    text: dark ? "#e7e5e4" : "#292524",
    grid: dark ? "rgba(231,229,228,0.2)" : "rgba(41,37,36,0.2)",
  };
}

function drawRadar(canvas, a) {
  chart?.destroy();
  chart = null;
  if (typeof window.Chart !== "function") {
    canvas.parentElement.classList.add("hidden"); // залишається текстовий список оцінок
    return;
  }
  const c = themeColors();
  chart = new window.Chart(canvas, {
    type: "radar",
    data: {
      labels: Object.values(SCORE_LABELS),
      datasets: [
        {
          label: a.name,
          data: Object.keys(SCORE_LABELS).map((k) => a.scores[k]),
          borderColor: c.line,
          backgroundColor: c.fill,
          pointBackgroundColor: c.line,
          borderWidth: 2,
        },
      ],
    },
    options: {
      responsive: true,
      scales: {
        r: {
          min: 0,
          max: 5,
          ticks: { stepSize: 1, color: c.text, backdropColor: "transparent" },
          grid: { color: c.grid },
          angleLines: { color: c.grid },
          pointLabels: { color: c.text, font: { size: 12 } },
        },
      },
      plugins: { legend: { display: false } },
    },
  });
}

function openDialog(id, trigger) {
  const a = algorithms.find((x) => x.id === id);
  if (!a) return;
  lastFocused = trigger ?? document.activeElement;

  $("#dialog-title").textContent = a.name;
  $("#dialog-subtitle").textContent = `${a.nameEn} · ${a.tasks.map((t) => TASK_LABELS[t]).join(", ")}`;

  const scoreList = el(
    "ul",
    { class: "space-y-2 text-sm" },
    Object.entries(SCORE_LABELS).map(([key, label]) =>
      el("li", { class: "flex items-center justify-between gap-3" }, el("span", {}, label), dots(a.scores[key], label))
    )
  );

  $("#dialog-body").replaceChildren(
    el("p", { class: "text-lg text-stone-800 dark:text-stone-200" }, a.summary),
    el("h4", { class: "mt-5 font-semibold" }, "Як це працює"),
    el("p", { class: "mt-1 text-stone-700 dark:text-stone-300" }, a.howItWorks),
    el("div", { class: "mt-5 grid gap-5 sm:grid-cols-2" }, list(a.pros, "Переваги"), list(a.cons, "Обмеження")),
    el("div", { class: "mt-5" }, list(a.useCases, "Де застосовують")),
    el(
      "div",
      { class: "mt-5 grid items-center gap-5 sm:grid-cols-2" },
      el("div", {}, el("h4", { class: "mb-2 font-semibold" }, "Профіль алгоритму"), scoreList),
      el("div", { "aria-hidden": "true", class: "mx-auto w-full max-w-xs" }, el("canvas", { id: "radar" }))
    ),
    el(
      "dl",
      { class: "mt-5 space-y-1 text-sm text-stone-700 dark:text-stone-300" },
      el("div", {}, el("dt", { class: "inline font-semibold" }, "Складність: "), el("dd", { class: "inline" }, a.complexity)),
      el("div", {}, el("dt", { class: "inline font-semibold" }, "scikit-learn: "), el("dd", { class: "inline" }, el("code", { class: "rounded bg-stone-100 px-1.5 py-0.5 dark:bg-stone-800" }, a.sklearn)))
    ),
    el(
      "a",
      {
        href: `lab.html#${a.id}`,
        class: "mt-5 inline-flex items-center justify-center rounded-lg bg-teal-700 px-5 py-2.5 font-semibold text-white hover:bg-teal-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-teal-700 dark:focus-visible:outline-teal-300 dark:bg-teal-400 dark:text-stone-950 dark:hover:bg-teal-300",
      },
      "Спробувати в лабораторії та Python-код →"
    )
  );

  if (!dialog.open) dialog.showModal();
  document.body.classList.add("overflow-hidden");
  drawRadar($("#radar"), a);
  history.replaceState(null, "", `#${a.id}`);
}

function closeDialog() {
  chart?.destroy();
  chart = null;
  document.body.classList.remove("overflow-hidden");
  if (location.hash) history.replaceState(null, "", location.pathname + location.search);
  lastFocused?.focus?.();
}

function openFromHash() {
  const id = decodeURIComponent(location.hash.slice(1));
  if (id && algorithms.some((a) => a.id === id)) openDialog(id, null);
}

// ---------- Ініціалізація ----------

function bindControls() {
  $("#search").addEventListener("input", (e) => {
    state.query = e.target.value;
    render();
  });
  $("#sort").addEventListener("change", (e) => {
    state.sort = e.target.value;
    render();
  });
  $("#only-clear").addEventListener("change", (e) => {
    state.onlyClear = e.target.checked;
    render();
  });
  $$("[data-task]").forEach((button) =>
    button.addEventListener("click", () => {
      state.task = button.dataset.task;
      syncChips();
      render();
    })
  );
  $("#reset-filters").addEventListener("click", resetFilters);
  $("#dialog-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", closeDialog);
  // Клік по затемненню (за межами вмісту) закриває вікно
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close();
  });
  // Графік має кольори поточної теми — після перемикання перемальовуємо
  new MutationObserver(() => {
    if (dialog.open) {
      const a = algorithms.find((x) => x.id === location.hash.slice(1));
      if (a) drawRadar($("#radar"), a);
    }
  }).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  window.addEventListener("hashchange", openFromHash);
}

async function init() {
  status.textContent = "Завантаження…";
  try {
    algorithms = await loadAlgorithms();
    bindControls();
    syncChips();
    render();
    openFromHash();
  } catch (error) {
    status.textContent = "";
    showError(grid.parentElement, error.message, () => location.reload());
  }
}

init();
