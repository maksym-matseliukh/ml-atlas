// Головна сторінка: лічильник алгоритмів та карусель Swiper з обраними алгоритмами.
import { loadAlgorithms, TASK_LABELS } from "./data.js";
import { el, $, showError } from "./dom.js";

const FEATURED = ["linear-regression", "knn", "decision-tree", "random-forest", "k-means", "pca"];

function slide(algorithm) {
  return el(
    "div",
    { class: "swiper-slide !h-auto" },
    el(
      "article",
      { class: "flex h-full flex-col rounded-2xl border border-stone-200 bg-white p-5 dark:border-stone-800 dark:bg-stone-900" },
      el("p", { class: "text-xs font-semibold uppercase tracking-wide text-teal-800 dark:text-teal-300" }, algorithm.group),
      el("h3", { class: "mt-2 font-serif text-xl font-bold" }, algorithm.name),
      el("p", { class: "text-sm text-stone-600 dark:text-stone-400" }, algorithm.nameEn),
      el("p", { class: "mt-3 flex-1 text-stone-700 dark:text-stone-300" }, algorithm.summary),
      el(
        "p",
        { class: "mt-3 text-sm text-stone-600 dark:text-stone-400" },
        algorithm.tasks.map((t) => TASK_LABELS[t]).join(" · ")
      ),
      el(
        "a",
        {
          href: `catalog.html#${algorithm.id}`,
          class: "mt-4 inline-flex items-center font-medium text-teal-800 underline-offset-4 hover:underline focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-teal-700 dark:text-teal-300",
        },
        "Докладніше",
        el("span", { class: "sr-only" }, `: ${algorithm.name}`),
        el("span", { "aria-hidden": "true", class: "ml-1" }, "→")
      )
    )
  );
}

async function init() {
  const wrapper = $("#featured-slides");
  const holder = $("#featured-holder");
  if (!wrapper || !holder) return;

  try {
    const algorithms = await loadAlgorithms();

    document.querySelectorAll("[data-count='algorithms']").forEach((n) => {
      n.textContent = String(algorithms.length);
    });

    const featured = FEATURED.map((id) => algorithms.find((a) => a.id === id)).filter(Boolean);
    wrapper.replaceChildren(...featured.map(slide));

    if (typeof window.Swiper === "function") {
      new window.Swiper("#featured-swiper", {
        slidesPerView: 1,
        spaceBetween: 16,
        breakpoints: { 768: { slidesPerView: 2 }, 1100: { slidesPerView: 3 } },
        navigation: { nextEl: "#featured-next", prevEl: "#featured-prev" },
        pagination: { el: "#featured-pagination", clickable: true },
        a11y: { prevSlideMessage: "Попередній алгоритм", nextSlideMessage: "Наступний алгоритм" },
      });
    } else {
      // CDN недоступний: показуємо картки звичайною сіткою
      wrapper.className = "grid gap-4 md:grid-cols-2 lg:grid-cols-3";
      $("#featured-controls")?.classList.add("hidden");
    }
  } catch (error) {
    showError(holder, error.message, init);
  }
}

init();
