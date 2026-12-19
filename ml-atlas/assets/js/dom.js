// Невеликі допоміжні функції для безпечної роботи з DOM.
// Увесь текст вставляється через textContent / append(string), а не innerHTML — це захищає від XSS.

export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

/** Створює елемент: el("button", { class: "...", onClick: fn, "aria-label": "..." }, "Текст", childNode) */
export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on") && typeof value === "function") {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children.flat()) {
    if (child !== null && child !== undefined && child !== false) node.append(child);
  }
  return node;
}

/** Рядок із 5 крапок для візуалізації оцінки (доступний текст — в aria-label). */
export function dots(value, label) {
  const wrap = el("span", { class: "inline-flex items-center gap-0.5", role: "img", "aria-label": `${label}: ${value} з 5` });
  for (let i = 1; i <= 5; i += 1) {
    wrap.append(
      el("span", {
        "aria-hidden": "true",
        class: `h-2 w-2 rounded-full ${i <= value ? "bg-teal-700 dark:bg-teal-400" : "bg-stone-300 dark:bg-stone-700"}`,
      })
    );
  }
  return wrap;
}

export function showError(container, message, onRetry) {
  container.replaceChildren(
    el(
      "div",
      { role: "alert", class: "rounded-xl border border-red-300 bg-red-50 p-4 text-red-900 dark:border-red-900 dark:bg-red-950 dark:text-red-100" },
      el("p", { class: "font-semibold" }, "Не вдалося завантажити дані"),
      el("p", { class: "mt-1 text-sm" }, message),
      onRetry &&
        el(
          "button",
          { type: "button", class: "mt-3 rounded-lg bg-red-800 px-3 py-1.5 text-sm font-medium text-white hover:bg-red-900 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-800", onClick: onRetry },
          "Спробувати ще раз"
        )
    )
  );
}
