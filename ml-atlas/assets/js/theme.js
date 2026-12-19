// Перемикач світлої/темної теми зі збереженням вибору в localStorage.
const STORAGE_KEY = "ml-atlas-theme";

export function getStoredTheme() {
  try {
    const value = localStorage.getItem(STORAGE_KEY);
    return value === "dark" || value === "light" ? value : null;
  } catch {
    return null;
  }
}

export function currentTheme() {
  return document.documentElement.classList.contains("dark") ? "dark" : "light";
}

export function applyTheme(theme) {
  document.documentElement.classList.toggle("dark", theme === "dark");
  document.documentElement.style.colorScheme = theme;
}

export function setTheme(theme) {
  applyTheme(theme);
  try {
    localStorage.setItem(STORAGE_KEY, theme);
  } catch {
    /* збереження недоступне — тема діє лише до перезавантаження */
  }
}

export function initTheme() {
  const button = document.getElementById("theme-toggle");
  if (!button) return;

  const sync = () => button.setAttribute("aria-pressed", String(currentTheme() === "dark"));
  sync();

  button.addEventListener("click", () => {
    setTheme(currentTheme() === "dark" ? "light" : "dark");
    sync();
  });

  // Якщо користувач сам не обирав тему — слідуємо за системною
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (e) => {
    if (!getStoredTheme()) {
      applyTheme(e.matches ? "dark" : "light");
      sync();
    }
  });
}
