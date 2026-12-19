// Спільний скрипт для всіх сторінок: тема, мобільне меню, аналітика.
import { initTheme } from "./theme.js";

initTheme();

// Мобільне меню
const menuButton = document.getElementById("menu-toggle");
const menu = document.getElementById("mobile-menu");
if (menuButton && menu) {
  const setOpen = (open) => {
    menu.classList.toggle("hidden", !open);
    menuButton.setAttribute("aria-expanded", String(open));
  };
  menuButton.addEventListener("click", () => setOpen(menuButton.getAttribute("aria-expanded") !== "true"));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && menuButton.getAttribute("aria-expanded") === "true") {
      setOpen(false);
      menuButton.focus();
    }
  });
}

// Vercel Web Analytics: скрипт існує лише на хостингу Vercel з увімкненою аналітикою,
// тому на інших адресах (localhost, Netlify) не підключаємо його — щоб не було помилок 404 у консолі.
if (location.hostname.endsWith(".vercel.app")) {
  window.va = window.va || function (...args) { (window.vaq = window.vaq || []).push(args); };
  const script = document.createElement("script");
  script.defer = true;
  script.src = "/_vercel/insights/script.js";
  document.head.append(script);
}
