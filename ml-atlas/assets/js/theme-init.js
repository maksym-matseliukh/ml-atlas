// Підключається в <head> СИНХРОННО одразу після Tailwind CDN:
// 1) налаштовує Tailwind на темну тему через клас .dark;
// 2) застосовує збережену тему до відображення сторінки, щоб не було «блимання».
(function () {
  if (window.tailwind) {
    window.tailwind.config = {
      darkMode: "class",
      theme: {
        extend: {
          fontFamily: {
            serif: ["Georgia", "Cambria", '"Times New Roman"', "serif"],
          },
        },
      },
    };
  }
  var stored = null;
  try {
    stored = localStorage.getItem("ml-atlas-theme");
  } catch (e) {
    /* localStorage може бути недоступний (приватний режим) */
  }
  var dark = stored ? stored === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.classList.toggle("dark", dark);
  document.documentElement.style.colorScheme = dark ? "dark" : "light";
})();
