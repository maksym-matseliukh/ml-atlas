// Підставляє реальну адресу сайту в canonical, Open Graph, sitemap.xml та robots.txt.
// Використання:  node scripts/set-site-url.mjs https://my-project.vercel.app
import { readdirSync, readFileSync, writeFileSync } from "node:fs";

const PLACEHOLDER = "https://YOUR-SUBDOMAIN.vercel.app";
const target = (process.argv[2] ?? "").replace(/\/+$/, "");

if (!/^https:\/\/[a-z0-9.-]+\.[a-z]{2,}$/i.test(target)) {
  console.error("Вкажіть адресу у форматі https://my-project.vercel.app (без шляху і без слеша в кінці).");
  process.exit(1);
}

let changed = 0;
for (const file of readdirSync(".").filter((f) => /\.(html|xml|txt)$/.test(f))) {
  const text = readFileSync(file, "utf8");
  if (text.includes(PLACEHOLDER)) {
    writeFileSync(file, text.replaceAll(PLACEHOLDER, target));
    changed += 1;
    console.log(`оновлено ${file}`);
  }
}
console.log(changed ? `Готово: змінено файлів — ${changed}.` : "Нічого не змінено: заглушку не знайдено (можливо, адресу вже підставлено).");
