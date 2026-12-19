# ML Atlas — алгоритми машинного навчання наочно

Навчальний MVP-сайт: каталог алгоритмів ML, інтерактивний підбір алгоритму під задачу та лабораторія з 13 алгоритмами та Python-прикладами.
Тема не з матриці варіантів — **погодьте її з викладачем**.

- Сайт: _вставте посилання після деплою_
- Репозиторій: _вставте посилання на GitHub_

## Сторінки

| Файл | Призначення |
|---|---|
| `index.html` | Головна: карусель (Swiper), навігація по інструментах |
| `catalog.html` | Каталог із пошуком, фільтрами, сортуванням, модальним вікном і радар-діаграмою (Chart.js) |
| `advisor.html` | **Віджет 1:** підбір алгоритму за задачею, обсягом даних і пріоритетами |
| `lab.html` | **Віджет 2:** лабораторія алгоритмів — 13 живих демо на Canvas (регресія, класифікація, кластеризація, PCA), параметри, дендрограма, покрокове навчання та **короткий Python-приклад** для кожного алгоритму |
| `playground.html` | Окрема поглиблена k-NN лабораторія (області рішень, сусіди, метрики, leave-one-out) |
| `about.html` | Методологія, FAQ, глосарій, обмеження й безпека |
| `contacts.html` | Форма з валідацією RegEx і маскою телефону |
| `404.html` | Сторінка помилки |

## Технології

HTML5 · Tailwind CSS (CDN, `dark:` + `darkMode: "class"`) · JavaScript (ES-модулі, без фреймворків) · Swiper · Chart.js · Canvas API · `fetch` + `data/algorithms.json` · GitHub Actions · Vercel.

## Структура

```
data/algorithms.json      каталог алгоритмів (mock-дані, завантажуються через fetch)
data/lab.json             опис лабораторії: набори даних, параметри, підказки
data/examples/<id>.py     13 коротких робочих прикладів на Python (scikit-learn)
assets/js/
  advisor-logic.js        чиста логіка підбору (тестується в Node)
  knn-logic.js            чиста логіка k-NN (тестується в Node)
  ml-core.js              13 алгоритмів ML на чистому JS, генератори даних (тестується в Node)
  validators.js           RegEx-валідатори та маска телефону
  theme-init.js / theme.js  тема + localStorage
  dom.js, data.js, main.js  спільні утиліти
  home.js, catalog.js, advisor.js, knn.js, lab.js, contacts.js  скрипти сторінок
tests/                    node:test (47 тестів)
.github/workflows/ci.yml  тести + деплой на Vercel
scripts/set-site-url.mjs  підстановка реальної адреси в canonical/OG/sitemap
```

Логіка винесена в модулі без DOM, тому її перевіряють unit-тести; файли сторінок лише зв'язують її з інтерфейсом.

## Запуск

```bash
npm run serve      # http://localhost:8080  (потрібен сервер: fetch не працює з file://)
npm test           # unit-тести (Node 20+)
```

Tailwind, Swiper і Chart.js підключаються з CDN, тому потрібен інтернет.

## Публікація (Vercel)

1. Створіть репозиторій на GitHub і запуште проєкт у гілку `main`.
2. На vercel.com: **Add New → Project → Import** репозиторій. Framework preset — *Other*, без збірки.
3. Налаштуйте безкоштовний субдомен: *Settings → Domains* (наприклад `ml-atlas-ваше-імя.vercel.app`).
4. Підставте адресу в мета-теги: `node scripts/set-site-url.mjs https://ваш-субдомен.vercel.app`, закомітьте.
5. Увімкніть *Analytics* у проєкті Vercel (скрипт підключається автоматично лише на `*.vercel.app`).
6. **CI/CD через Actions:** у GitHub *Settings → Secrets and variables → Actions* додайте `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID` (ID беруться з `vercel link` → `.vercel/project.json`). Після цього кожен push у `main` запускає тести й деплой. Щоб не було подвійного деплою, вимкніть у Vercel автоматичний Git-деплой або залиште лише один зі способів.

## Безпека

Серверної частини немає; дані форми нікуди не надсилаються. Динамічний текст вставляється через `textContent`, секретів у коді немає. У `localStorage` зберігається лише тема.

## Лабораторія алгоритмів

Для кожного з 13 алгоритмів каталогу: інтерактивне демо (клік по полю додає точку), параметри зі слайдерами, чесний поділ на навчальні (заповнені) й тестові (порожні) точки та приклад коду на Python, який можна скопіювати або завантажити. Посилання `lab.html#random-forest` відкриває потрібний алгоритм.

Демо — навчальні реалізації на JavaScript (`ml-core.js`), тому результати можуть трохи відрізнятися від scikit-learn. Python-приклади запускаються окремо: `pip install scikit-learn numpy scipy && python data/examples/knn.py`.
