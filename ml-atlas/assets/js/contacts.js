// Форма зворотного зв'язку: клієнтська валідація регулярними виразами та маска телефону.
// Серверної частини немає: дані нікуди не надсилаються (демонстраційний режим).
import { $, $$ } from "./dom.js";
import {
  validateName, validateEmail, validatePhone, validateTopic, validateMessage, validateConsent,
  validateContactForm, extractNationalDigits, formatNational, MESSAGE_LIMITS,
} from "./validators.js";

const TOPICS = ["question", "bug", "idea", "other"];
const form = $("#contact-form");
const summary = $("#form-summary");
const success = $("#form-success");

const checks = {
  name: () => validateName(form.elements.name.value),
  email: () => validateEmail(form.elements.email.value),
  phone: () => validatePhone(form.elements.phone.value),
  topic: () => validateTopic(form.elements.topic.value, TOPICS),
  message: () => validateMessage(form.elements.message.value),
  consent: () => validateConsent(form.elements.consent.checked),
};

function setError(name, message) {
  const field = form.elements[name];
  const errorEl = $(`#${name}-error`);
  errorEl.textContent = message;
  errorEl.classList.toggle("hidden", !message);
  field.setAttribute("aria-invalid", message ? "true" : "false");
}

function validateField(name) {
  const message = checks[name]();
  setError(name, message);
  return message;
}

// Після першого покидання поля перевіряємо його при кожній зміні
const touched = new Set();
for (const name of Object.keys(checks)) {
  const field = form.elements[name];
  field.addEventListener("blur", () => {
    touched.add(name);
    validateField(name);
  });
  const live = () => touched.has(name) && validateField(name);
  field.addEventListener("input", live);
  field.addEventListener("change", live);
}

// ---------- Маска телефону ----------
const phone = form.elements.phone;
let previousDigits = "";

phone.addEventListener("input", (event) => {
  const isDeleting = event.inputType?.startsWith("delete");
  let digits = extractNationalDigits(phone.value);

  // Якщо видалено лише символ маски (дужку, пробіл, дефіс) — прибираємо останню цифру,
  // інакше маска одразу повертала б символ назад і Backspace «не працював» би.
  if (isDeleting && digits.length === previousDigits.length) digits = digits.slice(0, -1);

  previousDigits = digits;
  phone.value = digits.length === 0 && phone.value.replace(/\D/g, "") === "" ? "" : formatNational(digits);
});

phone.addEventListener("focus", () => {
  if (phone.value === "") phone.value = "+380 ";
});
phone.addEventListener("blur", () => {
  if (phone.value.trim() === "+380") phone.value = ""; // порожнє поле = «не вказано»
});

// ---------- Лічильник символів ----------
const counter = $("#message-count");
function updateCounter() {
  const length = form.elements.message.value.length;
  counter.textContent = `${length} / ${MESSAGE_LIMITS.max}`;
  counter.classList.toggle("text-red-700", length > MESSAGE_LIMITS.max);
  counter.classList.toggle("dark:text-red-400", length > MESSAGE_LIMITS.max);
}
form.elements.message.addEventListener("input", updateCounter);
updateCounter();

// ---------- Надсилання ----------
form.addEventListener("submit", (event) => {
  event.preventDefault();
  success.classList.add("hidden");

  const data = {
    name: form.elements.name.value,
    email: form.elements.email.value,
    phone: form.elements.phone.value.trim() === "+380" ? "" : form.elements.phone.value,
    topic: form.elements.topic.value,
    message: form.elements.message.value,
    consent: form.elements.consent.checked,
  };
  const { valid, errors } = validateContactForm(data, TOPICS);

  for (const name of Object.keys(checks)) {
    touched.add(name);
    setError(name, errors[name] ?? "");
  }

  if (!valid) {
    const names = Object.keys(errors);
    summary.textContent = `Форму не надіслано: виправте поля (${names.length}).`;
    summary.classList.remove("hidden");
    form.elements[names[0]].focus();
    return;
  }

  summary.classList.add("hidden");
  form.reset();
  touched.clear();
  previousDigits = "";
  $$("[aria-invalid]", form).forEach((f) => f.setAttribute("aria-invalid", "false"));
  updateCounter();
  success.classList.remove("hidden");
  success.focus();
});

form.addEventListener("reset", () => {
  setTimeout(() => {
    touched.clear();
    previousDigits = "";
    for (const name of Object.keys(checks)) setError(name, "");
    summary.classList.add("hidden");
    success.classList.add("hidden");
    updateCounter();
  }, 0);
});
