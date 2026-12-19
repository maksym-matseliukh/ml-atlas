// Валідація форми зворотного зв'язку. Чисті функції — працюють і в браузері, і в Node.

/** Ім'я: 2–50 символів, літери будь-якої мови, пробіл, апостроф, дефіс. */
export const NAME_RE = /^\p{L}[\p{L}ʼ'’ -]{1,49}$/u;

/** E-mail: локальна частина, @, домен з крапкою та TLD від 2 літер. */
export const EMAIL_RE = /^[A-Za-z0-9._%+-]+@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*\.[A-Za-z]{2,}$/;

/** Телефон у відформатованому вигляді: +380 (XX) XXX-XX-XX. */
export const PHONE_RE = /^\+380 \(\d{2}\) \d{3}-\d{2}-\d{2}$/;

export const MESSAGE_LIMITS = { min: 10, max: 1000 };

/**
 * Залишає лише національну частину номера (до 9 цифр).
 * Відкидає код країни 380 і «транковий» нуль: українські національні номери з нуля не починаються,
 * тому і «+380 0501234567», і «0501234567» дають 501234567.
 */
export function extractNationalDigits(raw) {
  let digits = String(raw ?? "").replace(/\D/g, "");
  if (digits.startsWith("380")) digits = digits.slice(3);
  else if ("380".startsWith(digits)) digits = ""; // користувач ще вводить код країни
  if (digits.startsWith("0")) digits = digits.slice(1);
  return digits.slice(0, 9);
}

/** Форматує вже виділені національні цифри (до 9) у +380 (XX) XXX-XX-XX. */
export function formatNational(d) {
  if (d.length === 0) return "+380 ";
  let out = "+380 (" + d.slice(0, 2);
  if (d.length >= 2) out += ")";
  if (d.length > 2) out += " " + d.slice(2, 5);
  if (d.length > 5) out += "-" + d.slice(5, 7);
  if (d.length > 7) out += "-" + d.slice(7, 9);
  return out;
}

/** Маска телефону: поступово будує +380 (XX) XXX-XX-XX під час введення. */
export function formatPhone(raw) {
  if (String(raw ?? "").replace(/\D/g, "") === "") return "";
  return formatNational(extractNationalDigits(raw));
}

// Кожен валідатор повертає рядок із помилкою або "" (якщо все гаразд).

export function validateName(value) {
  const v = String(value ?? "").trim();
  if (!v) return "Вкажіть ім'я.";
  if (!NAME_RE.test(v)) return "Ім'я має містити 2–50 літер (допустимі пробіл, дефіс, апостроф).";
  return "";
}

export function validateEmail(value) {
  const v = String(value ?? "").trim();
  if (!v) return "Вкажіть електронну пошту.";
  if (v.length > 254 || !EMAIL_RE.test(v)) return "Введіть коректну адресу, наприклад name@example.com.";
  return "";
}

/** Телефон необов'язковий, але якщо заповнений — має відповідати масці. */
export function validatePhone(value) {
  const v = String(value ?? "").trim();
  if (!v) return "";
  if (!PHONE_RE.test(v)) return "Формат телефону: +380 (XX) XXX-XX-XX.";
  return "";
}

export function validateTopic(value, allowed) {
  return allowed.includes(value) ? "" : "Оберіть тему звернення.";
}

export function validateMessage(value) {
  const v = String(value ?? "").trim();
  if (v.length < MESSAGE_LIMITS.min) return `Повідомлення надто коротке (мінімум ${MESSAGE_LIMITS.min} символів).`;
  if (v.length > MESSAGE_LIMITS.max) return `Повідомлення задовге (максимум ${MESSAGE_LIMITS.max} символів).`;
  return "";
}

export function validateConsent(checked) {
  return checked ? "" : "Потрібна ваша згода на обробку введених даних.";
}

/** Перевіряє всю форму. Повертає { valid, errors }. */
export function validateContactForm(data, topics) {
  const errors = {
    name: validateName(data.name),
    email: validateEmail(data.email),
    phone: validatePhone(data.phone),
    topic: validateTopic(data.topic, topics),
    message: validateMessage(data.message),
    consent: validateConsent(data.consent),
  };
  for (const key of Object.keys(errors)) if (!errors[key]) delete errors[key];
  return { valid: Object.keys(errors).length === 0, errors };
}
