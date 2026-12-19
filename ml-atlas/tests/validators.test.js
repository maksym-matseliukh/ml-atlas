import test from "node:test";
import assert from "node:assert/strict";
import {
  validateName, validateEmail, validatePhone, validateMessage, formatPhone, extractNationalDigits, validateContactForm,
} from "../assets/js/validators.js";

test("ім'я", () => {
  for (const ok of ["Олена", "Іван-Петро", "О'Конор", "Anna Maria", "Ліля"]) assert.equal(validateName(ok), "", ok);
  for (const bad of ["", " ", "А", "123", "Іван1", "<script>"]) assert.notEqual(validateName(bad), "", bad);
});

test("email", () => {
  for (const ok of ["a@b.ua", "name.surname+tag@example.com", "user@sub.domain.org"]) assert.equal(validateEmail(ok), "", ok);
  for (const bad of ["", "abc", "a@b", "a@b.", "@b.com", "a b@c.com", "a@-b.com", "a@b..com"]) {
    assert.notEqual(validateEmail(bad), "", bad);
  }
});

test("маска телефону формується поступово", () => {
  assert.equal(formatPhone(""), "");
  assert.equal(formatPhone("0"), "+380 ");
  assert.equal(formatPhone("+380"), "+380 ");
  assert.equal(formatPhone("5"), "+380 (5");
  assert.equal(formatPhone("50"), "+380 (50)");
  assert.equal(formatPhone("0501234567"), "+380 (50) 123-45-67");
  assert.equal(formatPhone("+380501234567"), "+380 (50) 123-45-67");
  assert.equal(formatPhone("050 123 45 67 999"), "+380 (50) 123-45-67");
  assert.equal(formatPhone("+380 0501234567"), "+380 (50) 123-45-67"); // префікс + нуль, як у живому вводі
  assert.equal(extractNationalDigits("0"), "");
  assert.equal(extractNationalDigits("380"), "");
});

test("телефон: необов'язковий, але перевіряється, якщо заповнений", () => {
  assert.equal(validatePhone(""), "");
  assert.equal(validatePhone("+380 (50) 123-45-67"), "");
  for (const bad of ["+380 (50) 123", "0501234567", "+1 (50) 123-45-67"]) assert.notEqual(validatePhone(bad), "", bad);
});

test("повідомлення: межі довжини", () => {
  assert.notEqual(validateMessage("коротко"), "");
  assert.equal(validateMessage("Це достатньо довге повідомлення"), "");
  assert.notEqual(validateMessage("а".repeat(1001)), "");
});

test("validateContactForm", () => {
  const topics = ["question", "bug"];
  const good = { name: "Олена", email: "o@x.ua", phone: "", topic: "bug", message: "Знайшла помилку на сторінці", consent: true };
  assert.equal(validateContactForm(good, topics).valid, true);
  const r = validateContactForm({ name: "", email: "x", phone: "1", topic: "zzz", message: "", consent: false }, topics);
  assert.equal(r.valid, false);
  assert.deepEqual(Object.keys(r.errors).sort(), ["consent", "email", "message", "name", "phone", "topic"]);
});
