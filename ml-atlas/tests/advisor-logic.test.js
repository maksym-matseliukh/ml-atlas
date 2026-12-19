import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseInteger, validateInput, recommend, sizeFit, blendByPriority } from "../assets/js/advisor-logic.js";

const { algorithms } = JSON.parse(readFileSync(new URL("../data/algorithms.json", import.meta.url), "utf8"));

const base = { task: "classification", rows: "5000", features: "10", interpretability: 3, speed: 3, nonlinear: "unknown" };

test("parseInteger приймає лише цілі невід'ємні числа", () => {
  assert.equal(parseInteger("5000"), 5000);
  assert.equal(parseInteger(" 1 000 "), 1000);
  for (const bad of ["", "abc", "12abc", "3.5", "-4", "1e3", null, undefined]) {
    assert.ok(Number.isNaN(parseInteger(bad)), `має відхилити ${JSON.stringify(bad)}`);
  }
});

test("validateInput: коректні дані проходять", () => {
  const r = validateInput(base);
  assert.equal(r.valid, true);
  assert.equal(r.values.rows, 5000);
});

test("validateInput: некоректні поля дають повідомлення", () => {
  const r = validateInput({ ...base, task: "x", rows: "5", features: "0", speed: 9, nonlinear: "maybe" });
  assert.equal(r.valid, false);
  for (const key of ["task", "rows", "features", "speed", "nonlinear"]) assert.ok(r.errors[key], key);
});

test("recommend кидає помилку з fieldErrors для невалідного вводу", () => {
  assert.throws(() => recommend(algorithms, { ...base, rows: "" }), (e) => Boolean(e.fieldErrors?.rows));
});

test("recommend повертає лише алгоритми потрібної задачі, відсортовані за спаданням", () => {
  for (const task of ["classification", "regression", "clustering", "dimensionality"]) {
    const res = recommend(algorithms, { ...base, task });
    assert.ok(res.length > 0, task);
    assert.ok(res.every((r) => r.algorithm.tasks.includes(task)));
    for (let i = 1; i < res.length; i += 1) assert.ok(res[i - 1].score >= res[i].score);
    assert.ok(res.every((r) => r.score >= 0 && r.score <= 100));
  }
});

test("багато ознак штрафує k-NN", () => {
  const few = recommend(algorithms, { ...base, features: "5" }).find((r) => r.algorithm.id === "knn");
  const many = recommend(algorithms, { ...base, features: "500" }).find((r) => r.algorithm.id === "knn");
  assert.ok(many.score < few.score);
  assert.ok(many.warnings.some((w) => w.includes("розмірності")));
});

test("великі дані: нейромережа краща, ніж на малих", () => {
  const small = recommend(algorithms, { ...base, rows: "100", nonlinear: "yes" }).find((r) => r.algorithm.id === "neural-network");
  const large = recommend(algorithms, { ...base, rows: "1000000", nonlinear: "yes" }).find((r) => r.algorithm.id === "neural-network");
  assert.ok(large.score > small.score);
});

test("високий пріоритет інтерпретованості піднімає прозорі моделі над ансамблями", () => {
  const res = recommend(algorithms, { ...base, interpretability: 5, speed: 1 });
  const rank = (id) => res.findIndex((r) => r.algorithm.id === id);
  assert.ok(rank("logistic-regression") < rank("gradient-boosting"));
});

test("sizeFit", () => {
  assert.equal(sizeFit(100, 50, null), 1);
  assert.equal(sizeFit(25, 50, null), 0.5);
  assert.equal(sizeFit(200000, 50, 100000), 0.5);
});

test("blendByPriority: пріоритет 1 нейтральний, 5 — повне значення", () => {
  assert.equal(blendByPriority(1, 0.1), blendByPriority(1, 1));
  assert.equal(blendByPriority(5, 0.25), 0.25);
  assert.ok(blendByPriority(3, 1) > blendByPriority(3, 0.2));
});

test("низький пріоритет зрозумілості не дає переваги прозорим моделям (регресія знайдена на e2e)", () => {
  // 500 000 рядків, 784 ознаки, зрозумілість неважлива, нелінійність є — лідером не має бути дерево рішень
  const res = recommend(algorithms, { task: "classification", rows: "500000", features: "784", interpretability: 1, speed: 2, nonlinear: "yes" });
  assert.notEqual(res[0].algorithm.id, "decision-tree");
  assert.ok(["neural-network", "gradient-boosting", "random-forest"].includes(res[0].algorithm.id), res[0].algorithm.id);
});
