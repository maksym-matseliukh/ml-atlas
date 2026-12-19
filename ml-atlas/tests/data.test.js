import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { algorithms } = JSON.parse(readFileSync(new URL("../data/algorithms.json", import.meta.url), "utf8"));
const TASKS = ["classification", "regression", "clustering", "dimensionality"];
const LEVELS = ["Початківець", "Середній", "Просунутий"];

test("algorithms.json: унікальні id та обов'язкові поля", () => {
  assert.ok(algorithms.length >= 10);
  const ids = new Set(algorithms.map((a) => a.id));
  assert.equal(ids.size, algorithms.length, "id мають бути унікальними");
  for (const a of algorithms) {
    for (const key of ["id", "name", "nameEn", "group", "summary", "howItWorks", "complexity", "sklearn"]) {
      assert.ok(typeof a[key] === "string" && a[key].length > 0, `${a.id}.${key}`);
    }
    assert.match(a.id, /^[a-z0-9-]+$/);
    assert.ok(LEVELS.includes(a.level), `${a.id}: level`);
    assert.ok(a.tasks.length > 0 && a.tasks.every((t) => TASKS.includes(t)), `${a.id}: tasks`);
    for (const list of ["pros", "cons", "useCases"]) assert.ok(Array.isArray(a[list]) && a[list].length > 0, `${a.id}.${list}`);
    for (const m of ["speed", "interpretability", "scalability", "flexibility"]) {
      assert.ok(Number.isInteger(a.scores[m]) && a.scores[m] >= 1 && a.scores[m] <= 5, `${a.id}.scores.${m}`);
    }
    assert.ok(Number.isInteger(a.minRows) && a.minRows > 0);
    assert.ok(a.maxRows === null || a.maxRows > a.minRows);
    assert.equal(typeof a.nonlinear, "boolean");
    assert.equal(typeof a.highDimOk, "boolean");
  }
});

test("кожна задача має хоча б один алгоритм", () => {
  for (const t of TASKS) assert.ok(algorithms.some((a) => a.tasks.includes(t)), t);
});
