import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { ALGORITHMS, DATASETS } from "../assets/js/ml-core.js";

const read = (p) => readFileSync(new URL(`../${p}`, import.meta.url), "utf8");
const lab = JSON.parse(read("data/lab.json"));
const { algorithms } = JSON.parse(read("data/algorithms.json"));

test("lab.json: усі алгоритми каталогу представлені, без зайвих", () => {
  assert.deepEqual([...lab.order].sort(), algorithms.map((a) => a.id).sort());
  assert.deepEqual(Object.keys(lab.algorithms).sort(), [...lab.order].sort());
});

test("lab.json: кожен алгоритм має реалізацію, набори даних, пояснення й параметри", () => {
  for (const id of lab.order) {
    const def = lab.algorithms[id];
    assert.ok(ALGORITHMS[id], `${id}: немає реалізації в ml-core.js`);
    assert.equal(ALGORITHMS[id].kind, def.kind, `${id}: kind`);
    assert.ok(lab.kinds[def.kind], `${id}: невідомий kind`);
    assert.ok(def.datasets.length > 0 && def.datasets.every((d) => Object.hasOwn(DATASETS[def.kind], d)), `${id}: datasets`);
    assert.ok(def.idea.length > 20, `${id}: idea`);
    assert.equal(def.watch.length, 3, `${id}: три підказки «Що спробувати»`);
    for (const p of def.params) {
      assert.match(p.key, /^\w+$/);
      assert.ok(["range", "select", "checkbox"].includes(p.type), `${id}.${p.key}: type`);
      if (p.type === "range") {
        assert.ok(p.min < p.max && p.step > 0 && p.default >= p.min && p.default <= p.max, `${id}.${p.key}: межі`);
      }
      if (p.type === "select") assert.ok(p.options.some((o) => o.value === p.default), `${id}.${p.key}: default серед options`);
    }
  }
});

test("Python-приклади: файл є для кожного алгоритму, короткий і містить scikit-learn", () => {
  for (const id of lab.order) {
    const path = `data/examples/${id}.py`;
    assert.ok(existsSync(new URL(`../${path}`, import.meta.url)), `${path} відсутній`);
    const code = read(path);
    const lines = code.trim().split("\n").length;
    assert.ok(lines >= 8 && lines <= 40, `${id}.py: ${lines} рядків — приклад має бути коротким`);
    assert.match(code, /sklearn|scipy/, `${id}.py`);
    assert.match(code, /print\(/, `${id}.py: має виводити результат`);
    // назва класу з каталогу має зустрічатися в прикладі
    const cls = algorithms.find((a) => a.id === id).sklearn.split(".").pop();
    assert.ok(code.includes(cls), `${id}.py: не використовує ${cls}`);
  }
});
