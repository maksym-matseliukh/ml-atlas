import test from "node:test";
import assert from "node:assert/strict";
import {
  classify, validateK, leaveOneOutAccuracy, classifyGrid, makeDataset, createRng, KnnError, DATASETS,
} from "../assets/js/knn-logic.js";

const pts = [
  { x: 0.1, y: 0.1, label: 0 },
  { x: 0.15, y: 0.12, label: 0 },
  { x: 0.9, y: 0.9, label: 1 },
  { x: 0.85, y: 0.88, label: 1 },
];

test("classify визначає найближчий клас", () => {
  assert.equal(classify(pts, { x: 0.12, y: 0.1 }, { k: 3 }).label, 0);
  assert.equal(classify(pts, { x: 0.88, y: 0.9 }, { k: 3 }).label, 1);
});

test("classify повертає рівно k сусідів, відсортованих за відстанню", () => {
  const { neighbors } = classify(pts, { x: 0.5, y: 0.5 }, { k: 3 });
  assert.equal(neighbors.length, 3);
  for (let i = 1; i < 3; i += 1) assert.ok(neighbors[i - 1].distance <= neighbors[i].distance);
});

test("нічия вирішується за найближчим сусідом", () => {
  const r = classify(pts, { x: 0.2, y: 0.2 }, { k: 2 }); // 1 голос A + 1 голос B? обидва найближчі — клас 0
  assert.equal(r.label, 0);
  const tie = classify(
    [{ x: 0, y: 0, label: 0 }, { x: 1, y: 1, label: 1 }],
    { x: 0.4, y: 0.4 },
    { k: 2 }
  );
  assert.equal(tie.label, 0);
});

test("зважене голосування дозволяє близькому сусіду переважити", () => {
  const data = [
    { x: 0.5, y: 0.5, label: 1 },
    { x: 0.0, y: 0.0, label: 0 },
    { x: 0.0, y: 1.0, label: 0 },
  ];
  const q = { x: 0.51, y: 0.5 };
  assert.equal(classify(data, q, { k: 3 }).label, 0);
  assert.equal(classify(data, q, { k: 3, weighted: true }).label, 1);
});

test("метрики дають різні відстані", () => {
  const a = classify(pts, { x: 0.5, y: 0.5 }, { k: 1, metric: "euclidean" }).neighbors[0].distance;
  const b = classify(pts, { x: 0.5, y: 0.5 }, { k: 1, metric: "manhattan" }).neighbors[0].distance;
  assert.ok(b > a);
});

test("помилкові ситуації", () => {
  assert.throws(() => classify([], { x: 0, y: 0 }, { k: 1 }), KnnError);
  assert.throws(() => classify(pts, { x: 0, y: 0 }, { k: 0 }), KnnError);
  assert.throws(() => classify(pts, { x: 0, y: 0 }, { k: 2.5 }), KnnError);
  assert.throws(() => classify(pts, { x: 0, y: 0 }, { k: 99 }), /більше за кількість точок/);
  assert.throws(() => classify(pts, { x: NaN, y: 0 }, { k: 1 }), KnnError);
  assert.throws(() => classify(pts, { x: 0, y: 0 }, { k: 1, metric: "cosine" }), KnnError);
  assert.throws(() => validateK("3", 5), KnnError);
});

test("leaveOneOutAccuracy на розділюваних даних = 1", () => {
  assert.equal(leaveOneOutAccuracy(pts, { k: 1 }), 1);
  assert.equal(leaveOneOutAccuracy([pts[0]]), null);
});

test("classifyGrid має потрібні розміри", () => {
  const g = classifyGrid(pts, 8, 5, { k: 3 });
  assert.equal(g.length, 5);
  assert.ok(g.every((row) => row.length === 8));
  assert.deepEqual(classifyGrid([], 8, 5), []);
});

test("makeDataset детермінований, у межах [0,1] і валідує вхід", () => {
  for (const name of Object.keys(DATASETS)) {
    const a = makeDataset(name, 60, 3);
    const b = makeDataset(name, 60, 3);
    assert.deepEqual(a, b);
    assert.equal(a.length, 60);
    assert.ok(a.every((p) => p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1));
  }
  assert.throws(() => makeDataset("nope"), KnnError);
  assert.throws(() => makeDataset("blobs", 2), KnnError);
  assert.throws(() => makeDataset("blobs", 1000), KnnError);
});

test("kNN добре розв'язує набір «три гуртки»", () => {
  const acc = leaveOneOutAccuracy(makeDataset("blobs", 90, 5), { k: 5 });
  assert.ok(acc > 0.9, `точність ${acc}`);
});

test("createRng повертає числа в [0,1)", () => {
  const rng = createRng(42);
  for (let i = 0; i < 100; i += 1) {
    const v = rng();
    assert.ok(v >= 0 && v < 1);
  }
});
