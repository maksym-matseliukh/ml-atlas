import test from "node:test";
import assert from "node:assert/strict";
import {
  ALGORITHMS, DATASETS, makeData, splitTrainTest, accuracy, predictGrid, regressionMetrics, LabError,
  fitLinearRegression, kMeans, dbscan, agglomerative, cutTree, dendrogramLayout, pca, projectOnPc1, createMlpTrainer,
} from "../assets/js/ml-core.js";

const lab = JSON.parse(await import("node:fs").then((fs) => fs.readFileSync(new URL("../data/lab.json", import.meta.url), "utf8")));

const defaults = (id) => Object.fromEntries(lab.algorithms[id].params.map((p) => [p.key, p.transform === "pow10" ? 10 ** p.default : p.default]));

test("makeData: детермінованість, межі координат і валідація", () => {
  for (const [kind, names] of Object.entries(DATASETS)) {
    for (const name of Object.keys(names)) {
      const a = makeData(kind, name, { count: 50, seed: 3 });
      const b = makeData(kind, name, { count: 50, seed: 3 });
      assert.deepEqual(a, b, `${kind}/${name} має бути детермінованим`);
      assert.equal(a.length, 50);
      assert.ok(a.every((p) => p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1), `${kind}/${name}: координати в [0,1]`);
    }
  }
  assert.throws(() => makeData("classification", "nope"), LabError);
  assert.throws(() => makeData("classification", "xor", { count: 3 }), LabError);
  assert.throws(() => makeData("classification", "xor", { count: 12.5 }), LabError);
});

test("splitTrainTest: обидві частини непорожні й містять обидва класи", () => {
  const data = makeData("classification", "xor", { count: 120 });
  const { train, test } = splitTrainTest(data);
  assert.equal(train.length + test.length, 120);
  assert.ok(test.length > 15 && test.length < 45);
  assert.equal(new Set(test.map((p) => p.label)).size, 2);
  assert.deepEqual(splitTrainTest(data.slice(0, 5)).test, []);
});

test("лінійна регресія точно відновлює пряму без шуму", () => {
  const pts = Array.from({ length: 20 }, (_, i) => ({ x: i / 19, y: 0.2 + 0.5 * (i / 19) }));
  const m = fitLinearRegression(pts, { degree: 1 });
  assert.ok(Math.abs(m.equation.slope - 0.5) < 1e-6);
  assert.ok(Math.abs(m.equation.intercept - 0.2) < 1e-6);
  assert.ok(Math.abs(regressionMetrics(m.predict, pts).r2 - 1) < 1e-9);
});

test("поліном степеня 2 краще за пряму на параболі", () => {
  const pts = makeData("regression", "parabola", { count: 80, noise: 0.1 });
  const r2 = (d) => regressionMetrics(fitLinearRegression(pts, { degree: d }).predict, pts).r2;
  assert.ok(r2(1) < 0.4);
  assert.ok(r2(2) > 0.85);
  assert.throws(() => fitLinearRegression(pts.slice(0, 2), { degree: 5 }), LabError);
});

test("усі класифікатори навчаються з параметрами за замовчуванням і дають ймовірності, що сумуються до 1", () => {
  const data = makeData("classification", "blobs3", { count: 90, noise: 0.2 });
  const { train, test } = splitTrainTest(data);
  for (const [id, algo] of Object.entries(ALGORITHMS)) {
    if (algo.kind !== "classification") continue;
    const model = algo.fit(train, defaults(id));
    const s = model.scores(0.5, 0.5);
    assert.equal(s.length, 3, id);
    assert.ok(Math.abs(s.reduce((a, b) => a + b, 0) - 1) < 1e-3, `${id}: сума ймовірностей`);
    assert.ok(accuracy(model, test) >= 0.9, `${id}: тестова точність на легких гуртках`);
    const grid = predictGrid(model, 8, 8);
    assert.equal(grid.length, 64);
  }
});

test("нелінійні моделі розв'язують XOR, лінійні — ні", () => {
  const { train, test } = splitTrainTest(makeData("classification", "xor", { count: 160, noise: 0.2 }));
  const acc = (id, extra = {}) => accuracy(ALGORITHMS[id].fit(train, { ...defaults(id), ...extra }), test);
  assert.ok(acc("logistic-regression") < 0.8);
  assert.ok(acc("logistic-regression", { poly2: true }) > 0.9, "x·y як ознака розв'язує XOR");
  assert.ok(acc("knn") > 0.9);
  assert.ok(acc("random-forest") > 0.85);
  assert.ok(acc("svm") > 0.9);
});

test("глибоке дерево перенавчається сильніше за неглибоке на зашумлених даних", () => {
  const { train } = splitTrainTest(makeData("classification", "moons", { count: 200, noise: 1 }));
  const shallow = ALGORITHMS["decision-tree"].fit(train, { maxDepth: 2 });
  const deep = ALGORITHMS["decision-tree"].fit(train, { maxDepth: 12 });
  assert.ok(accuracy(deep, train) > accuracy(shallow, train));
  assert.ok(deep.leaves > shallow.leaves);
  assert.ok(shallow.depth <= 2);
});

test("класифікатори відмовляють, якщо немає двох класів", () => {
  const one = [{ x: 0.1, y: 0.1, label: 0 }, { x: 0.2, y: 0.2, label: 0 }, { x: 0.3, y: 0.3, label: 0 }];
  for (const [id, algo] of Object.entries(ALGORITHMS)) {
    if (algo.kind !== "classification") continue;
    assert.throws(() => algo.fit(one, defaults(id)), LabError, id);
  }
});

test("SVM: опорні вектори — підмножина навчальних точок", () => {
  const { train } = splitTrainTest(makeData("classification", "two", { count: 80 }));
  const m = ALGORITHMS.svm.fit(train, { kernel: "linear", C: 1 });
  assert.ok(m.supportVectors.length > 0 && m.supportVectors.length < train.length);
  assert.ok(m.supportVectors.every((p) => train.includes(p)));
});

test("нейронна мережа: втрата зменшується з навчанням", () => {
  const { train } = splitTrainTest(makeData("classification", "moons", { count: 100 }));
  const t = createMlpTrainer(train, { hidden: 8, layers: 2, learningRate: 0.03 });
  t.step(1);
  const first = t.loss;
  t.step(200);
  assert.ok(t.loss < first * 0.6, `${first} → ${t.loss}`);
  assert.equal(t.epoch, 201);
});

test("k-means: збігається, кадри узгоджені, k > n відхиляється", () => {
  const pts = makeData("clustering", "blobs4", { count: 100, noise: 0.1 });
  const r = kMeans(pts, { k: 4, seed: 2 });
  assert.equal(r.labels.length, 100);
  assert.equal(new Set(r.labels).size, 4);
  assert.ok(r.converged);
  assert.equal(r.frames.length, r.iterations + 1);
  const inertia = (k) => kMeans(pts, { k }).inertia;
  assert.ok(inertia(1) > inertia(2) && inertia(2) > inertia(4), "інерція спадає зі зростанням k");
  assert.throws(() => kMeans(pts.slice(0, 3), { k: 5 }), LabError);
  assert.throws(() => kMeans([], { k: 2 }), LabError);
});

test("DBSCAN знаходить два півмісяці й шум, а k-means — ні", () => {
  const pts = makeData("clustering", "moons", { count: 160, noise: 0.1 });
  const r = dbscan(pts, { eps: 0.07, minPts: 4 });
  assert.ok(r.clusters >= 2);
  assert.equal(r.labels.filter((l) => l === -1).length, r.noise);
  assert.equal(r.core.length, pts.length);
  const tiny = dbscan(pts, { eps: 0.005, minPts: 4 });
  assert.equal(tiny.clusters, 0);
  assert.equal(tiny.noise, pts.length, "дуже малий ε: усе — шум");
});

test("ієрархічна кластеризація: n−1 злиттів, монотонні висоти, коректний розріз", () => {
  const pts = makeData("clustering", "blobs4", { count: 60, noise: 0.1 });
  for (const linkage of ["single", "complete", "average", "ward"]) {
    const tree = agglomerative(pts, { linkage });
    assert.equal(tree.merges.length, 59);
    for (let i = 1; i < 59; i += 1) assert.ok(tree.merges[i].height >= tree.merges[i - 1].height - 1e-9, `${linkage}: висоти не спадають`);
    assert.equal(new Set(cutTree(tree, 4)).size, 4);
    assert.equal(new Set(cutTree(tree, 1)).size, 1);
    const layout = dendrogramLayout(tree, 4);
    assert.equal(layout.order.length, 60);
    assert.ok(layout.cutHeight > 0 && layout.cutHeight < layout.maxHeight);
  }
  assert.throws(() => agglomerative(makeData("clustering", "blobs4", { count: 250 }), {}), LabError);
});

test("PCA: власні значення, ортогональність і частки дисперсії", () => {
  const pts = makeData("dimensionality", "diag", { count: 200, noise: 0.1 });
  const r = pca(pts);
  assert.ok(Math.abs(r.ratio[0] + r.ratio[1] - 1) < 1e-9);
  assert.ok(r.ratio[0] > 0.9);
  const [a, b] = r.vectors;
  assert.ok(Math.abs(a[0] * b[0] + a[1] * b[1]) < 1e-9);
  assert.ok(Math.abs(Math.hypot(...a) - 1) < 1e-9);
  const round = pca(makeData("dimensionality", "round", { count: 300 }));
  assert.ok(round.ratio[0] < 0.75, "кругла хмара: PC1 не домінує");
  const proj = projectOnPc1(pts, r);
  assert.equal(proj.length, pts.length);
  assert.throws(() => pca(pts.slice(0, 2)), LabError);
});
