# Логістична регресія: ймовірності класів і лінійна межа рішення
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

X, y = make_moons(n_samples=200, noise=0.25, random_state=7)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# degree=1 — пряма межа; degree=2 додає x², xy, y² і дозволяє вигнуту межу
model = make_pipeline(
    StandardScaler(),
    PolynomialFeatures(degree=2),
    LogisticRegression(C=1.0, max_iter=1000),
)
model.fit(X_train, y_train)

print("Точність (тест):", round(model.score(X_test, y_test), 3))
print("P(клас 0), P(клас 1):", model.predict_proba(X_test[:1]).round(3))
