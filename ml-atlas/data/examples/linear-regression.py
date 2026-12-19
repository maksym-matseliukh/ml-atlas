# Лінійна регресія з поліноміальними ознаками (scikit-learn)
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

rng = np.random.default_rng(7)
X = rng.uniform(0, 1, size=(80, 1))
y = 0.9 - 3 * (X[:, 0] - 0.5) ** 2 + rng.normal(0, 0.04, size=80)  # парабола + шум

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

model = make_pipeline(PolynomialFeatures(degree=2), LinearRegression())
model.fit(X_train, y_train)

print("R² (навчання):", round(r2_score(y_train, model.predict(X_train)), 3))
print("R² (тест):    ", round(r2_score(y_test, model.predict(X_test)), 3))
print("Коефіцієнти:  ", model[-1].coef_.round(2))
