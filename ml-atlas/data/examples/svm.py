# Метод опорних векторів з RBF-ядром
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = make_moons(n_samples=200, noise=0.25, random_state=7)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# C — штраф за помилки (більше C = жорсткіша межа), gamma — «радіус впливу» точки
model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
model.fit(X_train, y_train)

print("Точність (тест):", round(model.score(X_test, y_test), 3))
print("Опорних векторів на клас:", model[-1].n_support_)
