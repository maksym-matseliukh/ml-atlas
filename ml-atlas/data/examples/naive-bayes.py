# Гаусів наївний баєсів класифікатор
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

X, y = make_blobs(n_samples=200, centers=3, cluster_std=1.2, random_state=7)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

model = GaussianNB(var_smoothing=1e-3)
model.fit(X_train, y_train)

print("Точність (тест):", round(model.score(X_test, y_test), 3))
print("Апріорні ймовірності класів:", model.class_prior_.round(2))
print("Середні значення класу 0:", model.theta_[0].round(2))
print("Ймовірності для нової точки:", model.predict_proba(X_test[:1]).round(3))
