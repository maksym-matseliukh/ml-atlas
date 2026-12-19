# Випадковий ліс: багато різних дерев голосують разом
from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

X, y = make_moons(n_samples=200, noise=0.25, random_state=7)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

model = RandomForestClassifier(n_estimators=30, max_depth=6, random_state=0)
model.fit(X_train, y_train)

print("Точність (тест):", round(model.score(X_test, y_test), 3))
print("Важливість ознак (x, y):", model.feature_importances_.round(2))
