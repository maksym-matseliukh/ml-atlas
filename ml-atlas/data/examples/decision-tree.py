# Дерево рішень: послідовність запитань «ознака ≤ поріг?»
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

X, y = make_moons(n_samples=200, noise=0.25, random_state=7)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=1, random_state=0)
model.fit(X_train, y_train)

print("Точність (тест):", round(model.score(X_test, y_test), 3))
print("Глибина:", model.get_depth(), "| листків:", model.get_n_leaves())
print(export_text(model, feature_names=["x", "y"]))  # правила у вигляді тексту
