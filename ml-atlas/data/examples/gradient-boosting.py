# Градієнтний бустинг: кожне нове мале дерево виправляє помилки попередніх
from sklearn.datasets import make_moons
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

X, y = make_moons(n_samples=200, noise=0.25, random_state=7)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

model = GradientBoostingClassifier(
    n_estimators=30, learning_rate=0.3, max_depth=2, random_state=0
)
model.fit(X_train, y_train)

print("Точність (тест):", round(model.score(X_test, y_test), 3))
# staged_predict показує, як якість росте зі збільшенням кількості дерев
for i, pred in enumerate(model.staged_predict(X_test), start=1):
    if i in (1, 5, 15, 30):
        print(f"дерев: {i:>2}  точність на тесті: {(pred == y_test).mean():.2f}")
