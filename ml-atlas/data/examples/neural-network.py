# Нейронна мережа (багатошаровий перцептрон)
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_moons(n_samples=200, noise=0.25, random_state=7)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

model = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(8, 8),  # два приховані шари по 8 нейронів
        activation="tanh",
        learning_rate_init=0.03,
        max_iter=2000,
        random_state=1,
    ),
)
model.fit(X_train, y_train)

print("Точність (навчання):", round(model.score(X_train, y_train), 3))
print("Точність (тест):    ", round(model.score(X_test, y_test), 3))
print("Остаточна втрата:   ", round(model[-1].loss_, 4))
