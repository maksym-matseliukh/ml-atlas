# k найближчих сусідів: «голосування» за k найближчих точок
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_moons(n_samples=200, noise=0.25, random_state=7)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# k-NN залежить від відстаней, тому ознаки потрібно масштабувати
model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5, metric="euclidean", weights="uniform"),
)
model.fit(X_train, y_train)

print("Точність (тест):", round(model.score(X_test, y_test), 3))
for k in (1, 5, 15):  # малий k — «нервова» межа, великий k — надто гладка
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)).fit(X_train, y_train)
    print(f"k={k:>2}  навчання={knn.score(X_train, y_train):.2f}  тест={knn.score(X_test, y_test):.2f}")
