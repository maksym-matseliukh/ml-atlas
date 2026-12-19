# k-means: розбиття точок на k груп навколо центроїдів
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

X, _ = make_blobs(n_samples=200, centers=4, cluster_std=0.9, random_state=7)

model = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=1)
labels = model.fit_predict(X)

print("Центроїди:\n", model.cluster_centers_.round(2))
print("Інерція (сума квадратів відстаней):", round(model.inertia_, 2))
print("Силует:", round(silhouette_score(X, labels), 3))

# «Метод ліктя»: як змінюється інерція зі зростанням k
for k in range(1, 7):
    print(k, round(KMeans(n_clusters=k, n_init=10, random_state=1).fit(X).inertia_, 1))
