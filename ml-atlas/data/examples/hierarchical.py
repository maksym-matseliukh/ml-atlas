# Ієрархічна (агломеративна) кластеризація
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs

X, _ = make_blobs(n_samples=120, centers=4, cluster_std=0.9, random_state=7)

# Варіант 1: scikit-learn — одразу задаємо кількість кластерів
labels = AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(X)
print("Розміри кластерів:", np.bincount(labels))

# Варіант 2: SciPy будує всю дендрограму; потім її можна «розрізати» де завгодно
Z = linkage(X, method="ward")           # кожен рядок — одне злиття двох кластерів
print("Висота останніх злиттів:", Z[-3:, 2].round(2))
print("Розрізання на 3 кластери:", np.bincount(fcluster(Z, t=3, criterion="maxclust"))[1:])
# dendrogram(Z) з scipy.cluster.hierarchy малює дерево (потрібен matplotlib)
