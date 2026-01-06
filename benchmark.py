import numpy as np
import timeit
from kdtree import KDTree

def brute_force_knn(points, query, k):
    dists = np.linalg.norm(points - query, axis=1)
    idx = np.argsort(dists)[:k]
    return list(zip(dists[idx], points[idx]))

def brute_force_radius(points, query, r):
    dists = np.linalg.norm(points - query, axis=1)
    mask = dists <= r
    return list(zip(dists[mask], points[mask]))

# Settings
N = 100000
points = np.random.rand(N, 2)
query = np.array([0.5, 0.5])
tree = KDTree(points)

# Benchmark parameters
k_val = 5
r_val = 0.02 

print(f"--- Benchmarking {N} points ---")

# k-NN Test
t_kd_knn = timeit.timeit(lambda: tree.k_nearest(query, k_val), number=100)
t_bf_knn = timeit.timeit(lambda: brute_force_knn(points, query, k_val), number=100)
print(f"k-NN (k={k_val}): KD-Tree is {t_bf_knn/t_kd_knn:.2f}x faster")

# Radius Test
t_kd_rad = timeit.timeit(lambda: tree.radius_search(query, r_val), number=100)
t_bf_rad = timeit.timeit(lambda: brute_force_radius(points, query, r_val), number=100)
print(f"Radius (r={r_val}): KD-Tree is {t_bf_rad/t_kd_rad:.2f}x faster")