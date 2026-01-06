import numpy as np

class Node:
    def __init__(self, point, axis, left=None, right=None):
        self.point = point
        self.axis = axis
        self.left = left
        self.right = right

class KDTree:
    def __init__(self, points):
        """Builds a balanced KD-Tree from a NumPy array of points."""
        self.root = self._build(np.array(points), depth=0)

    def _build(self, points, depth):
        if len(points) == 0:
            return None

        k = points.shape[1]
        axis = depth % k

        # Sort and pick median to ensure a balanced tree O(n log n)
        points = points[points[:, axis].argsort()]
        median = len(points) // 2

        return Node(
            point=points[median],
            axis=axis,
            left=self._build(points[:median], depth + 1),
            right=self._build(points[median + 1:], depth + 1)
        )

    def k_nearest(self, query, k=1):
        """Finds the k closest points to the query."""
        best_neighbors = []  # List of (distance, point)

        def search(node):
            if node is None:
                return

            dist = np.linalg.norm(node.point - query)
            
            if len(best_neighbors) < k:
                best_neighbors.append((dist, node.point))
                best_neighbors.sort(key=lambda x: x[0])
            elif dist < best_neighbors[-1][0]:
                best_neighbors[-1] = (dist, node.point)
                best_neighbors.sort(key=lambda x: x[0])

            axis = node.axis
            diff = query[axis] - node.point[axis]

            near, far = (node.left, node.right) if diff <= 0 else (node.right, node.left)
            
            search(near)
            if len(best_neighbors) < k or abs(diff) < best_neighbors[-1][0]:
                search(far)

        search(self.root)
        return best_neighbors

    def radius_search(self, query, radius):
        """Finds all points within a fixed radius."""
        results = []

        def search(node):
            if node is None:
                return

            dist = np.linalg.norm(node.point - query)
            if dist <= radius:
                results.append((dist, node.point))

            axis = node.axis
            diff = query[axis] - node.point[axis]

            # Search branches if they could contain points within the radius
            if diff <= radius:
                search(node.left)
            if diff >= -radius:
                search(node.right)

        search(self.root)
        return sorted(results, key=lambda x: x[0])