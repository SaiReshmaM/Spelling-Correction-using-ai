import unittest
import numpy as np
from kdtree import KDTree

class TestKDTree(unittest.TestCase):
    def test_basic_search(self):
        points = np.array([[2, 3], [5, 4], [9, 6], [4, 7], [8, 1], [7, 2]])
        tree = KDTree(points)
        query = np.array([9, 6])
        result = tree.k_nearest(query, k=1)
        
        self.assertEqual(result[0][0], 0.0)
        np.testing.assert_array_equal(result[0][1], [9, 6])

if __name__ == "__main__":
    unittest.main()