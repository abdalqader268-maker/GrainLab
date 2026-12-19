"""Second from-scratch classifier, matching the course's unweighted k-NN."""
import numpy as np


class Neighbors:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X = np.array(X, dtype=float)
        self.y = np.array(y, dtype=int)
        if not 1 <= self.k <= len(y) or self.k % 2 == 0:
            raise ValueError("Choose an odd k between 1 and the training set size.")
        if self.X.ndim != 2 or self.y.shape != (len(self.X),) or not set(y) <= {0, 1}:
            raise ValueError("Expected one binary label per training point.")
        return self

    def predict(self, X):
        votes = []
        for point in np.asarray(X, dtype=float):
            # Squared distance gives the same ranking as Euclidean distance.
            distance = ((self.X - point) ** 2).sum(axis=1)
            nearest = np.argsort(distance, kind="stable")[:self.k]
            votes.append(int(self.y[nearest].sum() > self.k / 2))
        return np.array(votes)
