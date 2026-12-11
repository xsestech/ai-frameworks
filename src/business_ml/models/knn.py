from typing import Self

import numpy as np

from ..config import KNNConfig, Task


class KNearestNeighbors:
    def __init__(self, task: Task, config: KNNConfig):
        self.task = task
        self.config = config

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        if self.config.k > len(x):
            raise ValueError("Число соседей превышает объём обучения")
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        return self

    def _predict_batch(self, x: np.ndarray) -> np.ndarray:
        distance = np.zeros((len(x), len(self.x)))
        for train, query in zip(self.x.T, x.T, strict=True):
            delta = query[:, None] - train
            distance += np.abs(delta) if self.config.p == 1 else delta * delta

        k = self.config.k
        indices = np.argpartition(distance, k - 1, axis=1)[:, :k]
        values = self.y[indices]
        if not self.config.distance_weights:
            return values.mean(axis=1)

        nearest = np.take_along_axis(distance, indices, axis=1)
        if self.config.p == 2:
            nearest = np.sqrt(nearest)
        exact = nearest == 0
        weights = 1 / np.where(exact, 1, nearest)
        weights = np.where(exact.any(axis=1, keepdims=True), exact, weights)
        return np.sum(values * weights, axis=1) / weights.sum(axis=1)

    def predict(self, x: np.ndarray) -> np.ndarray:
        scores = np.concatenate([self._predict_batch(x[i : i + 64]) for i in range(0, len(x), 64)])
        return (scores > 0.5).astype(int) if self.task == Task.CLASSIFICATION else scores
