from typing import Self

import numpy as np

from ..config import BoostingConfig, Task
from .linear import sigmoid
from .tree import DecisionTree


class GradientBoosting:
    def __init__(self, task: Task, config: BoostingConfig):
        self.task = task
        self.config = config

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        binary = self.task == Task.CLASSIFICATION
        mean = float(y.mean())
        if binary and not 0 < mean < 1:
            raise ValueError("Для обучения нужны оба класса")
        self.initial = np.log(mean / (1 - mean)) if binary else mean
        scores = np.full(len(y), self.initial, dtype=float)
        self.trees = []
        for _ in range(self.config.trees):
            prediction = sigmoid(scores) if binary else scores
            residual = y - prediction
            tree = DecisionTree(Task.REGRESSION, self.config).fit(x, residual)
            leaves = tree.apply(x)
            if binary:
                gradient = np.bincount(leaves, weights=residual)
                curvature = np.bincount(leaves, weights=prediction * (1 - prediction))
                tree.values = np.divide(
                    gradient, curvature, out=np.zeros_like(gradient), where=curvature > 1e-12
                )
            scores += self.config.rate * tree.values[leaves]
            self.trees.append(tree)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        scores = np.full(len(x), self.initial, dtype=float)
        for tree in self.trees:
            scores += self.config.rate * tree.predict(x)
        return (scores >= 0).astype(int) if self.task == Task.CLASSIFICATION else scores
