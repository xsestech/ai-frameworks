from typing import Self

import numpy as np

from ..config import ForestConfig, Task
from .tree import DecisionTree


class RandomForest:
    def __init__(self, task: Task, config: ForestConfig, seed: int):
        self.task = task
        self.config = config
        self.seed = seed

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        rng = np.random.default_rng(self.seed)
        width = x.shape[1]
        fraction = self.config.max_features
        features = int(np.sqrt(width)) if fraction == "sqrt" else max(1, int(width * fraction))
        self.trees = []
        for _ in range(self.config.trees):
            rows = rng.integers(len(y), size=len(y))
            tree = DecisionTree(self.task, self.config, features, rng)
            self.trees.append(tree.fit(x[rows], y[rows]))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        scores = np.mean([tree.scores(x) for tree in self.trees], axis=0)
        return (scores > 0.5).astype(int) if self.task == Task.CLASSIFICATION else scores
