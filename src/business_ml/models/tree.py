from dataclasses import dataclass
from typing import Self

import numpy as np

from ..config import Task, TreeConfig


@dataclass(slots=True)
class Node:
    feature: int
    threshold: float
    left: "Node | int"
    right: "Node | int"


class DecisionTree:
    def __init__(
        self,
        task: Task,
        config: TreeConfig,
        max_features: int | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.task = task
        self.config = config
        self.max_features = max_features
        self.rng = rng if rng is not None else np.random.default_rng(42)

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        self._leaves: list[float] = []
        self.root = self._grow(x, np.asarray(y, dtype=float), 0)
        self.values = np.array(self._leaves)
        return self

    def _best_split(self, x: np.ndarray, y: np.ndarray) -> tuple[int, float] | None:
        n, width = x.shape
        features = np.arange(width)
        if self.max_features and self.max_features < width:
            features = self.rng.permutation(width)
        selected = features[: self.max_features]
        values = x[:, selected]
        order = values.argsort(axis=0, kind="stable")
        sorted_x = np.take_along_axis(values, order, axis=0)
        minimum = self.config.leaf_size
        positions = np.arange(minimum, n - minimum + 1)
        valid = sorted_x[positions - 1] < sorted_x[positions]
        if not valid.any():
            for feature in features[len(selected) :]:
                split = self._best_split(x[:, [feature]], y)
                if split is not None:
                    return int(feature), split[1]
            return None

        counts = positions[:, None]
        left_sum = np.cumsum(y[order], axis=0)[positions - 1]
        gains = (left_sum - counts * y.mean()) ** 2 / (counts * (n - counts))
        gains[~valid] = -np.inf
        row, col = divmod(int(gains.argmax()), len(selected))
        cut = positions[row]
        threshold = (float(sorted_x[cut - 1, col]) + float(sorted_x[cut, col])) / 2
        return int(selected[col]), threshold

    def _grow(self, x: np.ndarray, y: np.ndarray, depth: int) -> Node | int:
        stop = (
            depth == self.config.depth
            or len(y) < 2 * self.config.leaf_size
            or y.max() - y.min() < 1e-12
        )
        split = None if stop else self._best_split(x, y)
        if split is None:
            self._leaves.append(float(y.mean()))
            return len(self._leaves) - 1
        feature, threshold = split
        left = x[:, feature] <= threshold
        return Node(
            feature,
            threshold,
            self._grow(x[left], y[left], depth + 1),
            self._grow(x[~left], y[~left], depth + 1),
        )

    def apply(self, x: np.ndarray) -> np.ndarray:
        leaves = np.empty(len(x), dtype=int)
        stack = [(self.root, np.arange(len(x)))]
        while stack:
            node, rows = stack.pop()
            if isinstance(node, int):
                leaves[rows] = node
                continue
            left = x[rows, node.feature] <= node.threshold
            if left.any():
                stack.append((node.left, rows[left]))
            if not left.all():
                stack.append((node.right, rows[~left]))
        return leaves

    def scores(self, x: np.ndarray) -> np.ndarray:
        return self.values[self.apply(x)]

    def predict(self, x: np.ndarray) -> np.ndarray:
        scores = self.scores(x)
        return (scores > 0.5).astype(int) if self.task == Task.CLASSIFICATION else scores
