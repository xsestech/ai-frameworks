from typing import Protocol, Self

import numpy as np
from sklearn import neighbors

from .config import (
    KNNConfig,
    ModelConfig,
    Task,
)
from .models.knn import KNearestNeighbors


class Estimator(Protocol):
    def fit(self, x: np.ndarray, y: np.ndarray) -> Self: ...

    def predict(self, x: np.ndarray) -> np.ndarray: ...


class ModelFactory:
    def __init__(self, task: Task, seed: int):
        self.task = task
        self.seed = seed

    def custom(self, config: ModelConfig) -> Estimator:
        match config:
            case KNNConfig():
                return KNearestNeighbors(self.task, config)
            case _:
                raise TypeError(config)

    def sklearn(self, config: ModelConfig) -> Estimator:
        binary = self.task == Task.CLASSIFICATION
        if isinstance(config, KNNConfig):
            model = neighbors.KNeighborsClassifier if binary else neighbors.KNeighborsRegressor
            return model(
                n_neighbors=config.k,
                weights="distance" if config.distance_weights else "uniform",
                p=config.p,
            )
        raise TypeError(config)
