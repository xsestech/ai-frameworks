from typing import Protocol, Self

import numpy as np
from sklearn import linear_model, neighbors

from .config import (
    KNNConfig,
    LinearConfig,
    ModelConfig,
    Task,
)
from .models.knn import KNearestNeighbors
from .models.linear import LinearRegression, LogisticRegression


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
            case LinearConfig() if self.task == Task.CLASSIFICATION:
                return LogisticRegression(config.inverse_penalty)
            case LinearConfig():
                return LinearRegression(config.ridge)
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
        if isinstance(config, LinearConfig):
            if binary:
                return linear_model.LogisticRegression(
                    C=config.inverse_penalty, max_iter=3000, tol=1e-8, random_state=self.seed
                )
            return (
                linear_model.Ridge(alpha=config.ridge)
                if config.ridge
                else linear_model.LinearRegression()
            )
        raise TypeError(config)
