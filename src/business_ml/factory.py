from typing import Protocol, Self

import numpy as np
from sklearn import ensemble, linear_model, neighbors, tree

from .config import (
    BoostingConfig,
    ForestConfig,
    KNNConfig,
    LinearConfig,
    ModelConfig,
    Task,
    TreeConfig,
)
from .models.boosting import GradientBoosting
from .models.forest import RandomForest
from .models.knn import KNearestNeighbors
from .models.linear import LinearRegression, LogisticRegression
from .models.tree import DecisionTree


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
            case ForestConfig():
                return RandomForest(self.task, config, self.seed)
            case BoostingConfig():
                return GradientBoosting(self.task, config)
            case TreeConfig():
                return DecisionTree(self.task, config)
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
        if not isinstance(config, TreeConfig):
            raise TypeError(config)
        options = dict(
            max_depth=config.depth, min_samples_leaf=config.leaf_size, random_state=self.seed
        )
        if isinstance(config, ForestConfig):
            model = ensemble.RandomForestClassifier if binary else ensemble.RandomForestRegressor
            return model(n_estimators=config.trees, max_features=config.max_features, **options)
        if isinstance(config, BoostingConfig):
            model = (
                ensemble.GradientBoostingClassifier
                if binary
                else ensemble.GradientBoostingRegressor
            )
            return model(n_estimators=config.trees, learning_rate=config.rate, **options)
        model = tree.DecisionTreeClassifier if binary else tree.DecisionTreeRegressor
        return model(**options)
