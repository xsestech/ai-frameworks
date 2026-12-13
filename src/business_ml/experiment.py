from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)

from .candidates import candidates
from .config import Family, KNNConfig, LinearConfig, ModelConfig, Task
from .data import ROOT, Dataset, FeatureBuilder, Sample
from .factory import Estimator, ModelFactory

BASE = "sklearn · база"
TUNED = "sklearn · подбор"
CUSTOM = "NumPy · база"
CUSTOM_TUNED = "NumPy · подбор"
VARIANTS = [BASE, TUNED, CUSTOM, CUSTOM_TUNED]
CLASS_METRICS = ["F1-macro", "Accuracy", "Precision", "Recall"]
REG_METRICS = ["MAE", "RMSE", "R²"]
TIMINGS = ["Обучение, мс", "Прогноз, мс"]


def primary_score(task: Task, y: np.ndarray, prediction: np.ndarray) -> float:
    if task == Task.CLASSIFICATION:
        return f1_score(y, prediction, average="macro")
    return mean_absolute_error(y, prediction)


def metrics(task: Task, y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    if task == Task.CLASSIFICATION:
        tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
        return {
            "F1-macro": primary_score(task, y, prediction),
            "Accuracy": accuracy_score(y, prediction),
            "Precision": precision_score(y, prediction, zero_division=0),
            "Recall": recall_score(y, prediction, zero_division=0),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
        }
    return {
        "MAE": primary_score(task, y, prediction),
        "RMSE": root_mean_squared_error(y, prediction),
        "R²": r2_score(y, prediction),
    }


def describe(config: ModelConfig, task: Task) -> str:
    if isinstance(config, KNNConfig):
        weights = "1/d" if config.distance_weights else "равные"
        return f"k={config.k}, p={config.p}, веса {weights}"
    if isinstance(config, LinearConfig):
        if task == Task.CLASSIFICATION:
            return f"C={config.inverse_penalty:g}"
        return f"α={config.ridge:g}"
    fields = config.model_dump(exclude={"features"})
    labels = {"leaf_size": "leaf", "max_features": "features"}
    return ", ".join(
        f"{labels.get(key, key)}={value if value is not None else '∞'}"
        for key, value in fields.items()
    )


@dataclass(frozen=True)
class Search:
    best: ModelConfig
    scores: pd.DataFrame


class Experiment:
    def __init__(self, family: Family, dataset: Dataset, seed: int):
        self.family = family
        self.data = dataset
        self.factory = ModelFactory(dataset.task, seed)
        self.options = candidates(family, dataset.task)
        self.base = self.options[0]
        self.results = {}

    @property
    def metric(self) -> str:
        return "F1-macro" if self.data.task == Task.CLASSIFICATION else "MAE"

    def _validate(self, config: ModelConfig, train: Sample, valid: Sample) -> float:
        features = FeatureBuilder(config.features)
        model = self.factory.sklearn(config)
        model.fit(features.fit_transform(train.x), train.y)
        prediction = model.predict(features.transform(valid.x))
        return primary_score(self.data.task, valid.y, prediction)

    def search(self) -> Search:
        rows = []
        for config in self.options:
            scores = [
                self._validate(config, self.data.train.take(train), self.data.train.take(valid))
                for train, valid in self.data.folds
            ]
            rows.append(
                {
                    "Признаки": config.features.value,
                    "Параметры": describe(config, self.data.task),
                    self.metric: np.mean(scores),
                    "σ": np.std(scores),
                }
            )
        frame = pd.DataFrame(rows)
        best = (
            frame[self.metric].idxmax()
            if self.data.task == Task.CLASSIFICATION
            else frame[self.metric].idxmin()
        )
        frame["Выбор"] = np.where(frame.index == best, "✓", "")
        return Search(self.options[best], frame.round(4))

    def evaluate(
        self,
        label: str,
        config: ModelConfig,
        build: Callable[[ModelConfig], Estimator],
    ) -> None:
        train, test = self.data.train, self.data.test
        features = FeatureBuilder(config.features)
        model = build(config)
        start = perf_counter()
        model.fit(features.fit_transform(train.x), train.y)
        fitted = perf_counter()
        prediction = model.predict(features.transform(test.x))
        finished = perf_counter()
        self.results[label] = {
            "Признаки": config.features.value,
            "Параметры": describe(config, self.data.task),
            **metrics(self.data.task, test.y, prediction),
            TIMINGS[0]: (fitted - start) * 1000,
            TIMINGS[1]: (finished - fitted) * 1000,
        }

    def table(self, *labels: str) -> pd.DataFrame:
        columns = CLASS_METRICS if self.data.task == Task.CLASSIFICATION else REG_METRICS
        frame = pd.DataFrame.from_dict(self.results, orient="index").loc[list(labels), columns]
        if len(labels) > 1:
            frame[f"Δ {self.metric}"] = frame[self.metric] - frame[self.metric].iloc[0]
        return frame.round(4)

    def save(self) -> None:
        frame = pd.DataFrame.from_dict(self.results, orient="index").loc[VARIANTS]
        path = result_path(self.family, self.data.task)
        path.parent.mkdir(exist_ok=True)
        frame.to_csv(path, index_label="Вариант")


def result_path(family: Family, task: Task) -> Path:
    return ROOT / "results" / f"{family.name.lower()}_{task.value}.csv"


def collect(task: Task) -> pd.DataFrame:
    frames = {}
    for family in Family:
        frame = pd.read_csv(result_path(family, task), index_col="Вариант")
        if frame.index.tolist() != VARIANTS:
            raise ValueError(f"Неполные результаты для {family.value}")
        frames[family.value] = frame
    return pd.concat(frames, names=["Модель", "Вариант"])
