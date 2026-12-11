from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, train_test_split
from sklearn.preprocessing import StandardScaler

from .config import Features, StudyConfig, Task

ROOT = Path(__file__).resolve().parents[2]
SPENDING = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]


@dataclass(frozen=True)
class Sample:
    x: np.ndarray
    y: np.ndarray
    ids: np.ndarray

    def take(self, indices: np.ndarray) -> "Sample":
        return Sample(self.x[indices], self.y[indices], self.ids[indices])


@dataclass(frozen=True)
class Dataset:
    task: Task
    train: Sample
    test: Sample
    folds: tuple[tuple[np.ndarray, np.ndarray], ...]


def load_customers(config: StudyConfig) -> Dataset:
    frame = pd.read_csv(ROOT / "data/classification/wholesale_customers.csv")
    sample = Sample(
        frame[SPENDING].to_numpy(dtype=float),
        (frame["Channel"] == 2).to_numpy(dtype=int),
        frame.index.to_numpy(),
    )
    train_ids, test_ids = train_test_split(
        sample.ids,
        test_size=config.customer_test_size,
        random_state=config.seed,
        stratify=sample.y,
    )
    train = sample.take(train_ids)
    cv = StratifiedKFold(config.customer_folds, shuffle=True, random_state=config.seed)
    return Dataset(
        Task.CLASSIFICATION, train, sample.take(test_ids), tuple(cv.split(train.x, train.y))
    )


def sales_windows(sales: np.ndarray, history: int) -> Sample:
    windows = np.lib.stride_tricks.sliding_window_view(sales, history + 1, axis=1)
    by_week = windows.transpose(1, 0, 2).reshape(-1, history + 1)
    weeks = np.repeat(np.arange(history, sales.shape[1]), len(sales))
    return Sample(by_week[:, :-1], by_week[:, -1], weeks)


def load_sales(config: StudyConfig) -> Dataset:
    frame = pd.read_csv(ROOT / "data/regression/sales_weekly.csv")
    sales = frame[[f"W{i}" for i in range(52)]].to_numpy(dtype=float)
    sample = sales_windows(sales, config.history)
    cutoff = sales.shape[1] - config.horizon_block
    train = sample.take(sample.ids < cutoff)
    test = sample.take(sample.ids >= cutoff)
    weeks = np.unique(train.ids)
    splitter = TimeSeriesSplit(config.week_folds, test_size=config.horizon_block)
    folds = tuple(
        (np.flatnonzero(train.ids < weeks[val[0]]), np.flatnonzero(np.isin(train.ids, weeks[val])))
        for _, val in splitter.split(weeks)
    )
    return Dataset(Task.REGRESSION, train, test, folds)


class FeatureBuilder:
    def __init__(self, mode: Features):
        self.mode = mode
        self.scaler = StandardScaler() if mode in (Features.SCALE, Features.LOG) else None

    def _derive(self, x: np.ndarray) -> np.ndarray:
        match self.mode:
            case Features.LOG:
                return np.log1p(x)
            case Features.SHARES:
                total = x.sum(axis=1, keepdims=True)
                return np.column_stack((x, x / np.maximum(total, 1)))
            case Features.LEVEL | Features.SUMMARY:
                half = x.shape[1] // 2
                level = x.mean(axis=1)
                trend = x[:, -half:].mean(axis=1) - x[:, :half].mean(axis=1)
                if self.mode == Features.LEVEL:
                    return np.column_stack((level, trend))
                return np.column_stack((x, level, trend, x.std(axis=1)))
            case _:
                return x

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        values = self._derive(x)
        return self.scaler.fit_transform(values) if self.scaler else values

    def transform(self, x: np.ndarray) -> np.ndarray:
        values = self._derive(x)
        return self.scaler.transform(values) if self.scaler else values
