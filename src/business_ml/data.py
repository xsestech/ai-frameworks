from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from .config import Features, StudyConfig, Task
from .retail import ORDERS

ROOT = Path(__file__).resolve().parents[2]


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


def purchase_sample(orders: pd.DataFrame, year: int, horizon: int) -> Sample:
    cutoff = pd.Timestamp(year, 9, 1)
    start = pd.Timestamp(year - 1, 12, 1)
    end = cutoff + pd.Timedelta(days=horizon)
    history = orders[orders.date.between(start, cutoff, inclusive="left")]
    future = orders.loc[orders.date.between(cutoff, end, inclusive="left"), "customer"]
    clients = history.groupby("customer").agg(
        last=("date", "max"),
        first=("date", "min"),
        orders=("date", "size"),
        spending=("amount", "sum"),
        units=("units", "sum"),
        products=("products", "sum"),
    )
    clients["recency"] = (cutoff - clients["last"]).dt.days
    clients["tenure"] = (cutoff - clients["first"]).dt.days
    features = clients[["recency", "tenure", "orders", "spending", "units", "products"]]
    return Sample(
        features.to_numpy(dtype=float),
        clients.index.isin(future).astype(int),
        clients.index.to_numpy(),
    )


def load_customers(config: StudyConfig) -> Dataset:
    orders = pd.read_csv(ORDERS, parse_dates=["date"])
    train = purchase_sample(orders, 2010, config.repeat_days)
    test = purchase_sample(orders, 2011, config.repeat_days)
    cv = StratifiedKFold(config.customer_folds, shuffle=True, random_state=config.seed)
    return Dataset(Task.CLASSIFICATION, train, test, tuple(cv.split(train.x, train.y)))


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
            case Features.BASKET:
                orders, spending = x[:, 2], x[:, 3]
                return np.column_stack((x, spending / orders))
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
