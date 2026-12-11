from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveFloat, PositiveInt


class Task(StrEnum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"


class Family(StrEnum):
    KNN = "KNN"
    LINEAR = "Линейные модели"
    TREE = "Дерево"
    FOREST = "Случайный лес"
    BOOSTING = "Градиентный бустинг"


class Features(StrEnum):
    RAW = "Исходные"
    SCALE = "Стандартизация"
    LOG = "log1p и стандартизация"
    SHARES = "Расходы и доли"
    SUMMARY = "Лаги и статистики"
    LEVEL = "Среднее и тренд"


class Config(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class StudyConfig(Config):
    seed: int = Field(default=42, ge=0)
    customer_folds: int = Field(default=5, ge=2)
    customer_test_size: float = Field(default=0.2, gt=0, lt=1)
    history: int = Field(default=8, ge=2)
    week_folds: int = Field(default=3, ge=2)
    horizon_block: PositiveInt = 4


class ModelConfig(Config):
    features: Features = Features.RAW


class KNNConfig(ModelConfig):
    k: PositiveInt = 5
    distance_weights: bool = False
    p: Literal[1, 2] = 2


class LinearConfig(ModelConfig):
    inverse_penalty: PositiveFloat = 1.0
    ridge: NonNegativeFloat = 0.0


class TreeConfig(ModelConfig):
    depth: PositiveInt | None = None
    leaf_size: PositiveInt = 1


class ForestConfig(TreeConfig):
    trees: PositiveInt = 100
    max_features: Literal["sqrt"] | Annotated[float, Field(gt=0, le=1)] = 1.0


class BoostingConfig(TreeConfig):
    depth: PositiveInt = 3
    trees: PositiveInt = 100
    rate: PositiveFloat = 0.1
