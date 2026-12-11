from .config import (
    Family,
    Features,
    KNNConfig,
    ModelConfig,
    Task,
)


def candidates(family: Family, task: Task) -> list[ModelConfig]:
    binary = task == Task.CLASSIFICATION
    match family:
        case Family.KNN:
            transformed = Features.LOG if binary else Features.LEVEL
            return [
                KNNConfig(),
                KNNConfig(features=Features.SCALE),
                KNNConfig(features=transformed),
                KNNConfig(features=transformed, k=15),
                KNNConfig(features=transformed, k=15, distance_weights=True),
                KNNConfig(features=transformed, k=15, p=1),
                KNNConfig(features=transformed, k=35),
            ]
