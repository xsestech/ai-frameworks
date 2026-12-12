from .config import (
    Family,
    Features,
    KNNConfig,
    LinearConfig,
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
        case Family.LINEAR if binary:
            return [
                LinearConfig(),
                LinearConfig(features=Features.SCALE),
                LinearConfig(features=Features.LOG),
                LinearConfig(features=Features.LOG, inverse_penalty=0.1),
                LinearConfig(features=Features.LOG, inverse_penalty=10),
            ]
        case Family.LINEAR:
            return [
                LinearConfig(),
                LinearConfig(features=Features.LEVEL),
                LinearConfig(features=Features.SUMMARY),
                LinearConfig(features=Features.SUMMARY, ridge=1000),
                LinearConfig(features=Features.SUMMARY, ridge=10000),
            ]
