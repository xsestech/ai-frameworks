from .config import (
    BoostingConfig,
    Family,
    Features,
    ForestConfig,
    KNNConfig,
    LinearConfig,
    ModelConfig,
    Task,
    TreeConfig,
)


def candidates(family: Family, task: Task) -> list[ModelConfig]:
    binary = task == Task.CLASSIFICATION
    enriched = Features.BASKET if binary else Features.SUMMARY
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
        case Family.TREE:
            depth = 3 if binary else 6
            return [
                TreeConfig(),
                TreeConfig(depth=depth),
                TreeConfig(depth=depth, leaf_size=5),
                TreeConfig(features=enriched, depth=depth, leaf_size=5),
                TreeConfig(features=enriched, depth=depth + 2, leaf_size=10),
            ]
        case Family.FOREST:
            width = "sqrt" if binary else 1.0
            depth = 5 if binary else 8
            return [
                ForestConfig(max_features=width),
                ForestConfig(max_features=width, depth=depth, leaf_size=4),
                ForestConfig(features=enriched, max_features=width, depth=depth, leaf_size=4),
                ForestConfig(
                    features=enriched, max_features=0.75, depth=depth, leaf_size=4, trees=60
                ),
            ]
        case Family.BOOSTING:
            return [
                BoostingConfig(),
                BoostingConfig(depth=2),
                BoostingConfig(depth=2, rate=0.05, trees=160),
                BoostingConfig(features=enriched, depth=2, rate=0.05, trees=160),
                BoostingConfig(features=enriched, depth=1, rate=0.1, trees=80),
            ]
