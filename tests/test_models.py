import numpy as np
import pytest
from pydantic import ValidationError

from business_ml.config import (
    BoostingConfig,
    ForestConfig,
    KNNConfig,
    LinearConfig,
    Task,
    TreeConfig,
)
from business_ml.factory import ModelFactory


@pytest.mark.parametrize("task", Task)
@pytest.mark.parametrize(
    "settings",
    [
        KNNConfig(k=7),
        KNNConfig(k=5, distance_weights=True, p=1),
        LinearConfig(),
        LinearConfig(ridge=3.0, inverse_penalty=0.25),
        TreeConfig(depth=1),
        BoostingConfig(depth=1, trees=5),
    ],
)
def test_matches_reference_on_separated_groups(task, settings):
    rng = np.random.default_rng(42)
    x = rng.uniform(-5, 5, size=(100, 1))
    y = (x[:, 0] > 0).astype(int) if task == Task.CLASSIFICATION else 3 * x[:, 0] + 1
    query = np.array([[-3.2], [-1.4], [1.9], [3.7]])
    factory = ModelFactory(task, 42)
    result = factory.custom(settings).fit(x, y).predict(query)
    reference = factory.sklearn(settings).fit(x, y).predict(query)
    np.testing.assert_allclose(result, reference, atol=1e-8)


def test_weighted_neighbors_only_use_exact_matches():
    model = ModelFactory(Task.REGRESSION, 42).custom(KNNConfig(k=3, distance_weights=True))
    model.fit(np.array([[0], [0], [1]]), np.array([3, 5, 100]))
    np.testing.assert_allclose(model.predict(np.array([[0]])), [4])


@pytest.mark.parametrize("task", Task)
def test_forest_learns_and_reproduces_predictions(task):
    x = np.arange(100).reshape(-1, 1)
    y = (x[:, 0] > 50).astype(int) if task == Task.CLASSIFICATION else x[:, 0]
    model = ModelFactory(task, 10).custom(ForestConfig(trees=10, depth=6))
    predicted = model.fit(x, y).predict(x)
    repeated = model.fit(x, y).predict(x)
    np.testing.assert_array_equal(predicted, repeated)
    assert np.mean(np.abs(predicted - y)) < np.mean(np.abs(y - y.mean())) / 5


def test_identical_features_make_a_single_leaf():
    tree = ModelFactory(Task.REGRESSION, 42).custom(TreeConfig())
    x = np.ones((4, 3))
    np.testing.assert_allclose(tree.fit(x, np.arange(4)).predict(x), 1.5)


def test_invalid_config_is_rejected():
    with pytest.raises(ValidationError):
        ForestConfig(max_features=1.5)
    with pytest.raises(ValidationError):
        KNNConfig(k=0)
