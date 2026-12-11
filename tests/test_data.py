import numpy as np

from business_ml.config import Features, StudyConfig
from business_ml.data import FeatureBuilder, load_customers, load_sales, sales_windows


def test_customers_stay_in_one_partition():
    data = load_customers(StudyConfig())
    assert len(data.train.y) + len(data.test.y) == 440
    assert not np.intersect1d(data.train.ids, data.test.ids).size
    for train, valid in data.folds:
        assert not np.intersect1d(train, valid).size
        assert set(data.train.y[valid]) == {0, 1}


def test_sales_use_past_of_same_product_only():
    sales = np.array([[1, 2, 3, 4], [10, 20, 30, 40]])
    sample = sales_windows(sales, history=2)
    np.testing.assert_array_equal(sample.ids, [2, 2, 3, 3])
    np.testing.assert_array_equal(sample.x, [[1, 2], [10, 20], [2, 3], [20, 30]])
    np.testing.assert_array_equal(sample.y, [3, 30, 4, 40])


def test_weekly_folds_respect_time_order():
    data = load_sales(StudyConfig())
    assert data.train.ids.max() == 47
    np.testing.assert_array_equal(np.unique(data.test.ids), [48, 49, 50, 51])
    assert len(data.test.y) == 811 * 4
    for train, valid in data.folds:
        assert data.train.ids[train].max() < data.train.ids[valid].min()
        assert len(valid) == 811 * 4


def test_scaler_uses_training_distribution_only():
    builder = FeatureBuilder(Features.SCALE)
    builder.fit_transform(np.array([[1.0], [3.0]]))
    np.testing.assert_allclose(builder.transform(np.array([[10.0]])), [[8.0]])
