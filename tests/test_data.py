import numpy as np
import pandas as pd

from business_ml.config import Features, StudyConfig
from business_ml.data import (
    FeatureBuilder,
    load_customers,
    load_sales,
    purchase_sample,
    sales_windows,
)
from business_ml.retail import aggregate_orders


def test_customer_snapshots_and_validation_folds():
    data = load_customers(StudyConfig())
    for sample, size, positives in [(data.train, 3299, 1924), (data.test, 3314, 1859)]:
        assert len(np.unique(sample.ids)) == len(sample.ids) == size
        assert sample.y.sum() == positives
        assert sample.x.shape == (size, 6)
        assert np.isfinite(sample.x).all()
        assert (sample.x[:, 0] <= sample.x[:, 1]).all()
    for train, valid in data.folds:
        assert not np.intersect1d(data.train.ids[train], data.train.ids[valid]).size
        assert set(data.train.y[valid]) == {0, 1}


def test_purchases_in_forecast_window_only_change_labels():
    orders = pd.DataFrame(
        {
            "customer": [1, 2, 3, 4, 1, 2, 3, 5],
            "date": pd.to_datetime(
                [
                    "2010-08-31",
                    "2010-07-01",
                    "2009-12-01",
                    "2009-11-30",
                    "2010-09-01",
                    "2010-11-29",
                    "2010-11-30",
                    "2010-10-10",
                ]
            ),
            "amount": [10, 20, 30, 40, 1000, 900, 800, 700],
            "units": 1,
            "products": 1,
        }
    )
    sample = purchase_sample(orders, 2010, 90)
    before = purchase_sample(orders.iloc[:4], 2010, 90)
    np.testing.assert_array_equal(sample.ids, [1, 2, 3])
    np.testing.assert_array_equal(sample.x, before.x)
    np.testing.assert_array_equal(sample.y, [1, 1, 0])
    np.testing.assert_array_equal(before.y, [0, 0, 0])


def test_aggregate_valid_items_by_invoice():
    lines = pd.DataFrame(
        {
            "Customer ID": [1, 1, 1, 1, None, 1, 1],
            "Invoice": ["10", "10", "C11", "12", "13", "14", "15"],
            "InvoiceDate": pd.Timestamp("2010-03-01"),
            "StockCode": ["12345", "12346B", "12345", "POST", "12345", "12345", "12345"],
            "Price": [2, 3, 4, 5, 6, 0, 7],
            "Quantity": [3, 1, 1, 1, 1, 1, -1],
        }
    )
    orders = aggregate_orders(lines)
    assert orders[["amount", "units", "products"]].values.tolist() == [[9, 4, 2]]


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
