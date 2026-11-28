from datetime import datetime

import pandas as pd

from fraud_mlops.features import compute_card_features, compute_merchant_features


def _df(spark):
    rows = [
        ("T1", "C1", "M1", datetime(2026, 1, 1, 10), 100.0, "pos", 0),
        ("T2", "C1", "M1", datetime(2026, 1, 1, 12), 300.0, "online", 1),
        ("T3", "C1", "M2", datetime(2026, 1, 5, 9), 50.0, "pos", 0),
        ("T4", "C2", "M2", datetime(2026, 1, 20, 9), 70.0, "app", 0),
    ]
    cols = ["transaction_id", "card_id", "merchant_id", "ts", "amount", "channel", "is_international"]
    return spark.createDataFrame(pd.DataFrame(rows, columns=cols))


def test_card_features_point_in_time(spark):
    out = compute_card_features(_df(spark)).toPandas().set_index(["card_id", "feature_ts"])
    # Features del 1-ene quedan disponibles desde el 2-ene (sin fuga de información).
    jan2 = out.loc[("C1", pd.Timestamp("2026-01-02"))]
    assert jan2["txn_count_7d"] == 2
    assert jan2["amount_max_30d"] == 300.0
    assert jan2["intl_count_7d"] == 1
    jan6 = out.loc[("C1", pd.Timestamp("2026-01-06"))]
    assert jan6["txn_count_7d"] == 3
    assert abs(jan6["amount_avg_30d"] - 150.0) < 1e-9


def test_merchant_features(spark):
    merchants = spark.createDataFrame(
        pd.DataFrame({"merchant_id": ["M1", "M2", "M3"], "merchant_category": ["a", "b", "c"],
                      "merchant_risk_score": [0.1, 0.2, 0.3]})
    )
    out = compute_merchant_features(_df(spark), merchants).toPandas().set_index("merchant_id")
    assert out.loc["M3", "merchant_txn_count_30d"] == 0
    assert out.loc["M2", "merchant_txn_count_30d"] == 2
