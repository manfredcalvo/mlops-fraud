import pytest

from fraud_mlops.serving import plan_traffic
from fraud_mlops.validation import (
    ValidationReport,
    binary_metrics,
    check_against_champion,
    check_slice_gap,
    check_thresholds,
)


def test_binary_metrics():
    m = binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5


def test_report_pass_and_fail():
    r = ValidationReport()
    check_thresholds({"recall": 0.7, "precision": 0.2}, {"recall": 0.5, "precision": 0.3}, r)
    assert not r.passed
    assert r.failures == ["min_precision"]


def test_first_version_passes_champion_check():
    r = ValidationReport()
    check_against_champion({"f1": 0.4}, None, "f1", 0.01, r)
    assert r.passed


def test_challenger_worse_than_champion_fails():
    r = ValidationReport()
    check_against_champion({"f1": 0.40}, {"f1": 0.50}, "f1", 0.02, r)
    assert not r.passed


def test_slice_gap():
    r = ValidationReport()
    check_slice_gap({"pos": 0.8, "online": 0.3}, 0.3, r)
    assert not r.passed


@pytest.mark.parametrize(
    "champion,challenger,pct,expected",
    [
        (None, "1", 10, [("champion", "1", 100)]),
        ("1", "2", 10, [("champion", "1", 90), ("challenger", "2", 10)]),
        ("2", None, 10, [("champion", "2", 100)]),
        ("2", "2", 10, [("champion", "2", 100)]),
    ],
)
def test_plan_traffic(champion, challenger, pct, expected):
    plan = plan_traffic(champion, challenger, pct)
    assert [(p.name, p.version, p.traffic) for p in plan] == expected
    assert sum(p.traffic for p in plan) == 100


def test_plan_traffic_invalid():
    with pytest.raises(ValueError):
        plan_traffic("1", "2", 150)


def test_parse_config_full_and_short_names():
    from fraud_mlops.config import parse_config

    full = parse_config("x", "y", "lab_user.prod.fraud_detector")
    assert (full.catalog, full.schema, full.model_name) == ("lab_user", "prod", "lab_user.prod.fraud_detector")
    short = parse_config("lab_user", "dev", "fraud_detector")
    assert short.model_name == "lab_user.dev.fraud_detector"
    assert short.endpoint_name == "fraud-detector-dev"
    assert short.online_table(short.card_features_table) == "lab_user.dev.card_features_online"


def test_preprocessor_handles_pandas_nullable_ints():
    """Regresión: score_batch entrega enteros nulos como Int64 + pandas.NA."""
    import pandas as pd

    from fraud_mlops.training import build_preprocessor

    df = pd.DataFrame({
        "txn_count_7d": pd.array([1, None, 3], dtype="Int64"),
        "amount": [10.0, 20.0, 30.0],
        "channel": ["pos", None, "online"],
    })
    out = build_preprocessor(["txn_count_7d", "amount"], ["channel"]).fit_transform(df)
    assert out.shape[0] == 3
    assert float(out[1, 0]) == -1.0  # nulo -> centinela "sin historial"
