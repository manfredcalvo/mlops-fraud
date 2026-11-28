from datetime import datetime

from fraud_mlops.data_generation import generate_cards, generate_merchants, generate_transactions


def _txns(**kwargs):
    cards = generate_cards(500)
    merchants = generate_merchants(50)
    return generate_transactions(cards, merchants, start=datetime(2026, 1, 1), n_days=10, txns_per_day=2000, **kwargs)


def test_schema_and_ids_unique():
    df = _txns()
    assert len(df) == 20_000
    assert df["transaction_id"].is_unique
    expected = {"transaction_id", "card_id", "merchant_id", "ts", "amount", "channel",
                "is_international", "hour_of_day", "is_fraud"}
    assert expected == set(df.columns)


def test_fraud_rate_is_realistic():
    rate = _txns()["is_fraud"].mean()
    assert 0.003 < rate < 0.05, rate


def test_drift_changes_distribution():
    base, drift = _txns(), _txns(inject_drift=True)
    assert drift["amount"].median() > base["amount"].median() * 1.4
    assert drift["is_international"].mean() > base["is_international"].mean() * 2


def test_deterministic_with_seed():
    assert _txns(seed=1).equals(_txns(seed=1))
