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


def test_catalog_from_user_vocareum():
    from fraud_mlops.config import catalog_from_user

    assert catalog_from_user("labuser18651433_1795876722@vocareum.com") == "labuser18651433_1795876722_vocareum_com"
    assert catalog_from_user("  Ana.Perez-1@Empresa.co ") == "ana_perez_1_empresa_co"


def test_parse_config_derives_empty_catalog_from_user():
    import pytest

    from fraud_mlops.config import needs_user, parse_config

    user = "labuser1_2@vocareum.com"
    # Widget de catálogo vacío
    assert parse_config("", "dev", "fraud_detector", user_name=user).catalog == "labuser1_2_vocareum_com"
    # Nombre completo con catálogo vacío (default del bundle sin BUNDLE_VAR_catalog)
    cfg = parse_config("", "x", ".stage.fraud_detector", user_name=user)
    assert cfg.model_name == "labuser1_2_vocareum_com.stage.fraud_detector"
    # Un catálogo explícito (Azure DevOps) tiene prioridad y no necesita usuario
    assert parse_config("demo_cat", "dev", "fraud_detector").catalog == "demo_cat"
    assert parse_config("", "x", "demo_cat.prod.fraud_detector").catalog == "demo_cat"
    assert needs_user("", "fraud_detector") and needs_user("", ".dev.fraud_detector")
    assert not needs_user("demo_cat", "fraud_detector") and not needs_user("", "demo_cat.dev.fraud_detector")
    with pytest.raises(ValueError):
        parse_config("", "dev", "fraud_detector")


def test_user_suffix_dns_safe_and_bounded():
    from fraud_mlops.config import user_suffix

    assert user_suffix("labuser18651433_1795876722@vocareum.com") == "labuser18651433-1795876722"
    assert user_suffix("Ana.Perez@empresa.co") == "ana-perez"
    long_a = user_suffix("a" * 40 + "x@vocareum.com")
    long_b = user_suffix("a" * 40 + "y@vocareum.com")
    assert len(long_a) <= 30 and long_a != long_b  # recortado + hash: sigue siendo único


def test_per_user_names_only_with_the_users_own_catalog():
    from fraud_mlops.config import parse_config

    user = "labuser18651433_1795876722@vocareum.com"
    own = "labuser18651433_1795876722_vocareum_com"
    sfx = "labuser18651433-1795876722"
    # Catálogo derivado (widget vacío) -> nombres por usuario
    cfg = parse_config("", "dev", "fraud_detector", user_name=user)
    assert cfg.endpoint_name == f"fraud-detector-dev-{sfx}"
    assert cfg.online_store_name == f"fraud-online-store-{sfx}"
    # Mismo resultado cuando el deployment job envía el nombre completo (catálogo "explícito")
    cfg = parse_config("", "x", f"{own}.dev.fraud_detector", user_name=user)
    assert cfg.endpoint_name == f"fraud-detector-dev-{sfx}"
    assert len(cfg.endpoint_name) <= 63 and len(cfg.online_store_name) <= 63
    # Catálogo compartido (demo / Azure DevOps): sin sufijo, aunque se conozca el usuario
    cfg = parse_config("demo_cat", "stage", "fraud_detector", user_name=user)
    assert (cfg.endpoint_name, cfg.online_store_name) == ("fraud-detector-stage", "fraud-online-store")
    cfg = parse_config("demo_cat", "prod", "fraud_detector")
    assert cfg.endpoint_name == "fraud-detector-prod"
