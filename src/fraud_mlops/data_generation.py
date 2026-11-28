"""Generador de datos sintéticos de transacciones con tarjeta (pandas/numpy puro).

- `generate_cards` / `generate_merchants`: dimensiones.
- `generate_transactions`: transacciones con etiqueta `is_fraud` (~1-2 %).
- `inject_drift=True` simula un cambio de comportamiento (montos más altos, más
  canal online/internacional y un patrón nuevo de fraude en transferencias P2P),
  útil para demostrar el monitoreo y el reentrenamiento automático.

Los montos están en pesos colombianos (COP).
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

MERCHANT_CATEGORIES = {
    # categoría: (riesgo base, monto medio relativo)
    "supermercado": (0.05, 1.0),
    "restaurante": (0.08, 0.8),
    "combustible": (0.10, 0.9),
    "farmacia": (0.05, 0.5),
    "ropa": (0.15, 1.5),
    "entretenimiento": (0.20, 1.2),
    "electronica": (0.55, 4.0),
    "viajes": (0.45, 5.0),
    "joyeria": (0.65, 6.0),
    "transferencias_p2p": (0.35, 2.0),
}
CHANNELS = ["pos", "online", "app", "atm"]
CHANNEL_PROBS = [0.50, 0.25, 0.18, 0.07]
SEGMENTS = ["masivo", "preferencial", "personal_plus", "pyme"]


def generate_cards(n_cards: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    segment = rng.choice(SEGMENTS, size=n_cards, p=[0.6, 0.2, 0.1, 0.1])
    seg_mult = pd.Series(segment).map(
        {"masivo": 1.0, "preferencial": 2.2, "personal_plus": 3.5, "pyme": 2.8}
    ).to_numpy()
    avg_amount = np.round(rng.lognormal(mean=np.log(85_000), sigma=0.5, size=n_cards) * seg_mult, -2)
    return pd.DataFrame(
        {
            "card_id": [f"C{i:06d}" for i in range(n_cards)],
            "segment": segment,
            "customer_age": rng.integers(18, 80, size=n_cards),
            "typical_amount": avg_amount,
            "intl_propensity": rng.beta(1, 25, size=n_cards),
            "online_propensity": rng.beta(2, 5, size=n_cards),
        }
    )


def generate_merchants(n_merchants: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    cats = list(MERCHANT_CATEGORIES)
    category = rng.choice(cats, size=n_merchants)
    base_risk = np.array([MERCHANT_CATEGORIES[c][0] for c in category])
    risk = np.clip(base_risk + rng.normal(0, 0.08, size=n_merchants), 0.01, 0.99)
    return pd.DataFrame(
        {
            "merchant_id": [f"M{i:05d}" for i in range(n_merchants)],
            "merchant_category": category,
            "merchant_risk_score": np.round(risk, 3),
            "city": rng.choice(
                ["Medellín", "Bogotá", "Cali", "Barranquilla", "Cartagena", "Bucaramanga"],
                size=n_merchants,
            ),
        }
    )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_transactions(
    cards: pd.DataFrame,
    merchants: pd.DataFrame,
    start: datetime,
    n_days: int,
    txns_per_day: int = 3300,
    seed: int = 7,
    inject_drift: bool = False,
    id_offset: int = 0,
) -> pd.DataFrame:
    """Genera `n_days * txns_per_day` transacciones a partir de `start`."""
    rng = np.random.default_rng(seed)
    n = int(n_days * txns_per_day)

    card_idx = rng.integers(0, len(cards), size=n)
    merch_idx = rng.integers(0, len(merchants), size=n)
    c = cards.iloc[card_idx].reset_index(drop=True)
    m = merchants.iloc[merch_idx].reset_index(drop=True)

    # Marca de tiempo: perfil horario realista (poco tráfico de madrugada).
    hour_weights = np.array([1, 0.6, 0.4, 0.3, 0.3, 0.5, 1.5, 3, 4, 5, 5, 5,
                             6, 6, 5, 5, 5, 6, 7, 7, 6, 4, 3, 2], dtype=float)
    hour = rng.choice(24, size=n, p=hour_weights / hour_weights.sum())
    day = rng.integers(0, n_days, size=n)
    seconds = rng.integers(0, 3600, size=n)
    ts = pd.to_datetime(start) + pd.to_timedelta(day, unit="D") + pd.to_timedelta(hour, unit="h") \
        + pd.to_timedelta(seconds, unit="s")

    online_p = c["online_propensity"].to_numpy()
    intl_p = c["intl_propensity"].to_numpy()
    cat_mult = m["merchant_category"].map({k: v[1] for k, v in MERCHANT_CATEGORIES.items()}).to_numpy()
    amount_mult = 1.0
    if inject_drift:
        online_p = np.clip(online_p * 1.8, 0, 0.95)
        intl_p = np.clip(intl_p * 5, 0, 0.6)
        amount_mult = 1.8

    channel = np.where(
        rng.random(n) < online_p,
        "online",
        rng.choice(["pos", "app", "atm"], size=n, p=[0.68, 0.24, 0.08]),
    )
    is_international = (rng.random(n) < intl_p).astype(int)
    amount = c["typical_amount"].to_numpy() * cat_mult * amount_mult * rng.lognormal(0, 0.45, size=n)

    # ---- Etiqueta de fraude ---------------------------------------------
    ratio = amount / (c["typical_amount"].to_numpy() * cat_mult)
    logit = (
        -7.0
        + 2.6 * (ratio > 2.5)
        + 1.6 * (ratio > 5)
        + 2.2 * ((hour >= 0) & (hour <= 4))
        + 2.0 * is_international
        + 1.2 * (channel == "online")
        + 4.5 * m["merchant_risk_score"].to_numpy()
        + 0.5 * (c["customer_age"].to_numpy() > 65)
    )
    if inject_drift:
        # Nuevo patrón: fraude de montos bajos en transferencias P2P vía app.
        logit = logit + 2.2 * ((m["merchant_category"].to_numpy() == "transferencias_p2p")
                               & (channel == "app"))
    is_fraud = (rng.random(n) < _sigmoid(logit)).astype(int)

    # Las transacciones fraudulentas tienden a montos más altos.
    amount = np.where(is_fraud == 1, amount * rng.uniform(1.5, 3.0, size=n), amount)

    df = pd.DataFrame(
        {
            "transaction_id": [f"T{id_offset + i:09d}" for i in range(n)],
            "card_id": c["card_id"].to_numpy(),
            "merchant_id": m["merchant_id"].to_numpy(),
            "ts": ts,
            "amount": np.round(amount, 0),
            "channel": channel,
            "is_international": is_international,
            "hour_of_day": hour.astype(int),
            "is_fraud": is_fraud,
        }
    )
    return df.sort_values("ts").reset_index(drop=True)


def default_start(n_days: int, end: datetime | None = None) -> datetime:
    """Fecha de inicio para que los datos terminen 'hoy' (o en `end`)."""
    end = end or datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    return end - timedelta(days=n_days)
