"""Resolución de nombres (catálogo, esquema, tablas, modelo, endpoint) por ambiente.

Todos los notebooks construyen un `ProjectConfig` a partir de sus widgets, de modo
que el mismo código funciona en dev / stage / prod cambiando solo los parámetros.
"""

from __future__ import annotations

from dataclasses import dataclass

CHAMPION_ALIAS = "Champion"
CHALLENGER_ALIAS = "Challenger"

# Tags de versión del modelo. Prefijo propio para no chocar con tag policies (governed tags)
# existentes en el workspace (p.ej. una política sobre `validation_status`).
TAG_PREFIX = "fraude_"
TAG_VALIDATION_STATUS = f"{TAG_PREFIX}estado_validacion"  # PASSED | FAILED | ROLLED_BACK

# Columnas que llegan con la transacción (no vienen del Feature Store).
REQUEST_COLUMNS = ["amount", "channel", "is_international", "hour_of_day"]
LOOKUP_KEYS = ["card_id", "merchant_id"]
LABEL_COLUMN = "is_fraud"
TIMESTAMP_COLUMN = "ts"

CARD_FEATURES = [
    "txn_count_7d",
    "amount_sum_7d",
    "amount_avg_30d",
    "amount_max_30d",
    "intl_count_7d",
    "online_ratio_30d",
    "active_days_30d",
]
MERCHANT_FEATURES = [
    "merchant_category",
    "merchant_risk_score",
    "merchant_txn_count_30d",
    "merchant_avg_amount_30d",
]
CATEGORICAL_FEATURES = ["channel", "merchant_category"]


@dataclass(frozen=True)
class ProjectConfig:
    catalog: str = "lab_user"
    schema: str = "dev"
    model_short_name: str = "fraud_detector"
    online_store_name: str = "fraud-online-store"

    # ---- Unity Catalog ---------------------------------------------------
    @property
    def prefix(self) -> str:
        return f"{self.catalog}.{self.schema}"

    def table(self, name: str) -> str:
        return f"{self.prefix}.{name}"

    @property
    def cards_table(self) -> str:
        return self.table("cards")

    @property
    def merchants_table(self) -> str:
        return self.table("merchants")

    @property
    def transactions_table(self) -> str:
        return self.table("transactions")

    @property
    def card_features_table(self) -> str:
        return self.table("card_features")

    @property
    def merchant_features_table(self) -> str:
        return self.table("merchant_features")

    @property
    def predictions_table(self) -> str:
        return self.table("fraud_predictions")

    @property
    def streaming_predictions_table(self) -> str:
        return self.table("fraud_predictions_streaming")

    @property
    def audit_table(self) -> str:
        return self.table("audit_model_evidence")

    @property
    def volume_name(self) -> str:
        return "workshop"

    @property
    def volume_path(self) -> str:
        return f"/Volumes/{self.catalog}/{self.schema}/{self.volume_name}"

    # ---- Modelo y serving -------------------------------------------------
    @property
    def model_name(self) -> str:
        return self.table(self.model_short_name)

    @property
    def endpoint_name(self) -> str:
        # Nombres de endpoint: letras, números y guiones.
        return f"{self.model_short_name}-{self.schema}".replace("_", "-")

    def experiment_path(self, user_name: str) -> str:
        return f"/Users/{user_name}/fraud_mlops_{self.schema}"

    def online_table(self, offline_table: str) -> str:
        return f"{offline_table}_online"


def parse_config(catalog: str, schema: str, model_name: str, online_store_name: str = "fraud-online-store") -> ProjectConfig:
    """Crea la configuración. `model_name` puede ser corto (`fraud_detector`) o el nombre
    completo de UC (`catalogo.esquema.modelo`), que es lo que envían los MLflow deployment jobs;
    en ese caso catálogo y esquema se derivan del nombre completo."""
    parts = model_name.split(".")
    if len(parts) == 3:
        catalog, schema, model_name = parts
    elif len(parts) != 1:
        raise ValueError(f"model_name inválido: {model_name!r}")
    return ProjectConfig(catalog=catalog, schema=schema, model_short_name=model_name,
                         online_store_name=online_store_name)


def config_from_widgets(dbutils) -> ProjectConfig:  # pragma: no cover - solo en Databricks
    """Crea la configuración a partir de los widgets estándar del notebook."""

    def get(name: str, default: str) -> str:
        try:
            return dbutils.widgets.get(name) or default
        except Exception:
            return default

    return parse_config(
        catalog=get("catalog", "lab_user"),
        schema=get("schema", "dev"),
        model_name=get("model_name", "fraud_detector"),
        online_store_name=get("online_store_name", "fraud-online-store"),
    )
