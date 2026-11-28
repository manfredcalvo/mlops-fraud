"""Resolución de nombres (catálogo, esquema, tablas, modelo, endpoint) por ambiente.

Todos los notebooks construyen un `ProjectConfig` a partir de sus widgets, de modo
que el mismo código funciona en dev / stage / prod cambiando solo los parámetros.

Catálogo: si llega vacío se deriva del usuario que ejecuta (ver `catalog_from_user`),
que es como Vocareum nombra el catálogo de cada participante. En Azure DevOps se pasa
explícitamente (variable BUNDLE_CATALOG).

Nombres únicos por workspace (online store y endpoint de serving): si el catálogo es el
del usuario (laboratorio, posiblemente con varios participantes en el mismo workspace),
llevan el sufijo del usuario (ver `user_suffix`). Con un catálogo compartido (demo del
instructor, Azure DevOps) no llevan sufijo.
"""

from __future__ import annotations

import hashlib
import re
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
    catalog: str
    schema: str = "dev"
    model_short_name: str = "fraud_detector"
    online_store_name: str = "fraud-online-store"
    name_suffix: str = ""  # sufijo por usuario para nombres únicos por workspace ("" = sin sufijo)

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
        # Nombres de endpoint: letras, números y guiones (máx. 63).
        base = f"{self.model_short_name}-{self.schema}".replace("_", "-")
        return f"{base}-{self.name_suffix}" if self.name_suffix else base

    def experiment_path(self, user_name: str) -> str:
        return f"/Users/{user_name}/fraud_mlops_{self.schema}"

    def online_table(self, offline_table: str) -> str:
        return f"{offline_table}_online"


def catalog_from_user(user_name: str) -> str:
    """Catálogo del participante en Vocareum, derivado de su usuario:
    `labuser18651433_1795876722@vocareum.com` -> `labuser18651433_1795876722_vocareum_com`
    (minúsculas; todo lo que no sea letra, número o `_` pasa a `_`)."""
    if not user_name or not user_name.strip():
        raise ValueError("No hay usuario para derivar el catálogo")
    return re.sub(r"[^a-z0-9_]", "_", user_name.strip().lower())


def user_suffix(user_name: str, max_len: int = 30) -> str:
    """Sufijo DNS-safe a partir de la parte local del usuario:
    `labuser18651433_1795876722@vocareum.com` -> `labuser18651433-1795876722`.
    Si es muy largo se recorta y se agrega un hash corto para que siga siendo único."""
    local = user_name.strip().lower().split("@")[0]
    slug = re.sub(r"[^a-z0-9]+", "-", local).strip("-") or "user"
    if len(slug) > max_len:
        digest = hashlib.sha1(user_name.strip().lower().encode()).hexdigest()[:8]
        slug = f"{slug[: max_len - 9].rstrip('-')}-{digest}"
    return slug


def parse_config(catalog: str, schema: str, model_name: str, online_store_name: str = "fraud-online-store",
                 user_name: str | None = None) -> ProjectConfig:
    """Crea la configuración. `model_name` puede ser corto (`fraud_detector`) o el nombre
    completo de UC (`catalogo.esquema.modelo`), que es lo que envían los MLflow deployment jobs;
    en ese caso catálogo y esquema se derivan del nombre completo.

    Si el catálogo queda vacío (p.ej. `catalog=""` o `model_name=".dev.fraud_detector"`), se
    deriva de `user_name` con `catalog_from_user`.

    Si el catálogo es el del usuario, el online store y el endpoint llevan su sufijo."""
    parts = model_name.split(".")
    if len(parts) == 3:
        full_catalog, schema, model_name = parts
        catalog = full_catalog or catalog
    elif len(parts) != 1:
        raise ValueError(f"model_name inválido: {model_name!r}")
    if not catalog:
        if not user_name:
            raise ValueError("El catálogo está vacío: indíquelo o pase user_name para derivarlo")
        catalog = catalog_from_user(user_name)
    suffix = user_suffix(user_name) if user_name and catalog == catalog_from_user(user_name) else ""
    if suffix:
        online_store_name = f"{online_store_name}-{suffix}"
    return ProjectConfig(catalog=catalog, schema=schema, model_short_name=model_name,
                         online_store_name=online_store_name, name_suffix=suffix)


def needs_user(catalog: str, model_name: str) -> bool:
    """True si el catálogo no viene ni en el widget ni en el nombre completo del modelo."""
    parts = model_name.split(".")
    return not catalog and not (len(parts) == 3 and parts[0])


def current_user_name() -> str:  # pragma: no cover - solo en Databricks
    """Usuario que ejecuta el notebook (en un job: la identidad `run_as`)."""
    from databricks.sdk import WorkspaceClient

    return WorkspaceClient().current_user.me().user_name


def config_from_widgets(dbutils) -> ProjectConfig:  # pragma: no cover - solo en Databricks
    """Crea la configuración a partir de los widgets estándar del notebook."""

    def get(name: str, default: str) -> str:
        try:
            return dbutils.widgets.get(name) or default
        except Exception:
            return default

    catalog = get("catalog", "").strip()
    model_name = get("model_name", "fraud_detector").strip()
    # El usuario se necesita para derivar el catálogo y para decidir el sufijo de los nombres
    # únicos por workspace. Si el catálogo es explícito y no se puede consultar, se sigue sin sufijo.
    try:
        user_name = current_user_name()
    except Exception:
        if needs_user(catalog, model_name):
            raise
        user_name = None
    cfg = parse_config(
        catalog=catalog,
        schema=get("schema", "dev"),
        model_name=model_name,
        online_store_name=get("online_store_name", "fraud-online-store"),
        user_name=user_name,
    )
    origin = f" (derivado del usuario {user_name})" if needs_user(catalog, model_name) else ""
    print(f"Catálogo: {cfg.catalog}{origin} | esquema: {cfg.schema} | "
          f"online store: {cfg.online_store_name} | endpoint: {cfg.endpoint_name}")
    return cfg
