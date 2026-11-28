# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Feature Engineering en Unity Catalog (offline + online)
# MAGIC
# MAGIC **Módulo M-03 · Feature Store**
# MAGIC
# MAGIC | Feature table | Llave primaria | Tipo | Uso |
# MAGIC |---|---|---|---|
# MAGIC | `card_features` | `card_id`, `feature_ts` (serie de tiempo) | Comportamiento de la tarjeta en ventanas de 7 y 30 días | *Point-in-time join* en entrenamiento |
# MAGIC | `merchant_features` | `merchant_id` | Snapshot del comercio (categoría, riesgo, actividad) | Lookup directo |
# MAGIC
# MAGIC **¿Por qué un Feature Store?**
# MAGIC - Una sola definición del feature para entrenamiento, batch y tiempo real → sin *training/serving skew*.
# MAGIC - Linaje en UC: tabla fuente → feature table → modelo → endpoint.
# MAGIC - *Point-in-time*: `feature_ts` indica desde cuándo está disponible el valor. Al entrenar solo se usan los valores
# MAGIC   conocidos **antes** de cada transacción (sin fuga de información).
# MAGIC - **Online store** (Lakebase): se publican las tablas para que el endpoint de Model Serving busque los features en milisegundos.

# COMMAND ----------

# MAGIC %pip install -q "databricks-feature-engineering>=0.13" "databricks-sdk>=0.50"
# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "", "Catálogo (vacío = el del usuario)")
dbutils.widgets.text("schema", "dev", "Esquema (ambiente)")
dbutils.widgets.text("online_store_name", "fraud-online-store", "Online store")
dbutils.widgets.dropdown("publish_online", "true", ["true", "false"], "Publicar en online store")

# COMMAND ----------

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

from databricks.feature_engineering import FeatureEngineeringClient

from fraud_mlops.config import config_from_widgets
from fraud_mlops.features import compute_card_features, compute_merchant_features

cfg = config_from_widgets(dbutils)
fe = FeatureEngineeringClient()
publish_online = dbutils.widgets.get("publish_online") == "true"

# COMMAND ----------

# MAGIC %md ## 1. Calcular features
# MAGIC La lógica vive en `src/fraud_mlops/features.py` (código versionado y con pruebas unitarias en `tests/unit`).

# COMMAND ----------

transactions = spark.table(cfg.transactions_table)
card_features = compute_card_features(transactions)
merchant_features = compute_merchant_features(transactions, spark.table(cfg.merchants_table))
display(card_features.limit(5))

# COMMAND ----------

# MAGIC %md ## 2. Crear / actualizar las feature tables
# MAGIC `create_table` declara la llave primaria (y `timeseries_column` para la tabla de serie de tiempo). `write_table` hace *merge* (upsert) por llave.

# COMMAND ----------

def upsert_feature_table(name, df, primary_keys, description, timeseries_column=None):
    if not spark.catalog.tableExists(name):
        fe.create_table(
            name=name,
            primary_keys=primary_keys,
            timeseries_column=timeseries_column,
            schema=df.schema,
            description=description,
            # Prefijo `fraude_`: evita choques con tag policies gobernadas del workspace (p.ej. `ambiente` solo admite dev/qa/prod).
            tags={"caso_uso": "deteccion_fraude", "fraude_ambiente": cfg.schema},
        )
        # Change Data Feed: requerido para publicar en el online store en modo TRIGGERED/CONTINUOUS.
        spark.sql(f"ALTER TABLE {name} SET TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')")
    fe.write_table(name=name, df=df, mode="merge")
    print(f"OK {name}: {spark.table(name).count():,} filas")


upsert_feature_table(
    cfg.card_features_table, card_features, ["card_id", "feature_ts"],
    "Features de comportamiento por tarjeta (ventanas 7d/30d). feature_ts = momento desde el cual el valor está disponible.",
    timeseries_column="feature_ts",
)
upsert_feature_table(
    cfg.merchant_features_table, merchant_features, ["merchant_id"],
    "Features por comercio: categoría, score de riesgo y actividad de los últimos 30 días.",
)

# COMMAND ----------

# MAGIC %md ## 3. Publicar en el Online Store (Lakebase)
# MAGIC La primera vez se crea el online store (~5-10 min). Después, cada publicación sincroniza los cambios (modo `TRIGGERED`).

# COMMAND ----------

def get_or_create_online_store(name: str, timeout_s: int = 1200):
    store = fe.get_online_store(name=name)  # devuelve None si no existe (no lanza excepción)
    if store is None:
        print(f"Creando online store '{name}'...")
        fe.create_online_store(name=name, capacity="CU_1")
    start = time.time()
    while time.time() - start < timeout_s:
        store = fe.get_online_store(name=name)
        if store is not None and "AVAILABLE" in str(store.state).upper():
            return store
        print(f"  estado: {getattr(store, 'state', None)}... esperando")
        time.sleep(30)
    raise TimeoutError(f"El online store {name} no quedó disponible")


if publish_online:
    store = get_or_create_online_store(cfg.online_store_name)
    for table in [cfg.card_features_table, cfg.merchant_features_table]:
        fe.publish_table(
            online_store=store,
            source_table_name=table,
            online_table_name=cfg.online_table(table),
            publish_mode="TRIGGERED",
        )
        print(f"Publicada {table} -> {cfg.online_table(table)}")
else:
    print("publish_online=false: se omite la publicación online.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## ✅ Resultado
# MAGIC Abra **Catalog Explorer → `card_features` → Lineage** para ver la relación con `transactions`. Después de entrenar
# MAGIC (notebook 03) también aparecerá el modelo que consume estos features.
