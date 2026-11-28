# Databricks notebook source
# MAGIC %md
# MAGIC # 99 · Limpieza del ambiente
# MAGIC
# MAGIC Elimina los recursos con costo (endpoint de serving, online tables/online store y monitor) y, opcionalmente, las tablas.
# MAGIC Los jobs desplegados con el bundle se eliminan con `databricks bundle destroy -t <target>`.

# COMMAND ----------

# MAGIC %pip install -q "databricks-feature-engineering>=0.13" "databricks-sdk>=0.50"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "", "Catálogo (vacío = el del usuario)")
dbutils.widgets.text("schema", "dev", "Esquema (ambiente)")
dbutils.widgets.text("model_name", "fraud_detector", "Modelo")
dbutils.widgets.text("online_store_name", "fraud-online-store", "Online store")
dbutils.widgets.dropdown("delete_online_store", "false", ["false", "true"], "Eliminar online store (compartido entre ambientes)")
dbutils.widgets.dropdown("drop_tables", "false", ["false", "true"], "Eliminar tablas y modelo")

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

from databricks.feature_engineering import FeatureEngineeringClient
from databricks.sdk import WorkspaceClient

from fraud_mlops.config import config_from_widgets

cfg = config_from_widgets(dbutils)
w = WorkspaceClient()
fe = FeatureEngineeringClient()


def attempt(description, fn):
    try:
        fn()
        print(f"OK  {description}")
    except Exception as e:
        print(f"--  {description}: {e}")


attempt(f"endpoint {cfg.endpoint_name}", lambda: w.serving_endpoints.delete(cfg.endpoint_name))
attempt(f"monitor {cfg.predictions_table}", lambda: w.quality_monitors.delete(table_name=cfg.predictions_table))
for t in (cfg.card_features_table, cfg.merchant_features_table):
    # Las online tables son "synced tables" de Lakebase: se eliminan con la API de database (no con tables.delete)
    # y con purge_data=True; si no, la tabla queda en Postgres y un nuevo publish_table falla con AlreadyExists.
    attempt(f"online table {cfg.online_table(t)}",
            lambda t=t: w.database.delete_synced_database_table(name=cfg.online_table(t), purge_data=True))
if dbutils.widgets.get("delete_online_store") == "true":
    attempt(f"online store {cfg.online_store_name}", lambda: fe.delete_online_store(name=cfg.online_store_name))

if dbutils.widgets.get("drop_tables") == "true":
    attempt(f"modelo {cfg.model_name}", lambda: w.registered_models.delete(cfg.model_name))
    for t in ("fraud_predictions", "fraud_predictions_profile_metrics", "fraud_predictions_drift_metrics",
              "fraud_predictions_streaming", "card_features", "merchant_features", "audit_model_evidence",
              "transactions", "cards", "merchants"):
        attempt(f"tabla {cfg.table(t)}", lambda t=t: spark.sql(f"DROP TABLE IF EXISTS {cfg.table(t)}"))
    attempt("checkpoints", lambda: dbutils.fs.rm(f"{cfg.volume_path}/checkpoints", True))
