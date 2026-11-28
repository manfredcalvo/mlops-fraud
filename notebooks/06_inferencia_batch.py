# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Inferencia batch con `@Champion`
# MAGIC
# MAGIC **Módulo M-06 · Inferencia batch y streaming**
# MAGIC
# MAGIC - Carga el modelo por **alias** (`models:/...@Champion`): al promover una versión nueva, la siguiente ejecución
# MAGIC   la usa automáticamente, sin cambiar código.
# MAGIC - `fe.score_batch` hace el join de features usando el linaje del modelo (misma lógica que en entrenamiento).
# MAGIC - Solo puntúa transacciones que todavía no tienen predicción (incremental) y agrega `model_version` y `scoring_ts`
# MAGIC   para trazabilidad y para el monitoreo (notebook 08).

# COMMAND ----------

# MAGIC %pip install -q "mlflow[databricks]>=3.1" "databricks-feature-engineering>=0.13" lightgbm

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "lab_user", "Catálogo")
dbutils.widgets.text("schema", "dev", "Esquema (ambiente)")
dbutils.widgets.text("model_name", "fraud_detector", "Modelo")
dbutils.widgets.text("lookback_days", "7", "Ventana de días a puntuar")

# COMMAND ----------

import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

import mlflow
from databricks.feature_engineering import FeatureEngineeringClient
from mlflow import MlflowClient
from pyspark.sql import functions as F

from fraud_mlops.config import CHAMPION_ALIAS, LABEL_COLUMN, REQUEST_COLUMNS, config_from_widgets

cfg = config_from_widgets(dbutils)
mlflow.set_registry_uri("databricks-uc")
fe = FeatureEngineeringClient()
champion = MlflowClient(registry_uri="databricks-uc").get_model_version_by_alias(cfg.model_name, CHAMPION_ALIAS)
model_uri = f"models:/{cfg.model_name}@{CHAMPION_ALIAS}"
print(f"Usando {model_uri} (versión {champion.version})")

# COMMAND ----------

txns = spark.table(cfg.transactions_table)
to_score = txns.select("transaction_id", "card_id", "merchant_id", "ts", *REQUEST_COLUMNS, LABEL_COLUMN)

# Solo la ventana reciente (no todo el histórico) y solo lo que aún no tiene predicción.
max_ts = txns.agg(F.max("ts")).first()[0]
to_score = to_score.where(F.col("ts") > F.lit(max_ts - timedelta(days=int(dbutils.widgets.get("lookback_days")))))
if spark.catalog.tableExists(cfg.predictions_table):
    to_score = to_score.join(spark.table(cfg.predictions_table).select("transaction_id"), "transaction_id", "left_anti")

n = to_score.count()
print(f"Transacciones por puntuar: {n:,}")

# COMMAND ----------

if n > 0:
    scored = (
        fe.score_batch(model_uri=model_uri, df=to_score)
        # Mismo tipo que la etiqueta `is_fraud` (BIGINT): requisito del monitor InferenceLog.
        .withColumn("prediction", F.col("prediction").cast("long"))
        .withColumn("model_version", F.lit(champion.version))
        .withColumn("scoring_ts", F.current_timestamp())
    )
    is_new = not spark.catalog.tableExists(cfg.predictions_table)
    scored.write.mode("append").option("mergeSchema", "true").saveAsTable(cfg.predictions_table)
    if is_new:  # CDF recomendado para el monitoreo incremental
        spark.sql(f"ALTER TABLE {cfg.predictions_table} SET TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')")
    print(f"✅ {n:,} predicciones escritas en {cfg.predictions_table}")

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Alertas de fraude por día (predicción vs. realidad)
# MAGIC SELECT date(ts) AS dia, model_version, count(*) AS transacciones,
# MAGIC        sum(prediction) AS alertas, sum(is_fraud) AS fraudes_reales,
# MAGIC        sum(CASE WHEN prediction = 1 AND is_fraud = 1 THEN 1 ELSE 0 END) AS fraudes_detectados
# MAGIC FROM IDENTIFIER(:catalog || '.' || :schema || '.fraud_predictions')
# MAGIC GROUP BY ALL ORDER BY dia DESC
