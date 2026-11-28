# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Validación del modelo → alias `Challenger`
# MAGIC
# MAGIC **Módulo M-04 · Model Registry en UC** — tarea **evaluation** del MLflow deployment job.
# MAGIC
# MAGIC Validaciones antes de permitir que una versión llegue a producción:
# MAGIC
# MAGIC | Check | Qué verifica |
# MAGIC |---|---|
# MAGIC | `metadata` | La versión tiene firma (signature), run de origen y descripción (model card) |
# MAGIC | `min_test_roc_auc` | Métrica del run de entrenamiento ≥ mínimo |
# MAGIC | `min_recall` / `min_precision` | Desempeño en datos recientes (scoring con el Feature Store) |
# MAGIC | `slice_recall_gap` | El recall no difiere demasiado entre canales (pos, online, app, atm) |
# MAGIC | `vs_champion` | El candidato no es peor que el `Champion` actual **en los mismos datos** |
# MAGIC
# MAGIC Si todo pasa: tag `fraude_estado_validacion=PASSED` y alias **`Challenger`**. Si falla: `FAILED` y la tarea falla (el despliegue se detiene).
# MAGIC
# MAGIC > Los MLflow deployment jobs envían siempre `model_name` (nombre completo en UC) y `model_version`.

# COMMAND ----------

# MAGIC %pip install -q "mlflow[databricks]>=3.1" "databricks-feature-engineering>=0.13" lightgbm

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("model_name", "fraud_detector", "Modelo (corto, o nombre completo de UC)")
dbutils.widgets.text("model_version", "", "Versión (vacío = última)")
dbutils.widgets.text("holdout_days", "14", "Días recientes para validar")
dbutils.widgets.text("min_test_roc_auc", "0.85", "Mínimo ROC-AUC (test)")
dbutils.widgets.text("min_recall", "0.40", "Mínimo recall")
dbutils.widgets.text("min_precision", "0.15", "Mínima precision")
dbutils.widgets.text("max_slice_recall_gap", "0.35", "Máxima diferencia de recall entre canales")
dbutils.widgets.text("champion_tolerance", "0.02", "Tolerancia F1 vs Champion")

# COMMAND ----------

import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

import mlflow
from databricks.feature_engineering import FeatureEngineeringClient
from mlflow import MlflowClient
from pyspark.sql import functions as F

from fraud_mlops.config import CHALLENGER_ALIAS, CHAMPION_ALIAS, LABEL_COLUMN, REQUEST_COLUMNS, config_from_widgets
from fraud_mlops.validation import (ValidationReport, binary_metrics, check_against_champion, check_slice_gap,
                                    check_thresholds)

cfg = config_from_widgets(dbutils)
mlflow.set_registry_uri("databricks-uc")
client = MlflowClient(registry_uri="databricks-uc")
fe = FeatureEngineeringClient()

version = dbutils.widgets.get("model_version").strip()
if not version:
    version = str(max(int(v.version) for v in client.search_model_versions(f"name='{cfg.model_name}'")))
mv = client.get_model_version(cfg.model_name, version)
print(f"Validando {cfg.model_name} v{version} (run {mv.run_id})")

try:
    champion = client.get_model_version_by_alias(cfg.model_name, CHAMPION_ALIAS)
except Exception:
    champion = None
print(f"Champion actual: {'v' + champion.version if champion else 'ninguno'}")

report = ValidationReport()

# COMMAND ----------

# MAGIC %md ## 1. Metadatos

# COMMAND ----------

info = mlflow.models.get_model_info(f"models:/{cfg.model_name}/{version}")
registered = client.get_registered_model(cfg.model_name)
report.add(
    "metadata",
    info.signature is not None and bool(mv.run_id) and bool(registered.description),
    f"signature={'sí' if info.signature else 'no'}, run_id={'sí' if mv.run_id else 'no'}, "
    f"descripción={'sí' if registered.description else 'no'}",
)

# COMMAND ----------

# MAGIC %md ## 2. Métricas del entrenamiento

# COMMAND ----------

run_metrics = client.get_run(mv.run_id).data.metrics
check_thresholds({"test_roc_auc": run_metrics.get("test_roc_auc")},
                 {"test_roc_auc": float(dbutils.widgets.get("min_test_roc_auc"))}, report)

# COMMAND ----------

# MAGIC %md ## 3. Scoring en datos recientes con el Feature Store (`fe.score_batch`)
# MAGIC Solo se pasan llaves + columnas de la transacción; los features se buscan automáticamente gracias al linaje guardado en el modelo.

# COMMAND ----------

txns = spark.table(cfg.transactions_table)
max_ts = txns.agg(F.max("ts")).first()[0]
holdout = (txns.where(F.col("ts") > F.lit(max_ts - timedelta(days=int(dbutils.widgets.get("holdout_days")))))
           .select("transaction_id", "card_id", "merchant_id", "ts", *REQUEST_COLUMNS, LABEL_COLUMN))


def score(model_uri):
    scored = fe.score_batch(model_uri=model_uri, df=holdout)
    return scored.select("channel", LABEL_COLUMN, F.col("prediction").cast("int").alias("prediction")).toPandas()


chal_pdf = score(f"models:/{cfg.model_name}/{version}")
chal_metrics = binary_metrics(chal_pdf[LABEL_COLUMN], chal_pdf["prediction"])
check_thresholds(
    chal_metrics,
    {"recall": float(dbutils.widgets.get("min_recall")), "precision": float(dbutils.widgets.get("min_precision"))},
    report,
)

# Slices por canal (solo segmentos con suficientes fraudes para ser estadísticamente útiles).
slice_recalls = {
    ch: binary_metrics(g[LABEL_COLUMN], g["prediction"])["recall"]
    for ch, g in chal_pdf.groupby("channel") if g[LABEL_COLUMN].sum() >= 20
}
check_slice_gap(slice_recalls, float(dbutils.widgets.get("max_slice_recall_gap")), report)

# COMMAND ----------

# MAGIC %md ## 4. Comparación con el Champion (mismos datos)

# COMMAND ----------

champ_metrics = None
if champion is not None and champion.version != version:
    champ_pdf = score(f"models:/{cfg.model_name}@{CHAMPION_ALIAS}")
    champ_metrics = binary_metrics(champ_pdf[LABEL_COLUMN], champ_pdf["prediction"])
check_against_champion(chal_metrics, champ_metrics, "f1", float(dbutils.widgets.get("champion_tolerance")), report)

# COMMAND ----------

# MAGIC %md ## 5. Resultado

# COMMAND ----------

print(report.summary())
tags = {
    "fraude_estado_validacion": "PASSED" if report.passed else "FAILED",
    "fraude_validation_recall": f"{chal_metrics['recall']:.4f}",
    "fraude_validation_precision": f"{chal_metrics['precision']:.4f}",
    "fraude_validation_f1": f"{chal_metrics['f1']:.4f}",
    "fraude_validation_failures": ",".join(report.failures) or "none",
}
if champ_metrics:
    tags["fraude_champion_f1_same_data"] = f"{champ_metrics['f1']:.4f}"
for k, v in tags.items():
    client.set_model_version_tag(cfg.model_name, version, k, v)

if not report.passed:
    raise Exception(f"La versión {version} NO pasó la validación: {report.failures}")

client.set_registered_model_alias(cfg.model_name, CHALLENGER_ALIAS, version)
dbutils.jobs.taskValues.set("model_version", version)
print(f"✅ v{version} validada -> alias @{CHALLENGER_ALIAS}")
