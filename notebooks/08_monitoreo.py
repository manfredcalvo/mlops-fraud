# Databricks notebook source
# MAGIC %md
# MAGIC # 08 · Monitoreo de datos y modelo → reentrenamiento automático
# MAGIC
# MAGIC **Lakehouse Monitoring (perfil `InferenceLog`)** sobre la tabla `fraud_predictions`:
# MAGIC - Tabla de **perfil**: métricas de calidad de datos y de desempeño del modelo (precision, recall, F1) por día y por versión.
# MAGIC - Tabla de **drift**: distancia entre la distribución de cada columna en cada día vs. un **baseline** (`BASELINE`) y vs. el día anterior (`CONSECUTIVE`).
# MAGIC - **Dashboard** generado automáticamente.
# MAGIC
# MAGIC Este notebook refresca el monitor, revisa el drift del último día y publica el task value `drift_detected`.
# MAGIC En el job `monitoring`, una `condition_task` dispara el **job de entrenamiento** si `drift_detected == true`.
# MAGIC
# MAGIC Demo: ejecute el job `batch_inference` con `inject_drift = true` → el monitoreo detecta el drift → reentrena →
# MAGIC la nueva versión pasa por el deployment job (validación → aprobación → canary).

# COMMAND ----------

# MAGIC %pip install -q "databricks-sdk>=0.50"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "", "Catálogo (vacío = el del usuario)")
dbutils.widgets.text("schema", "dev", "Esquema (ambiente)")
dbutils.widgets.text("drift_threshold", "0.2", "Umbral de drift (PSI / Jensen-Shannon)")
dbutils.widgets.text("min_recall", "0.35", "Recall mínimo diario antes de reentrenar")

# COMMAND ----------

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound
from databricks.sdk.service.catalog import MonitorInferenceLog, MonitorInferenceLogProblemType

from fraud_mlops.config import CARD_FEATURES, REQUEST_COLUMNS, config_from_widgets

cfg = config_from_widgets(dbutils)
w = WorkspaceClient()
table = cfg.predictions_table
user = spark.sql("SELECT current_user()").first()[0]

# COMMAND ----------

# MAGIC %md ## 1. Baseline, monitor (una sola vez) y refresh
# MAGIC **Baseline** = distribución de referencia contra la que se compara cada día. Aquí usamos la primera semana de
# MAGIC predicciones (en producción: el set de validación con el que se aprobó el modelo). Comparar contra el baseline
# MAGIC detecta cambios **sostenidos**; comparar día contra día (`CONSECUTIVE`) solo detecta el primer día del cambio.

# COMMAND ----------

from datetime import timedelta

from pyspark.sql import functions as F

baseline = cfg.table("fraud_predictions_baseline")
if not spark.catalog.tableExists(baseline):
    preds = spark.table(table)
    first_ts = preds.agg(F.min("ts")).first()[0]
    preds.where(F.col("ts") < F.lit(first_ts + timedelta(days=7))).write.saveAsTable(baseline)
    print(f"Baseline creado: {baseline} ({spark.table(baseline).count():,} filas)")

inference_log = MonitorInferenceLog(
    problem_type=MonitorInferenceLogProblemType.PROBLEM_TYPE_CLASSIFICATION,
    prediction_col="prediction",
    label_col="is_fraud",
    timestamp_col="ts",
    model_id_col="model_version",
    granularities=["1 day"],
)
try:
    monitor = w.quality_monitors.get(table_name=table)
    print(f"Monitor existente sobre {table}")
    if monitor.baseline_table_name != baseline:
        w.quality_monitors.update(table_name=table, output_schema_name=cfg.prefix,
                                  inference_log=inference_log, baseline_table_name=baseline)
        print(f"Monitor actualizado con baseline {baseline}")
except NotFound:
    w.quality_monitors.create(
        table_name=table,
        assets_dir=f"/Workspace/Users/{user}/fraud_monitoring_{cfg.schema}",
        output_schema_name=cfg.prefix,
        inference_log=inference_log,
        baseline_table_name=baseline,
    )
    print(f"Monitor creado sobre {table}")
    for _ in range(60):  # esperar a que el monitor quede activo
        if "ACTIVE" in str(w.quality_monitors.get(table_name=table).status):
            break
        time.sleep(10)

refresh = w.quality_monitors.run_refresh(table_name=table)
while True:
    state = str(w.quality_monitors.get_refresh(table_name=table, refresh_id=refresh.refresh_id).state)
    if any(s in state for s in ("SUCCESS", "FAILED", "CANCELED")):
        break
    print(f"  refresh: {state}...")
    time.sleep(30)
print(f"Refresh terminado: {state}")
if "SUCCESS" not in state:
    raise Exception(f"El refresh del monitor terminó en estado {state}")

# COMMAND ----------

# MAGIC %md ## 2. ¿Hay drift en el último día vs. el baseline?
# MAGIC - Columnas numéricas: **PSI** (*Population Stability Index*), estándar en modelos de riesgo:
# MAGIC   < 0.1 estable · 0.1-0.25 cambio moderado · > 0.25 cambio significativo.
# MAGIC - Columnas categóricas: distancia de **Jensen-Shannon** (0 = igual, 1 = totalmente distinto).
# MAGIC
# MAGIC (El monitor solo calcula `js_distance` para categóricas; para numéricas hay que usar PSI, KS o Wasserstein.)

# COMMAND ----------

threshold = float(dbutils.widgets.get("drift_threshold"))
monitored_cols = REQUEST_COLUMNS + CARD_FEATURES + ["prediction"]
drifted = []
try:
    drift = spark.sql(f"""
        WITH d AS (
          SELECT window.start AS window_start, column_name,
                 coalesce(population_stability_index, js_distance) AS drift_score,
                 CASE WHEN population_stability_index IS NOT NULL THEN 'PSI' ELSE 'Jensen-Shannon' END AS metrica
          FROM {table}_drift_metrics
          WHERE drift_type = 'BASELINE' AND slice_key IS NULL
            AND coalesce(population_stability_index, js_distance) IS NOT NULL
            AND column_name IN ({",".join(f"'{c}'" for c in monitored_cols)})
        )
        SELECT window_start, column_name, metrica, round(max(drift_score), 3) AS drift_score
        FROM d WHERE window_start = (SELECT max(window_start) FROM d)
        GROUP BY ALL ORDER BY drift_score DESC
    """)
    display(drift)
    drift_rows = drift.collect()
    drifted = [r.column_name for r in drift_rows if r.drift_score > threshold]
except Exception as e:
    drift_rows = []
    print(f"Aviso: no se pudo leer la tabla de drift ({e})")

if not drift_rows:
    # Respaldo (p.ej. primer refresh sin métricas de drift): último día vs. baseline con estadísticas simples.
    last_day = spark.table(table).agg(F.max(F.to_date("ts"))).first()[0]
    cur = spark.table(table).where(F.to_date("ts") == F.lit(last_day)) \
        .agg(F.avg("amount").alias("amount"), F.avg("is_international").alias("intl")).first()
    ref = spark.table(baseline).agg(F.avg("amount").alias("amount"), F.avg("is_international").alias("intl")).first()
    if cur.amount > 1.5 * ref.amount:
        drifted.append("amount")
    if cur.intl > 2 * max(ref.intl, 1e-6):
        drifted.append("is_international")
    print(f"Check de respaldo -> {drifted or 'sin drift'}")

# COMMAND ----------

# MAGIC %md ## 3. ¿Se degradó el desempeño? (recall del último día)
# MAGIC El monitor también calcula precision/recall/F1 por ventana y versión en `<tabla>_profile_metrics` (y en su dashboard).

# COMMAND ----------

daily = spark.sql(f"""
    SELECT date(ts) AS dia, model_version,
           sum(CASE WHEN prediction = 1 AND is_fraud = 1 THEN 1 ELSE 0 END) / nullif(sum(is_fraud), 0) AS recall,
           sum(CASE WHEN prediction = 1 AND is_fraud = 1 THEN 1 ELSE 0 END) / nullif(sum(prediction), 0) AS precision
    FROM {table} GROUP BY ALL ORDER BY dia DESC LIMIT 7
""")
display(daily)
last = daily.first()
low_recall = last is not None and last.recall is not None and last.recall < float(dbutils.widgets.get("min_recall"))

# COMMAND ----------

drift_detected = bool(drifted) or low_recall
dbutils.jobs.taskValues.set("drift_detected", str(drift_detected).lower())
print(f"Columnas con drift (> {threshold}): {drifted or 'ninguna'} | recall bajo: {low_recall}")
print("⚠️ Se requiere reentrenamiento" if drift_detected else "✅ Sin drift relevante")
