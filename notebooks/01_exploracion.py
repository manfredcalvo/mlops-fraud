# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Exploración de datos
# MAGIC
# MAGIC **Módulo M-01** — Antes de construir features y modelos entendemos los datos.
# MAGIC
# MAGIC Puntos para discutir:
# MAGIC - **Desbalance de clases**: ~1.5 % de fraude → accuracy no sirve como métrica; usamos recall, precision, F1 y PR-AUC.
# MAGIC - **Señales**: monto atípico vs. el comportamiento de la tarjeta, horario de madrugada, compras internacionales, canal online y categorías de riesgo.
# MAGIC - **Tiempo**: el split de entrenamiento/prueba debe ser **temporal** para simular producción.
# MAGIC
# MAGIC > 💡 Pruebe el **Databricks Assistant** (`Cmd + I`) para generar consultas o gráficos sobre estas tablas.
# MAGIC > Para un baseline rápido sin código puede usar **AutoML** desde la UI (Experiments → Create AutoML experiment).

# COMMAND ----------

dbutils.widgets.text("catalog", "", "Catálogo (vacío = el del usuario)")
dbutils.widgets.text("schema", "dev", "Esquema (ambiente)")

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

from pyspark.sql import functions as F

from fraud_mlops.config import config_from_widgets

cfg = config_from_widgets(dbutils)
catalog, schema = cfg.catalog, cfg.schema

# Las celdas SQL usan el catálogo y esquema resueltos (el catálogo puede venir derivado del usuario).
spark.sql(f"USE CATALOG `{catalog}`")
spark.sql(f"USE SCHEMA `{schema}`")

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Volumen diario y tasa de fraude
# MAGIC SELECT date(ts) AS dia, count(*) AS transacciones, sum(is_fraud) AS fraudes, round(avg(is_fraud) * 100, 2) AS pct_fraude
# MAGIC FROM transactions
# MAGIC GROUP BY ALL ORDER BY dia

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Fraude por categoría de comercio
# MAGIC SELECT m.merchant_category, count(*) AS transacciones, round(avg(t.is_fraud) * 100, 2) AS pct_fraude,
# MAGIC        round(avg(t.amount)) AS monto_promedio_cop
# MAGIC FROM transactions t
# MAGIC JOIN merchants m USING (merchant_id)
# MAGIC GROUP BY ALL ORDER BY pct_fraude DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Fraude por hora del día e internacional
# MAGIC SELECT hour_of_day, is_international, round(avg(is_fraud) * 100, 2) AS pct_fraude, count(*) AS transacciones
# MAGIC FROM transactions
# MAGIC GROUP BY ALL ORDER BY hour_of_day, is_international

# COMMAND ----------

txns = spark.table(f"{catalog}.{schema}.transactions")
display(txns.groupBy("is_fraud").agg(
    F.count("*").alias("n"),
    F.percentile_approx("amount", 0.5).alias("monto_mediana"),
    F.percentile_approx("amount", 0.95).alias("monto_p95"),
))
