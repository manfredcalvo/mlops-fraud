# Databricks notebook source
# MAGIC %md
# MAGIC # Auxiliar · Simular la llegada de nuevas transacciones
# MAGIC
# MAGIC En producción este paso lo haría el **pipeline de ingesta** (por ejemplo, Lakeflow Declarative Pipelines leyendo de Kafka o del core bancario).
# MAGIC Aquí agregamos `n_days` días nuevos de transacciones a la tabla `transactions`.
# MAGIC
# MAGIC Con `inject_drift = true` los datos nuevos cambian de comportamiento (montos más altos, más compras online
# MAGIC e internacionales y un **nuevo patrón de fraude** en transferencias P2P). Sirve para demostrar el monitoreo
# MAGIC de drift y el reentrenamiento automático.
# MAGIC
# MAGIC > Simplificación: la etiqueta `is_fraud` llega junto con la transacción. En la vida real la etiqueta
# MAGIC > (contracargo / confirmación del cliente) llega días después y se une a las predicciones.

# COMMAND ----------

dbutils.widgets.text("catalog", "", "Catálogo (vacío = el del usuario)")
dbutils.widgets.text("schema", "dev", "Esquema (ambiente)")
dbutils.widgets.text("n_days", "1", "Días nuevos")
dbutils.widgets.text("txns_per_day", "3300", "Transacciones por día")
dbutils.widgets.dropdown("inject_drift", "false", ["false", "true"], "Inyectar drift")

# COMMAND ----------

import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

from pyspark.sql import functions as F

from fraud_mlops.config import config_from_widgets
from fraud_mlops.data_generation import generate_transactions

cfg = config_from_widgets(dbutils)
n_days = int(dbutils.widgets.get("n_days"))
inject_drift = dbutils.widgets.get("inject_drift") == "true"

txns = spark.table(cfg.transactions_table)
stats = txns.agg(F.max("ts").alias("max_ts"), F.count("*").alias("n")).first()
start = (stats.max_ts + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)

new_pdf = generate_transactions(
    spark.table(cfg.cards_table).toPandas(),
    spark.table(cfg.merchants_table).toPandas(),
    start=start,
    n_days=n_days,
    txns_per_day=int(dbutils.widgets.get("txns_per_day")),
    seed=int(stats.n) % 100_000,  # semilla diferente en cada ejecución
    inject_drift=inject_drift,
    id_offset=int(stats.n),
)
(spark.createDataFrame(new_pdf).withColumn("ts", F.col("ts").cast("timestamp"))
 .write.mode("append").saveAsTable(cfg.transactions_table))

print(f"Agregadas {len(new_pdf):,} transacciones desde {start:%Y-%m-%d} | drift={inject_drift} | "
      f"tasa de fraude={new_pdf['is_fraud'].mean():.2%}")
