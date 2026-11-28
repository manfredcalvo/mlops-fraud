"""Cálculo de features con PySpark (una sola definición para entrenamiento e inferencia).

- `compute_card_features`: features de comportamiento por tarjeta, como serie de
  tiempo diaria. `feature_ts` = inicio del día siguiente, es decir, el momento a
  partir del cual el feature está disponible. Con `timestamp_lookup_key="ts"` el
  Feature Store hace un *point-in-time join* y evita fuga de información (leakage).
- Todos los features numéricos son DOUBLE: si una tarjeta no tiene historial el valor es NULL, y un
  entero nulo llega al modelo como `pandas.NA` (Int32) en `score_batch`, lo que rompe scikit-learn.
  Con DOUBLE el nulo llega como NaN tanto en entrenamiento como en inferencia (sin training/serving skew).
- `compute_merchant_features`: snapshot por comercio.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


def compute_card_features(transactions: DataFrame) -> DataFrame:
    daily = (
        transactions.withColumn("txn_date", F.to_date("ts"))
        .groupBy("card_id", "txn_date")
        .agg(
            F.count("*").alias("d_count"),
            F.sum("amount").alias("d_amount"),
            F.max("amount").alias("d_max"),
            F.sum("is_international").alias("d_intl"),
            F.sum(F.when(F.col("channel") == "online", 1).otherwise(0)).alias("d_online"),
        )
        .withColumn("day_idx", F.datediff("txn_date", F.lit("2000-01-01")))
    )

    w7 = Window.partitionBy("card_id").orderBy("day_idx").rangeBetween(-6, 0)
    w30 = Window.partitionBy("card_id").orderBy("day_idx").rangeBetween(-29, 0)

    count_30d = F.sum("d_count").over(w30)
    return daily.select(
        "card_id",
        # Disponible desde el inicio del día siguiente.
        F.to_timestamp(F.date_add("txn_date", 1)).alias("feature_ts"),
        F.sum("d_count").over(w7).cast("double").alias("txn_count_7d"),
        F.sum("d_amount").over(w7).cast("double").alias("amount_sum_7d"),
        (F.sum("d_amount").over(w30) / count_30d).cast("double").alias("amount_avg_30d"),
        F.max("d_max").over(w30).cast("double").alias("amount_max_30d"),
        F.sum("d_intl").over(w7).cast("double").alias("intl_count_7d"),
        (F.sum("d_online").over(w30) / count_30d).cast("double").alias("online_ratio_30d"),
        F.count("*").over(w30).cast("double").alias("active_days_30d"),
    )


def compute_merchant_features(transactions: DataFrame, merchants: DataFrame, lookback_days: int = 30) -> DataFrame:
    max_ts = transactions.agg(F.max("ts").alias("max_ts"))
    recent = transactions.crossJoin(max_ts).where(
        F.col("ts") >= F.col("max_ts") - F.expr(f"INTERVAL {lookback_days} DAYS")
    )
    agg = recent.groupBy("merchant_id").agg(
        F.count("*").cast("double").alias("merchant_txn_count_30d"),
        F.avg("amount").cast("double").alias("merchant_avg_amount_30d"),
    )
    return (
        merchants.select("merchant_id", "merchant_category", F.col("merchant_risk_score").cast("double"))
        .join(agg, "merchant_id", "left")
        .fillna({"merchant_txn_count_30d": 0.0, "merchant_avg_amount_30d": 0.0})
    )
