"""Structured Streaming simulation: traffic observations arrive as new CSV files.

Pipeline:
  1. Pre-compute congestion thresholds (traffic_volume quantiles) from history.
  2. Slice the historical dataset into per-month CSV chunks under data/stream/
     to simulate a live feed of observations.
  3. Read the chunks with readStream, aggregate into 1-hour tumbling windows,
     label each window with a congestion level, and write results to parquet.

Run:  python src/04_stream.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from common import DATA_PATH, get_spark, load_traffic

STREAM_DIR = "data/stream"
OUTPUT_DIR = "streaming_output/traffic_windows"
CHECKPOINT_DIR = "streaming_output/checkpoint"

LEVELS = ["Free flow", "Moderate", "Heavy", "Severe"]

STREAM_SCHEMA = StructType([
    StructField("holiday", StringType()),
    StructField("temp", DoubleType()),
    StructField("rain_1h", DoubleType()),
    StructField("snow_1h", DoubleType()),
    StructField("clouds_all", IntegerType()),
    StructField("weather_main", StringType()),
    StructField("weather_description", StringType()),
    StructField("date_time", TimestampType()),
    StructField("traffic_volume", IntegerType()),
])


def prepare_stream_files(df):
    """Write one CSV chunk per month to simulate arriving observations."""
    if os.path.isdir(STREAM_DIR) and os.listdir(STREAM_DIR):
        print(f"Stream chunks already present in {STREAM_DIR}")
        return
    os.makedirs(STREAM_DIR, exist_ok=True)
    df = df.withColumn(
        "ym", F.date_format("date_time", "yyyy-MM"))
    # Partitioned write -> one directory per month; recursiveFileLookup reads them
    df.write.mode("overwrite").partitionBy("ym").csv(
        STREAM_DIR, header=False)
    print(f"Wrote monthly stream chunks to {STREAM_DIR}")


def congestion_label(col, q):
    return (F.when(col < q["q1"], LEVELS[0])
             .when(col < q["q3"], LEVELS[1])
             .when(col < q["q90"], LEVELS[2])
             .otherwise(LEVELS[3]))


def main():
    spark = get_spark("traffic-streaming")
    spark.sparkContext.setLogLevel("WARN")

    # Historical quantiles -> congestion thresholds (as in batch analysis)
    hist = load_traffic(spark).cache()
    q = hist.select(
        F.expr("percentile_approx(traffic_volume, 0.25)").alias("q1"),
        F.expr("percentile_approx(traffic_volume, 0.75)").alias("q3"),
        F.expr("percentile_approx(traffic_volume, 0.90)").alias("q90"),
    ).first().asDict()
    print("Congestion thresholds:", {k: round(v) for k, v in q.items()})

    prepare_stream_files(hist)

    # Stream the monthly chunks as they "arrive"
    stream = (spark.readStream
              .schema(STREAM_SCHEMA)
              .option("header", "false")
              .option("recursiveFileLookup", "true")
              .csv(STREAM_DIR))

    # 1-hour tumbling windows over event time; label congestion by avg volume
    windows = (stream
               .withWatermark("date_time", "1 hour")
               .groupBy(F.window("date_time", "1 hour"))
               .agg(F.avg("traffic_volume").alias("avg_volume"),
                    F.count("*").alias("n_obs"),
                    F.max("traffic_volume").alias("max_volume"))
               .withColumn("congestion_level",
                           congestion_label(F.col("avg_volume"), q)))

    query = (windows.writeStream
             .format("parquet")
             .option("path", OUTPUT_DIR)
             .option("checkpointLocation", CHECKPOINT_DIR)
             .trigger(processingTime="10 seconds")
             .start())

    print("Streaming query started. Waiting for all chunks to be processed...")

    # File streams never terminate by themselves: stop once several
    # consecutive micro-batches report zero new input rows.
    import time
    empty_batches = 0
    while query.isActive and empty_batches < 5:
        query.awaitTermination(10)
        progress = query.lastProgress
        rows = (progress or {}).get("numInputRows", 0) or 0
        empty_batches = empty_batches + 1 if rows == 0 else 0
    query.stop()
    print("All available observations processed; query stopped.")

    # Summarize results
    result = spark.read.parquet(OUTPUT_DIR)
    print(f"\nProcessed windows: {result.count()}")
    result.groupBy("congestion_level").count().orderBy("count", ascending=False).show()
    result.select("window", "avg_volume", "max_volume", "n_obs",
                  "congestion_level").orderBy("avg_volume", ascending=False).show(10)
    spark.stop()


if __name__ == "__main__":
    main()
