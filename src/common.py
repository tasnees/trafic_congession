"""Shared utilities: Spark session and dataset loading for the traffic project."""
from pyspark.sql import SparkSession

DATA_PATH = "data/metro_interstate_traffic_volume.csv"


def get_spark(app_name: str = "traffic-analysis", **configs) -> SparkSession:
    builder = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.enabled", "false")
    )
    for key, value in configs.items():
        builder = builder.config(key, value)
    return builder.getOrCreate()


def load_traffic(spark: SparkSession, path: str = DATA_PATH):
    """Load the Metro Interstate Traffic Volume CSV with an explicit schema."""
    return spark.read.csv(
        path,
        header=True,
        inferSchema=True,
        timestampFormat="yyyy-MM-dd HH:mm:ss",
    )


def add_time_features(df):
    """Derive calendar features from date_time used by prediction and streaming."""
    from pyspark.sql import functions as F

    return df.withColumn("hour", F.hour("date_time")) \
        .withColumn("dayofweek", F.dayofweek("date_time")) \
        .withColumn("month", F.month("date_time")) \
        .withColumn("is_weekend", (F.dayofweek("date_time") >= 6).cast("int")) \
        .withColumn("is_holiday", F.when(F.col("holiday").isNotNull(), 1).otherwise(0))
