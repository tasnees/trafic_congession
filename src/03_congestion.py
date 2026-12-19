"""Congestion level detection on hourly traffic volume.

Two complementary approaches:
  1. Rule-based: congestion level derived from traffic_volume quantiles.
  2. Unsupervised: KMeans clustering on standardized features -> levels ordered
     by mean traffic volume.

Run:  python src/03_congestion.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.sql import functions as F

from common import get_spark, load_traffic

LEVELS = ["Free flow", "Moderate", "Heavy", "Severe"]


def quantile_levels(df):
    """Assign congestion levels by traffic_volume quartiles."""
    q = df.select(
        F.expr("percentile_approx(traffic_volume, 0.25)").alias("q1"),
        F.expr("percentile_approx(traffic_volume, 0.50)").alias("q2"),
        F.expr("percentile_approx(traffic_volume, 0.75)").alias("q3"),
        F.expr("percentile_approx(traffic_volume, 0.90)").alias("q90"),
    ).first().asDict()
    print("Volume quantiles:", {k: round(v) for k, v in q.items()})

    # 4 levels: <q1 free, q1-q3 moderate, q3-q90 heavy, >=q90 severe
    return df.withColumn(
        "congestion_level",
        F.when(F.col("traffic_volume") < q["q1"], LEVELS[0])
        .when(F.col("traffic_volume") < q["q3"], LEVELS[1])
        .when(F.col("traffic_volume") < q["q90"], LEVELS[2])
        .otherwise(LEVELS[3]),
    )


def kmeans_levels(df):
    """Cluster on normalized traffic characteristics; order clusters by volume."""
    feats = ["traffic_volume", "temp", "clouds_all"]
    assembler = VectorAssembler(inputCols=feats, outputCol="raw_features")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features",
                            withStd=True, withMean=True)
    kmeans = KMeans(k=3, seed=42, featuresCol="features",
                    predictionCol="cluster")
    pipe = Pipeline(stages=[assembler, scaler, kmeans])
    model = pipe.fit(df)
    clustered = model.transform(df)

    # Order clusters by mean traffic volume -> congestion levels
    order = [r["cluster"] for r in
             (clustered.groupBy("cluster")
              .agg(F.avg("traffic_volume").alias("mean_vol"))
              .orderBy("mean_vol")
              .select("cluster").collect())]
    km_names = ["Low", "Moderate", "Severe"]
    mapping = {c: km_names[i] for i, c in enumerate(order)}
    print("KMeans cluster -> level mapping (by mean volume):")
    means = (clustered.groupBy("cluster").agg(
        F.avg("traffic_volume").alias("mv"), F.count("*").alias("n"))
        .orderBy("mv").collect())
    for row in means:
        print(f"  cluster {row['cluster']} -> {mapping[row['cluster']]:10s} "
              f"mean_vol={row['mv']:.0f} n={row['n']}")

    clustered = clustered.withColumn(
        "congestion_level",
        F.create_map(*[x for pair in
                       [(F.lit(c), F.lit(mapping[c])) for c in mapping]
                       for x in pair]).getItem(F.col("cluster")))

    sil = ClusteringEvaluator(featuresCol="features",
                              predictionCol="cluster").evaluate(clustered)
    print(f"Silhouette score (k=3): {sil:.4f}")
    return clustered


def main():
    spark = get_spark("traffic-congestion")
    df = load_traffic(spark).cache()  # reused by both analyses below

    # ---- Rule-based congestion ----------------------------------------------
    rule_df = quantile_levels(df)
    print("\nCongestion level distribution (quantile rules):")
    rule_df.groupBy("congestion_level").count().orderBy("count", ascending=False).show()

    rule_df.groupBy("congestion_level").agg(
        F.avg("traffic_volume").alias("avg_volume"),
        F.min("traffic_volume").alias("min_v"),
        F.max("traffic_volume").alias("max_v"),
    ).orderBy("avg_volume").show()

    # congestion by hour of day (insight for report)
    hourly = rule_df.withColumn("hour", F.hour("date_time"))
    print("Congestion mix by hour (share of 'Heavy'+'Severe'):")
    (hourly.groupBy("hour")
     .agg(F.avg(F.when(F.col("congestion_level").isin("Heavy", "Severe"), 1.0)
                .otherwise(0.0)).alias("congested_share"))
     .orderBy("hour").show(24, truncate=False))

    # ---- Unsupervised comparison ---------------------------------------------
    km_df = kmeans_levels(df)
    print("\nCongestion level distribution (KMeans):")
    km_df.groupBy("congestion_level").count().show()

    spark.stop()


if __name__ == "__main__":
    main()
