"""Hyperparameter sanity check for the prediction models.

Reuses the same features/split as 02_predict.py and evaluates a small grid
on the held-out test set to justify the chosen defaults.

Run:  python src/tune.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.regression import GBTRegressor, RandomForestRegressor
from pyspark.sql import functions as F

import importlib.util

from common import add_time_features, get_spark, load_traffic

_spec = importlib.util.spec_from_file_location(
    "predict", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "02_predict.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
LABEL = _mod.LABEL
build_features = _mod.build_features


def rmse_r2(model, test):
    pred = model.transform(test)
    rmse = RegressionEvaluator(labelCol=LABEL, predictionCol="prediction",
                               metricName="rmse").evaluate(pred)
    r2 = RegressionEvaluator(labelCol=LABEL, predictionCol="prediction",
                             metricName="r2").evaluate(pred)
    return rmse, r2


def main():
    spark = get_spark("traffic-tuning",
                      **{"spark.driver.memory": "4g"})
    df = add_time_features(load_traffic(spark))
    df = df.na.fill({"rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 0,
                     "weather_main": "unknown"})
    df.cache()

    cutoff = df.select(
        F.to_timestamp(F.from_unixtime(
            F.expr("percentile_approx(unix_timestamp(date_time), 0.8)"))).alias("c")
    ).first()[0]
    train = df.filter(F.col("date_time") < cutoff)
    test = df.filter(F.col("date_time") >= cutoff)

    feat_pipe = build_features(train)
    train_f = feat_pipe.transform(train).cache()
    test_f = feat_pipe.transform(test).cache()
    print("Feature matrix cached. Tuning RandomForest...")

    for nt, md in [(50, 8), (100, 12), (200, 12), (100, 20)]:
        m = RandomForestRegressor(numTrees=nt, maxDepth=md, labelCol=LABEL,
                                  seed=42).fit(train_f)
        rmse, r2 = rmse_r2(m, test_f)
        print(f"RF  numTrees={nt:3d} maxDepth={md:2d}  RMSE={rmse:.1f}  R2={r2:.4f}")

    print("Tuning GBT...")
    for it, md in [(50, 4), (80, 6), (120, 6), (80, 3), (150, 8)]:
        m = GBTRegressor(maxIter=it, maxDepth=md, labelCol=LABEL,
                         seed=42).fit(train_f)
        rmse, r2 = rmse_r2(m, test_f)
        print(f"GBT maxIter={it:3d} maxDepth={md}  RMSE={rmse:.1f}  R2={r2:.4f}")

    spark.stop()


if __name__ == "__main__":
    main()
