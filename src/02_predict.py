"""Traffic volume prediction with Spark MLlib.

Models: LinearRegression, RandomForestRegressor, GBTRegressor.
Time-based split: train on data before 2017, test on 2017-2018.

Run:  python src/02_predict.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import (
    OneHotEncoder,
    StringIndexer,
    VectorAssembler,
)
from pyspark.ml.regression import (
    GBTRegressor,
    LinearRegression,
    RandomForestRegressor,
)
from pyspark.sql import functions as F

from common import add_time_features, get_spark, load_traffic

LABEL = "traffic_volume"
FEATURE_COLS = [
    "hour", "dayofweek", "month", "is_weekend", "is_holiday",
    "temp", "rain_1h", "snow_1h", "clouds_all",
]
CATEGORICAL = ["weather_main"]


def build_features(df):
    """Assemble numeric + one-hot encoded categorical features."""
    numeric = VectorAssembler(
        inputCols=FEATURE_COLS, outputCol="numeric_features"
    )
    stages = [numeric]
    cat_cols = []
    for col in CATEGORICAL:
        idx = f"{col}_idx"
        stages.append(StringIndexer(inputCol=col, outputCol=idx, handleInvalid="keep"))
        cat_cols.append(idx)
    encoder = OneHotEncoder(inputCols=cat_cols, outputCols=["cat_features"])
    stages.append(encoder)
    assembler = VectorAssembler(
        inputCols=["numeric_features", "cat_features"], outputCol="features"
    )
    stages.append(assembler)
    return Pipeline(stages=stages).fit(df)


def evaluate(model, test):
    pred = model.transform(test)
    metrics = {}
    for m in ["rmse", "mae", "r2"]:
        ev = RegressionEvaluator(labelCol=LABEL, predictionCol="prediction",
                                 metricName=m)
        metrics[m] = ev.evaluate(pred)
    return pred, metrics


def main():
    spark = get_spark("traffic-prediction")
    df = add_time_features(load_traffic(spark))
    df = df.na.fill({"temp": df.select(F.avg("temp")).first()[0],
                     "rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 0,
                     "weather_main": "unknown"})
    df.cache()  # reused by split, feature pipeline and all model evaluations

    # Time-based split: chronological, last ~20% as test
    cutoff = df.select(
        F.to_timestamp(F.from_unixtime(
            F.expr("percentile_approx(unix_timestamp(date_time), 0.8)"))).alias("c")
    ).first()[0]
    train = df.filter(F.col("date_time") < cutoff)
    test = df.filter(F.col("date_time") >= cutoff)
    print(f"Train rows: {train.count()} | Test rows: {test.count()} | cutoff: {cutoff}")

    feat_pipe = build_features(train)
    train_f = feat_pipe.transform(train)
    test_f = feat_pipe.transform(test)

    models = {
        "LinearRegression": LinearRegression(maxIter=50, labelCol=LABEL),
        "RandomForest": RandomForestRegressor(
            numTrees=100, maxDepth=12, labelCol=LABEL, seed=42),
        "GBT": GBTRegressor(maxIter=80, maxDepth=6, labelCol=LABEL, seed=42),
    }

    results = {}
    fitted = {}
    for name, algo in models.items():
        model = algo.fit(train_f)
        fitted[name] = model
        _, metrics = evaluate(model, test_f)
        results[name] = metrics
        print(f"{name:18s} RMSE={metrics['rmse']:.1f}  MAE={metrics['mae']:.1f}  "
              f"R2={metrics['r2']:.4f}")

    # Feature importances of the RandomForest model
    imps = fitted["RandomForest"].featureImportances.toArray()
    names = FEATURE_COLS + [f"{c}_ohe" for c in CATEGORICAL]
    print("\nTop RandomForest feature importances:")
    for n, i in sorted(zip(names, imps), key=lambda x: -x[1])[:8]:
        print(f"  {n:20s} {i:.4f}")

    spark.stop()


if __name__ == "__main__":
    main()
