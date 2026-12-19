"""Exploratory data analysis of the Metro Interstate Traffic Volume dataset.

Run:  python src/01_eda.py
Outputs: console summary + PNG charts under report/figures/
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import DATA_PATH, get_spark, load_traffic

FIG_DIR = os.path.join("report", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    spark = get_spark("traffic-eda")
    sdf = load_traffic(spark)
    sdf.createOrReplaceTempView("traffic")

    # ---- shape, schema, nulls -------------------------------------------------
    n = sdf.count()
    print(f"Rows: {n} | Columns: {len(sdf.columns)}")
    sdf.printSchema()

    from pyspark.sql import functions as F

    null_report = sdf.select(
        *[F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c) for c in sdf.columns]
    ).collect()[0].asDict()
    print("\nNull counts:")
    for k, v in null_report.items():
        if v:
            print(f"  {k}: {v}")

    # ---- descriptive statistics ----------------------------------------------
    sdf.select(
        "traffic_volume", "temp", "rain_1h", "snow_1h", "clouds_all"
    ).describe().show()

    # ---- convert to pandas for plotting --------------------------------------
    pdf = sdf.select(
        "date_time", "traffic_volume", "temp", "rain_1h", "snow_1h",
        "clouds_all", "weather_main", "holiday",
    ).toPandas()
    pdf["date_time"] = pd.to_datetime(pdf["date_time"])
    pdf["hour"] = pdf["date_time"].dt.hour
    pdf["dow"] = pdf["date_time"].dt.dayofweek  # Monday=0
    pdf["month"] = pdf["date_time"].dt.month

    # ---- plots -----------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    pdf.groupby("hour")["traffic_volume"].mean().plot(ax=axes[0, 0], marker="o")
    axes[0, 0].set_title("Mean traffic volume by hour of day")
    axes[0, 0].set_xlabel("Hour"); axes[0, 0].set_ylabel("Volume")

    pdf.groupby("dow")["traffic_volume"].mean().plot(ax=axes[0, 1], marker="o")
    axes[0, 1].set_title("Mean traffic volume by day of week (Mon=0)")
    axes[0, 1].set_xlabel("Day of week")

    monthly = pdf.groupby("month")["traffic_volume"].mean()
    monthly.plot(ax=axes[1, 0], marker="o")
    axes[1, 0].set_title("Mean traffic volume by month")
    axes[1, 0].set_xlabel("Month")

    pdf["traffic_volume"].plot.hist(ax=axes[1, 1], bins=60, color="steelblue")
    axes[1, 1].set_title("Distribution of hourly traffic volume")
    axes[1, 1].set_xlabel("Traffic volume")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "eda_overview.png"), dpi=120)
    plt.close(fig)
    print(f"\nSaved overview chart to {FIG_DIR}/eda_overview.png")

    # ---- weather / holiday effects ---------------------------------------------
    print("\nMean traffic volume by weather_main:")
    print(pdf.groupby("weather_main")["traffic_volume"].agg(["mean", "count"])
          .sort_values("mean", ascending=False).round(0).to_string())

    pdf["is_holiday"] = pdf["holiday"].notna().astype(int)
    print("\nMean traffic volume on holidays vs regular days:")
    print(pdf.groupby("is_holiday")["traffic_volume"].mean().round(0).to_string())

    # ---- correlations -----------------------------------------------------------
    corr = pdf[["traffic_volume", "temp", "rain_1h", "snow_1h", "clouds_all",
                "hour", "dow", "month"]].corr(numeric_only=True)["traffic_volume"]
    print("\nPearson correlation with traffic_volume:")
    print(corr.sort_values(ascending=False).round(3).to_string())

    spark.stop()


if __name__ == "__main__":
    main()
