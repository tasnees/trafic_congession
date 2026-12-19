# Real-Time Urban Traffic Prediction and Congestion Detection

PySpark application for analysing hourly traffic volume on Interstate 94
(Minneapolis–St Paul) using the UCI **Metro Interstate Traffic Volume** dataset
(48,204 hourly observations, Oct 2012 – Sep 2018).

## Pipeline

| Step | Script | Description |
|------|--------|-------------|
| 1 | `src/01_eda.py` | Exploratory data analysis: schema, nulls, descriptive stats, correlations, hourly/daily/weekly/seasonal patterns (charts -> `report/figures/`) |
| 2 | `src/02_predict.py` | Traffic volume regression with Spark MLlib: LinearRegression, RandomForestRegressor, GBTRegressor; chronological 80/20 split; RMSE/MAE/R² |
| 3 | `src/03_congestion.py` | Congestion level detection: quantile-based rules + unsupervised KMeans clustering ordered by mean volume (Free flow / Moderate / Heavy / Severe) |
| 4 | `src/04_stream.py` | Structured Streaming simulation: monthly CSV chunks are replayed as a live feed, aggregated into 1-hour tumbling windows and labelled with congestion levels |

## Setup

```bash
pip install -r requirements.txt   # requires Java 17 on PATH for PySpark
```

**Windows note:** PySpark needs `JAVA_HOME` (JDK 17) and, for file writes /
streaming checkpoints, `HADOOP_HOME` pointing to a directory containing
`bin/winutils.exe` and `bin/hadoop.dll` (64-bit, e.g. from
github.com/steveloughran/winutils), with that `bin` dir on `PATH`.

Dataset: `data/metro_interstate_traffic_volume.csv` (UCI ML Repository, id 492).

## Run

```bash
python src/01_eda.py
python src/02_predict.py
python src/03_congestion.py
python src/04_stream.py
```

Streaming outputs land in `streaming_output/`; per-month simulated feed files in
`data/stream/` (regenerated automatically if missing).

## Report

See `report/REPORT.md` for the full write-up: problem, approach, experiments,
evaluation results, limitations and improvements.
