# Databricks notebook source
# MAGIC %md
# MAGIC # MLflow step by step, in your own flow
# MAGIC
# MAGIC This notebook follows the same order you used in your repo:
# MAGIC
# MAGIC 1. **Feature table**: clean data, saved in Unity Catalog with a primary key
# MAGIC 2. **Spark ML Pipeline**: Imputer → StringIndexer → OneHotEncoder → VectorAssembler → model
# MAGIC 3. **Evaluate**: MAE, median absolute error, RMSE and R²
# MAGIC 4. **Only then MLflow**: record the run, save the model with its signature, register it, give it an alias
# MAGIC 5. **Batch inference**: use the registered model on new data
# MAGIC
# MAGIC **Use case (energy, regression):** predict the daily energy demand of a substation, in MWh.
# MAGIC
# MAGIC Every step starts with a short **"What is this?"** box. Read it before running the cell.

# COMMAND ----------

# MAGIC %pip install -U "mlflow>=3.4" databricks-feature-engineering -q
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import os
import numpy as np
import pandas as pd
from pyspark.sql import functions as F

CATALOG = "workspace"
SCHEMA = "learn"
FEATURE_TABLE = f"{CATALOG}.{SCHEMA}.substation_features"
LABELS_TABLE = f"{CATALOG}.{SCHEMA}.substation_demand_labels"
NEW_DATA_TABLE = f"{CATALOG}.{SCHEMA}.substation_new_days"
PREDICTIONS_TABLE = f"{CATALOG}.{SCHEMA}.substation_demand_predictions"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.substation_demand_model"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
# Serverless has no DBFS root: Spark models need a temporary folder in a Volume (same trick as in your repo)
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.mlflow_tmp")
TMP_VOLUME = f"/Volumes/{CATALOG}/{SCHEMA}/mlflow_tmp"
os.environ["MLFLOW_DFS_TMP"] = TMP_VOLUME

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 1 · Raw data → clean data → feature table
# MAGIC
# MAGIC > **What is this?** A **feature table** is a normal Delta table in Unity Catalog with a **primary key**. It holds the *inputs* of the model (the features), one row per key.
# MAGIC > The **label** (what we want to predict) is kept in a separate table. That way the same features can be reused by many models, and you never mix the answer into the inputs by accident.
# MAGIC
# MAGIC Our raw data has the usual problems: real nulls, empty strings and the text `"null"`.

# COMMAND ----------

rng = np.random.default_rng(7)
n = 1500
raw = pd.DataFrame({
    "reading_id": [f"R-{i:05d}" for i in range(n)],                       # primary key
    "zone": rng.choice(["North", "South", "Center", "", "null"], n, p=[0.35, 0.3, 0.3, 0.03, 0.02]),
    "day_type": rng.choice(["weekday", "weekend", "holiday"], n, p=[0.7, 0.25, 0.05]),
    "avg_temp_c": rng.normal(18, 9, n),
    "customers": rng.integers(2000, 20000, n).astype(float),
    "industrial_share": rng.uniform(0.0, 0.6, n),
})
# Some sensors did not report
raw.loc[rng.choice(n, 120, replace=False), "avg_temp_c"] = None
raw.loc[rng.choice(n, 80, replace=False), "industrial_share"] = None

# The true demand (MWh): more customers, more industry, and more heating/cooling when it's cold or hot
temp = raw["avg_temp_c"].fillna(18)
demand = (
    0.012 * raw["customers"]
    + 90 * raw["industrial_share"].fillna(0.3)
    + 2.2 * np.abs(temp - 18)
    - np.where(raw["day_type"] == "weekday", 0, 25)
    + np.where(raw["zone"] == "South", 15, 0)
    + rng.normal(0, 8, n)
)
raw["demand_mwh"] = demand.round(2)

df_raw = spark.createDataFrame(raw)
display(df_raw.limit(5))

# COMMAND ----------

# Clean: disguised nulls ("" and "null") become real NULL, exactly like in your repo
df_clean = df_raw.withColumn(
    "zone",
    F.when(F.trim(F.lower(F.col("zone"))).isin("", "null", "none"), None).otherwise(F.col("zone")),
)

# Feature table = key + features (NO label)
spark.sql(f"DROP TABLE IF EXISTS {FEATURE_TABLE}")
spark.sql(f"""
    CREATE TABLE {FEATURE_TABLE} (
        reading_id STRING NOT NULL,
        zone STRING,
        day_type STRING,
        avg_temp_c DOUBLE,
        customers DOUBLE,
        industrial_share DOUBLE,
        CONSTRAINT pk_substation PRIMARY KEY (reading_id)
    )
""")
df_clean.select("reading_id", "zone", "day_type", "avg_temp_c", "customers", "industrial_share") \
    .write.mode("append").saveAsTable(FEATURE_TABLE)

# Labels table = key + label
df_clean.select("reading_id", "demand_mwh").write.mode("overwrite").saveAsTable(LABELS_TABLE)
print("feature table and labels table ready")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 2 · Training set: join features + label, then split train / test
# MAGIC
# MAGIC > **What is this?** `create_training_set` takes your labels (key + label) and **looks up** the features in the feature table by key. The result is the table you train on.
# MAGIC > Then we split: **train (80%)** to learn, **test (20%)** to check the model on rows it has never seen.
# MAGIC > We split the *labels* before the lookup, so test rows never influence training.

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup

fe = FeatureEngineeringClient()
FEATURES = ["zone", "day_type", "avg_temp_c", "customers", "industrial_share"]
LABEL = "demand_mwh"

labels = spark.table(LABELS_TABLE)
train_labels, test_labels = labels.randomSplit([0.8, 0.2], seed=42)

lookups = [FeatureLookup(table_name=FEATURE_TABLE, feature_names=FEATURES, lookup_key="reading_id")]

train_df = fe.create_training_set(
    df=train_labels, feature_lookups=lookups, label=LABEL, exclude_columns=["reading_id"]
).load_df()
test_df = fe.create_training_set(
    df=test_labels, feature_lookups=lookups, label=LABEL, exclude_columns=["reading_id"]
).load_df()

print(f"train rows: {train_df.count()} | test rows: {test_df.count()}")
display(train_df.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 3 · The Spark ML Pipeline (your part: imputer, encoding, assembler, model)
# MAGIC
# MAGIC > **What is this?** A `Pipeline` is a list of steps that run in order. `.fit(train_df)` **learns** everything from the training data (medians, category lists, the trees) and returns a `PipelineModel`.
# MAGIC > Because the cleaning steps are *inside* the model, production will apply exactly the same transformations. That's why it's called "no training-serving skew".
# MAGIC
# MAGIC | Step | What it learns from train | What it does |
# MAGIC |---|---|---|
# MAGIC | `Imputer` | the median of each numeric column | fills numeric nulls |
# MAGIC | `StringIndexer` | the list of categories | text → number (`handleInvalid="keep"`: nulls and new categories get their own index) |
# MAGIC | `OneHotEncoder` | number of categories | number → 0/1 vector |
# MAGIC | `VectorAssembler` | nothing | puts all columns into one `features` vector |
# MAGIC | `RandomForestRegressor` | the trees | predicts `demand_mwh` |

# COMMAND ----------

from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor

NUM_TREES = 50
MAX_DEPTH = 6

pipeline = Pipeline(stages=[
    Imputer(inputCols=["avg_temp_c", "industrial_share"],
            outputCols=["avg_temp_imp", "industrial_share_imp"], strategy="median"),
    StringIndexer(inputCols=["zone", "day_type"], outputCols=["zone_idx", "day_type_idx"], handleInvalid="keep"),
    OneHotEncoder(inputCols=["zone_idx", "day_type_idx"], outputCols=["zone_ohe", "day_type_ohe"], handleInvalid="keep"),
    VectorAssembler(inputCols=["zone_ohe", "day_type_ohe", "avg_temp_imp", "customers", "industrial_share_imp"],
                    outputCol="features", handleInvalid="keep"),
    RandomForestRegressor(featuresCol="features", labelCol=LABEL, numTrees=NUM_TREES, maxDepth=MAX_DEPTH, seed=42),
])

pipeline_model = pipeline.fit(train_df)          # learns ONLY from train
test_predictions = pipeline_model.transform(test_df)
display(test_predictions.select(*FEATURES, LABEL, "prediction").limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 4 · Evaluate: MAE, median absolute error, RMSE, R²
# MAGIC
# MAGIC > **What is this?** For regression, the *error* of one row is `prediction - real value`. The metrics summarise all those errors.
# MAGIC
# MAGIC | Metric | Plain meaning | Energy reading |
# MAGIC |---|---|---|
# MAGIC | **MAE** (mean absolute error) | average size of the error | "on average we miss by X MWh" |
# MAGIC | **Median absolute error** | the typical error; ignores a few huge misses | "half of the days we miss by less than X MWh" |
# MAGIC | **RMSE** (root mean squared error) | like MAE but punishes big misses more | big misses are what cost money (buying energy last minute) |
# MAGIC | **R²** | share of the variation the model explains: 1 = perfect, 0 = no better than always predicting the average | "the model explains 90% of the day-to-day changes" |
# MAGIC
# MAGIC Spark's `RegressionEvaluator` gives MAE, RMSE and R². The median absolute error is not built in, so we compute it with `percentile_approx`.

# COMMAND ----------

from pyspark.ml.evaluation import RegressionEvaluator

def spark_metric(name: str) -> float:
    return RegressionEvaluator(labelCol=LABEL, predictionCol="prediction", metricName=name).evaluate(test_predictions)

metrics = {
    "test_mae": spark_metric("mae"),
    "test_rmse": spark_metric("rmse"),
    "test_r2": spark_metric("r2"),
    "test_median_ae": test_predictions.select(
        F.percentile_approx(F.abs(F.col("prediction") - F.col(LABEL)), 0.5).alias("medae")
    ).first()["medae"],
}
for k, v in metrics.items():
    print(f"{k:16s} {v:8.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 5 · Now MLflow. First: `mlflow` vs `client = MlflowClient()`
# MAGIC
# MAGIC Until here, MLflow did nothing. You have a trained `pipeline_model` and some metrics **in memory**. If you close the notebook, they're gone. MLflow's job is to **keep them** and to **manage versions** for production.
# MAGIC
# MAGIC There are two ways to talk to MLflow, and this is the source of most confusion:
# MAGIC
# MAGIC | | `mlflow` (the module) | `client = MlflowClient()` |
# MAGIC |---|---|---|
# MAGIC | Think of it as | your **lab notebook** while you work | the **librarian** of finished models |
# MAGIC | Used for | the **current run**: start it, write params, metrics, save the model | things that **already exist**: versions, aliases, tags, lookups |
# MAGIC | Typical calls | `mlflow.start_run()`, `mlflow.log_param()`, `mlflow.log_metric()`, `mlflow.spark.log_model()`, `mlflow.register_model()`, `mlflow.spark.load_model()` | `client.set_registered_model_alias()`, `client.get_model_version_by_alias()`, `client.set_model_version_tag()`, `client.search_model_versions()` |
# MAGIC | When | **during** training | **after** training (promotion, rollback, checks) |
# MAGIC
# MAGIC Three words to keep apart:
# MAGIC - **Run**: one training attempt. It stores params, metrics and the model files.
# MAGIC - **Registered model**: a name in Unity Catalog, like `workspace.learn.substation_demand_model`. It's the "shelf".
# MAGIC - **Version**: each model you put on the shelf gets a number: v1, v2, v3... Each version points back to the run that created it.

# COMMAND ----------

import mlflow
from mlflow import MlflowClient

mlflow.set_registry_uri("databricks-uc")   # "the shelf" is Unity Catalog
client = MlflowClient()                    # the librarian

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/learn_substation_demand")   # the folder where runs are stored

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 6 · The signature
# MAGIC
# MAGIC > **What is this?** The **signature** is the model's **contract**: the list of input columns with their types, and the output.
# MAGIC > It's like the plug shape of a device: if someone tries to plug in the wrong data (a missing column, a temperature as text), MLflow rejects it *before* the model produces nonsense.
# MAGIC > Unity Catalog **requires** a signature to register a model.
# MAGIC
# MAGIC `infer_signature(example_inputs, example_outputs)` builds it from example rows. Look at the printed result:
# MAGIC - each input column has a **type** (`string`, `double`)
# MAGIC - **required** means it can't be null; **optional** means nulls are allowed. If your examples have no nulls, a column becomes *required* and a null in production would be rejected. That's why we take enough example rows to include some nulls.

# COMMAND ----------

from mlflow.models import infer_signature

# Use enough rows to include some nulls: columns with nulls become "optional" in the contract
example_inputs = train_df.select(*FEATURES).limit(200).toPandas()
example_outputs = test_predictions.select("prediction").limit(200).toPandas()
signature = infer_signature(example_inputs, example_outputs)
print(signature)

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 7 · Record the run: params, metrics, model
# MAGIC
# MAGIC > **What is this?** Everything inside `with mlflow.start_run():` belongs to one run.
# MAGIC > - `log_params`: the settings you chose (numTrees, maxDepth...)
# MAGIC > - `log_metrics`: the results (MAE, RMSE, R², median AE)
# MAGIC > - `mlflow.spark.log_model`: saves the whole `PipelineModel` (imputer, encoders, forest) **plus the signature** inside the run
# MAGIC >
# MAGIC > After this cell, open **Experiments → learn_substation_demand** and you'll see the run with all of it.

# COMMAND ----------

with mlflow.start_run(run_name="rf_demand") as run:
    mlflow.log_params({"model": "RandomForestRegressor", "numTrees": NUM_TREES, "maxDepth": MAX_DEPTH,
                       "imputer": "median", "feature_table": FEATURE_TABLE})
    mlflow.log_metrics(metrics)
    mlflow.spark.log_model(
        spark_model=pipeline_model,
        artifact_path="model",
        signature=signature,
        dfs_tmpdir=TMP_VOLUME,
    )
    run_id = run.info.run_id

print("run_id:", run_id)

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 8 · Register the model: put it on the shelf
# MAGIC
# MAGIC > **What is this?** The model is now saved *inside a run*. **Registering** copies it into Unity Catalog under a name, and gives it a **version number**.
# MAGIC > `runs:/<run_id>/model` means "the folder called `model` inside that run".

# COMMAND ----------

model_version = mlflow.register_model(model_uri=f"runs:/{run_id}/model", name=MODEL_NAME)
print(f"registered {MODEL_NAME} version {model_version.version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 9 · Alias: a sticky note that says "this is the one in production"
# MAGIC
# MAGIC > **What is this?** An **alias** is a name you stick on one version, like `champion`. Production code never says "version 3"; it says `@champion`.
# MAGIC > To promote a new version, or to roll back, you just **move the sticky note**. No code changes.
# MAGIC > This is the **client** (the librarian), because the version already exists.

# COMMAND ----------

client.set_registered_model_alias(name=MODEL_NAME, alias="champion", version=model_version.version)

champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
print(f"{MODEL_NAME}@champion -> version {champion.version} (created by run {champion.run_id})")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 10 · Batch inference
# MAGIC
# MAGIC > **What is this?** **Inference** = using the model to predict. **Batch** = predicting a **whole table at once**, usually on a schedule (e.g. every night: "forecast tomorrow's demand for all substations").
# MAGIC > The other option is **real-time** (online): one request at a time, through a Model Serving endpoint, answering in milliseconds.
# MAGIC > For daily demand planning, batch is simpler and cheaper.
# MAGIC >
# MAGIC > The steps are always: **load the model by alias → read new data → `transform` → save predictions**. We also save the `model_version`, so later we know which model made each prediction.

# COMMAND ----------

# New days we want to forecast (no label: we don't know the demand yet)
new_days = spark.createDataFrame(pd.DataFrame({
    "reading_id": ["N-001", "N-002", "N-003"],
    "zone": ["North", "South", None],
    "day_type": ["weekday", "holiday", "weekend"],
    "avg_temp_c": [2.0, 31.0, None],
    "customers": [15000.0, 8000.0, 12000.0],
    "industrial_share": [0.45, None, 0.10],
}))
new_days.write.mode("overwrite").saveAsTable(NEW_DATA_TABLE)

# 1. Load the model by alias
champion_version = client.get_model_version_by_alias(MODEL_NAME, "champion").version
model = mlflow.spark.load_model(f"models:/{MODEL_NAME}@champion", dfs_tmpdir=TMP_VOLUME)

# 2-3. Read new data and predict
predictions = (
    model.transform(spark.table(NEW_DATA_TABLE))
    .select("reading_id", *FEATURES, F.round("prediction", 1).alias("predicted_demand_mwh"))
    .withColumn("model_version", F.lit(str(champion_version)))
    .withColumn("prediction_ts", F.current_timestamp())
)

# 4. Save
predictions.write.mode("append").saveAsTable(PREDICTIONS_TABLE)
display(spark.table(PREDICTIONS_TABLE))

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 11 · Champion vs Challenger: should the new model replace the old one?
# MAGIC
# MAGIC > **What is this?** You trained a new model. Is it better than the one in production? You never just replace it: you compare.
# MAGIC > - **Champion** = the version production uses now (`@champion`).
# MAGIC > - **Challenger** = the new version that wants the job (`@challenger`).
# MAGIC >
# MAGIC > **The golden rule:** compare both on **the same data**. If each model is scored on a different test set, the comparison means nothing.
# MAGIC > **The decision:** the challenger wins only if its error is lower (MAE, RMSE) and its R² is not worse. Then `@champion` moves to it. If not, nothing changes.
# MAGIC >
# MAGIC > Steps: train a new model → log + register it (version 2) → alias `@challenger` → load **both** by alias → score both on the same test set → decide → move the alias (or not).

# COMMAND ----------

# 1. Train a different model: fewer, deeper trees (the "challenger")
challenger_pipeline = Pipeline(stages=pipeline.getStages()[:-1] + [
    RandomForestRegressor(featuresCol="features", labelCol=LABEL, numTrees=10, maxDepth=10, seed=42)
])

with mlflow.start_run(run_name="rf_demand_challenger") as run:
    challenger_model = challenger_pipeline.fit(train_df)
    mlflow.log_params({"model": "RandomForestRegressor", "numTrees": 10, "maxDepth": 10})
    mlflow.spark.log_model(spark_model=challenger_model, artifact_path="model",
                           signature=signature, dfs_tmpdir=TMP_VOLUME)
    challenger_run_id = run.info.run_id

# 2. Register it (new version) and put the "challenger" sticky note on it
challenger_version = mlflow.register_model(f"runs:/{challenger_run_id}/model", MODEL_NAME).version
client.set_registered_model_alias(MODEL_NAME, "challenger", challenger_version)
print(f"challenger = version {challenger_version}")

# COMMAND ----------

# 3. Load BOTH models by alias and score them on the SAME test set
def score(alias: str) -> dict:
    model = mlflow.spark.load_model(f"models:/{MODEL_NAME}@{alias}", dfs_tmpdir=TMP_VOLUME)
    preds = model.transform(test_df)
    ev = lambda m: RegressionEvaluator(labelCol=LABEL, predictionCol="prediction", metricName=m).evaluate(preds)
    return {"mae": ev("mae"), "rmse": ev("rmse"), "r2": ev("r2")}

champion_scores = score("champion")
challenger_scores = score("challenger")

comparison = pd.DataFrame({"champion": champion_scores, "challenger": challenger_scores}).round(3)
print(comparison)

# COMMAND ----------

# 4. Decide and move the alias (the client: the versions already exist)
champion_version = client.get_model_version_by_alias(MODEL_NAME, "champion").version

challenger_wins = (
    challenger_scores["mae"] < champion_scores["mae"]
    and challenger_scores["rmse"] < champion_scores["rmse"]
    and challenger_scores["r2"] >= champion_scores["r2"]
)

if challenger_wins:
    # remember who was champion before, so we can roll back later
    client.set_model_version_tag(MODEL_NAME, challenger_version, "previous_champion", str(champion_version))
    client.set_registered_model_alias(MODEL_NAME, "champion", challenger_version)
    print(f"PROMOTED: @champion moves from v{champion_version} to v{challenger_version}")
else:
    print(f"REJECTED: @champion stays on v{champion_version}; v{challenger_version} is not better")

client.set_model_version_tag(MODEL_NAME, challenger_version, "decision", "promoted" if challenger_wins else "rejected")
client.delete_registered_model_alias(MODEL_NAME, "challenger")   # the contest is over

# COMMAND ----------

# MAGIC %md
# MAGIC **Rollback** (if the new champion misbehaves in production) is one line, moving the sticky note back:
# MAGIC ```python
# MAGIC client.set_registered_model_alias(MODEL_NAME, "champion", previous_version)
# MAGIC ```
# MAGIC The batch inference job (Step 10) loads `@champion`, so its next run uses whichever version the alias points to. No code changes.
# MAGIC
# MAGIC **Say it in English:** *"A new model is registered as the challenger. I load the champion and the challenger by alias and score both on the same held-out data. The champion alias only moves if the challenger has lower MAE and RMSE and an R² that is at least as good. I keep the previous champion in a tag, so a rollback is one command."*

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Recap: the whole flow in 11 lines
# MAGIC
# MAGIC | # | Step | Code | Who |
# MAGIC |---|---|---|---|
# MAGIC | 1 | Feature table | `CREATE TABLE ... PRIMARY KEY` + `saveAsTable` | Spark |
# MAGIC | 2 | Training set | `fe.create_training_set(...).load_df()` | Feature Engineering |
# MAGIC | 3 | Pipeline | `pipeline.fit(train_df)` | Spark ML |
# MAGIC | 4 | Metrics | `RegressionEvaluator` (mae, rmse, r2) + median AE | Spark ML |
# MAGIC | 5 | Signature | `infer_signature(inputs, outputs)` | `mlflow` |
# MAGIC | 6 | Run | `mlflow.start_run()`, `log_params`, `log_metrics` | `mlflow` |
# MAGIC | 7 | Save model | `mlflow.spark.log_model(..., signature=...)` | `mlflow` |
# MAGIC | 8 | Register | `mlflow.register_model("runs:/<id>/model", name)` → version | `mlflow` |
# MAGIC | 9 | Alias | `client.set_registered_model_alias(name, "champion", v)` | `client` |
# MAGIC | 10 | Batch inference | `mlflow.spark.load_model("models:/name@champion")` → `transform` → save | `mlflow` + Spark |
# MAGIC | 11 | Champion vs challenger | load both by alias → score on the same test set → `client.set_registered_model_alias(name, "champion", winner)` | `mlflow` + `client` |
# MAGIC
# MAGIC **Say it in English (30 seconds):** *"I build a feature table in Unity Catalog, create a training set with feature lookups, and train a Spark ML pipeline that includes imputation and encoding. I evaluate it with MAE, RMSE and R². Then I log the run to MLflow with params, metrics and the model with its signature, register it in Unity Catalog, and point the champion alias to it. The batch inference job always loads the champion, so promoting or rolling back is just moving the alias."*
# MAGIC
# MAGIC **Practice:** change the challenger in Step 11 (e.g. `numTrees=100, maxDepth=8`) and run Step 11 again. Watch the versions and aliases change in **Catalog → workspace → learn → Models**.
