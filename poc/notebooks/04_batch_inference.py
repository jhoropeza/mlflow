# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Batch inference in prod with `@champion`
# MAGIC
# MAGIC **What you learn:** loading by alias with `mlflow.pyfunc.load_model`, and writing predictions with the model version (you need it later to debug and monitor).
# MAGIC
# MAGIC In a company this notebook would be a scheduled **Job** (e.g. every hour). The code never mentions a version number: promoting or rolling back is just moving the alias.
# MAGIC
# MAGIC **Say it in English:** *"The inference job always loads models:/...@champion, so a promotion or a rollback takes effect on the next run without redeploying anything. Every prediction row stores the model version, which is what makes monitoring and root-cause analysis possible."*

# COMMAND ----------

# MAGIC %pip install -U "mlflow>=3.4" scikit-learn -q
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./common

# COMMAND ----------

ENV = "prod"
MODEL = model_name(ENV)
dbutils.widgets.text("input_table", table_name(ENV, "new_readings"))
INPUT_TABLE = dbutils.widgets.get("input_table")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 1 · `mlflow.pyfunc.load_model("models:/<model>@champion")`
# MAGIC `pyfunc` is MLflow's generic interface: the same `.predict()` works for sklearn, Spark, XGBoost, PyTorch...

# COMMAND ----------

version = champion_version(ENV)
assert version, "No champion in prod yet: run notebooks 01 → 02 → 03 → 02 first."
model = mlflow.pyfunc.load_model(f"models:/{MODEL}@champion")
print(f"loaded {MODEL}@champion = v{version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 2 · predict and append to the predictions table
# MAGIC `pyfunc` only exposes `.predict()`. To also get a probability (a risk score for maintenance teams), we load the same version with the `sklearn` flavor.

# COMMAND ----------

from datetime import datetime, timezone

readings = spark.table(INPUT_TABLE).toPandas()
sk_model = mlflow.sklearn.load_model(f"models:/{MODEL}@champion")

predictions = readings[["transformer_id"] + FEATURES].copy()
predictions["prediction"] = model.predict(readings[FEATURES])
predictions["failure_prob"] = sk_model.predict_proba(readings[FEATURES])[:, 1]
predictions["model_version"] = str(version)
predictions["prediction_ts"] = datetime.now(timezone.utc)

PRED_TABLE = table_name(ENV, "predictions")
spark.createDataFrame(predictions).write.mode("append").option("mergeSchema", "true").saveAsTable(PRED_TABLE)
print(f"{len(predictions)} predictions appended to {PRED_TABLE}")
print(predictions.sort_values("failure_prob", ascending=False).head(10)[["transformer_id", "failure_prob", "model_version"]])
