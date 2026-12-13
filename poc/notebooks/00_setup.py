# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Setup: one schema per environment + data
# MAGIC
# MAGIC **What you learn:** how environments map to Unity Catalog, and why each environment has its own data.
# MAGIC
# MAGIC Run this once.

# COMMAND ----------

# MAGIC %pip install -U "mlflow>=3.4" scikit-learn -q
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./common

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 1 · `CREATE SCHEMA`
# MAGIC One schema per environment. Models, tables and (later) prompts of each environment live inside it.
# MAGIC In a real company you would also `GRANT` different permissions per environment, e.g. only the CI/CD service principal can write to `prod`.

# COMMAND ----------

for env in ENVS:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{env}")
    print(f"schema ready: {CATALOG}.{env}")

# Example of what you would do in a company (it fails in Free Edition if the group does not exist, so it's commented out):
# spark.sql("GRANT USE SCHEMA, SELECT ON SCHEMA workspace.prod TO `ml-consumers`")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 2 · write Delta tables
# MAGIC Each environment gets its own training data and a fixed **holdout** table.
# MAGIC The holdout is what makes promotion fair: champion and challenger are always scored on the **same** rows.

# COMMAND ----------

for i, env in enumerate(ENVS):
    train = make_sensor_data(n=2000, seed=10 + i)
    holdout = make_sensor_data(n=600, seed=100 + i)
    spark.createDataFrame(train).write.mode("overwrite").saveAsTable(table_name(env, "sensor_readings"))
    spark.createDataFrame(holdout).write.mode("overwrite").saveAsTable(table_name(env, "holdout"))
    print(f"{env}: {len(train)} training rows, {len(holdout)} holdout rows, failure rate {train[LABEL].mean():.1%}")

# New, unlabeled readings that production will score in notebook 04
new_readings = make_sensor_data(n=300, seed=999).drop(columns=[LABEL])
spark.createDataFrame(new_readings).write.mode("overwrite").saveAsTable(table_name("prod", "new_readings"))
print("prod.new_readings ready")
