# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Train in dev and register the model
# MAGIC
# MAGIC **What you learn:** experiment → run → params/metrics → `log_model` with signature → registered version in Unity Catalog → alias `@challenger`.
# MAGIC
# MAGIC **Say it in English:** *"Every training run is tracked in MLflow, and the model is registered in Unity Catalog with a signature. A new version never goes straight to production: it starts as the challenger."*

# COMMAND ----------

# MAGIC %pip install -U "mlflow>=3.4" scikit-learn -q
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./common

# COMMAND ----------

# The environment is a parameter, so the SAME code runs in dev, staging or prod ("deploy code").
dbutils.widgets.dropdown("env", "dev", ENVS)
dbutils.widgets.text("n_estimators", "100")
ENV = dbutils.widgets.get("env")
N_ESTIMATORS = int(dbutils.widgets.get("n_estimators"))
MODEL = model_name(ENV)
print("environment:", ENV, "| model:", MODEL)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 1 · `mlflow.set_experiment`
# MAGIC An experiment groups runs. Here we use one per environment so dev noise never mixes with prod runs.

# COMMAND ----------

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/poc_transformer_failure_{ENV}")

# COMMAND ----------

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score

SOURCE_TABLE = table_name(ENV, "sensor_readings")
df = spark.table(SOURCE_TABLE).toPandas()
# Delta version of the data we train on: lets you reproduce the run later with time travel
data_version = spark.sql(f"DESCRIBE HISTORY {SOURCE_TABLE} LIMIT 1").first()["version"]

X_train, X_val, y_train, y_val = train_test_split(
    df[FEATURES], df[LABEL], test_size=0.2, random_state=42, stratify=df[LABEL]
)

# Preprocessing INSIDE the model: no training-serving skew
pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=N_ESTIMATORS, max_depth=6, class_weight="balanced", random_state=42)),
])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Commands 2–6 · `start_run`, `log_params`, `log_metrics`, `set_tags`, `log_model`
# MAGIC - `infer_signature` stores the input/output schema. Unity Catalog **requires** a signature.
# MAGIC - `registered_model_name` creates a new **version** of the UC model in the same call.

# COMMAND ----------

from mlflow.models import infer_signature

with mlflow.start_run(run_name=f"rf_{ENV}") as run:
    pipeline.fit(X_train, y_train)
    proba = pipeline.predict_proba(X_val)[:, 1]
    metrics = {
        "val_f1": f1_score(y_val, (proba >= 0.5).astype(int)),
        "val_auc": roc_auc_score(y_val, proba),
    }

    mlflow.log_params({"n_estimators": N_ESTIMATORS, "max_depth": 6, "class_weight": "balanced", "imputer": "median"})
    mlflow.log_metrics(metrics)
    mlflow.set_tags({"env": ENV, "source_table": SOURCE_TABLE, "data_version": str(data_version)})

    signature = infer_signature(X_train, pipeline.predict(X_train))
    model_info = mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="model",
        signature=signature,
        input_example=X_train.head(3),
        registered_model_name=MODEL,
        # Recent MLflow versions default to the safer "skops" format, which asks you to list trusted
        # types for tree models. cloudpickle keeps the PoC simple and works on every MLflow 3 version.
        serialization_format="cloudpickle",
    )

print(metrics)
new_version = model_info.registered_model_version
print(f"registered {MODEL} version {new_version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 7 · `set_registered_model_alias`
# MAGIC Aliases replace the old "Staging/Production" stages. They are named pointers to a version.
# MAGIC Nothing reads `@challenger` in production; notebook 02 decides whether it becomes `@champion`.

# COMMAND ----------

client.set_registered_model_alias(MODEL, "challenger", new_version)
print(f"{MODEL}@challenger -> v{new_version}")
