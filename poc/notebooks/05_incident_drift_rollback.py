# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Production incident: drift and a bad model → rollback
# MAGIC
# MAGIC **What you learn:** how to detect data drift (PSI), how to spot a bad model, and how to roll back in seconds by moving an alias.
# MAGIC
# MAGIC Framework to say out loud: **detect → triage → mitigate (rollback) → root cause → fix and prevent.**
# MAGIC
# MAGIC **Say it in English:** *"First I contain the impact: I move the champion alias back to the previous version, and the next batch run uses it with no deployment. Then I look for the root cause: is it the data, like drift or broken sensors, or the model itself?"*

# COMMAND ----------

# MAGIC %pip install -U "mlflow>=3.4" scikit-learn -q
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./common

# COMMAND ----------

ENV = "prod"
MODEL = model_name(ENV)
good_version = champion_version(ENV)
assert good_version, "Run the full flow first so prod has a champion."
print(f"current prod champion: v{good_version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part A · Data drift: a heat wave
# MAGIC **PSI (Population Stability Index)** compares the distribution of a feature in training vs. now. Rule of thumb: < 0.1 stable, 0.1–0.2 watch, > 0.2 significant drift.
# MAGIC In a company you would not hand-code this: **Lakehouse Monitoring** computes drift metrics on the predictions table on a schedule, and a SQL alert fires. The idea is the same.

# COMMAND ----------

def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


training = spark.table(table_name(ENV, "sensor_readings")).toPandas()
heat_wave = make_sensor_data(n=500, seed=2024, drift=True)

drift_report = pd.DataFrame({
    "feature": FEATURES,
    "psi": [psi(training[f], heat_wave[f]) for f in FEATURES],
})
drift_report["status"] = np.where(drift_report["psi"] > 0.2, "DRIFT", "ok")
print(drift_report)

# COMMAND ----------

# MAGIC %md
# MAGIC **Triage:** oil temperature and load drifted. Is it a broken sensor (data problem → fix the pipeline) or a real change (heat wave → the model may need retraining with recent data)?
# MAGIC Here it's real, so the fix is: retrain with recent data → same gate (02) → same promotion flow (03). Never a shortcut.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part B · A bad model reaches prod
# MAGIC We simulate a mistake: someone registers a model trained on shuffled labels and points `@champion` at it, skipping the gate.

# COMMAND ----------

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from mlflow.models import infer_signature

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/poc_transformer_failure_{ENV}")

shuffled_labels = training[LABEL].sample(frac=1, random_state=0).values
bad = Pipeline([("scale", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=20, random_state=0))])
bad.fit(training[FEATURES], shuffled_labels)

with mlflow.start_run(run_name="BAD_model_incident_sim"):
    info = mlflow.sklearn.log_model(
        sk_model=bad, name="model",
        signature=infer_signature(training[FEATURES], bad.predict(training[FEATURES])),
        registered_model_name=MODEL,
        serialization_format="cloudpickle",
    )
bad_version = info.registered_model_version
client.set_model_version_tag(MODEL, bad_version, "previous_champion", good_version)
client.set_registered_model_alias(MODEL, "champion", bad_version)
print(f"INCIDENT: {MODEL}@champion now points to bad v{bad_version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Detect: score the current champion on recently labeled data
# MAGIC In real life the labels arrive later (a transformer did or didn't fail within 30 days). The holdout plays that role here.

# COMMAND ----------

from sklearn.metrics import f1_score

holdout = spark.table(table_name(ENV, "holdout")).toPandas()


def champion_f1() -> float:
    m = mlflow.pyfunc.load_model(f"models:/{MODEL}@champion")
    return f1_score(holdout[LABEL], m.predict(holdout[FEATURES]))


print(f"F1 of current champion: {champion_f1():.3f}  (the good model scored much higher)")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Mitigate: rollback = move the alias back (one command)
# MAGIC The previous champion was stored as a tag, so we don't need to remember it.

# COMMAND ----------

current = client.get_model_version_by_alias(MODEL, "champion")
previous = current.tags["previous_champion"]
client.set_registered_model_alias(MODEL, "champion", previous)
client.set_model_version_tag(MODEL, current.version, "status", "rolled_back")
print(f"ROLLBACK: {MODEL}@champion -> v{previous}")
print(f"F1 of champion after rollback: {champion_f1():.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Root cause and prevention (what you'd say)
# MAGIC - **Root cause:** the bad version has no `gate` tag → it skipped the quality gate.
# MAGIC - **Prevent:** only the CI/CD service principal can set aliases in prod (`GRANT` on the prod schema), and the deployment job runs the gate + approval before any alias moves.
# MAGIC - **Debug tools:** the `predictions` table stores `model_version`; `DESCRIBE HISTORY` on input tables shows schema/data changes; Delta time travel (`VERSION AS OF`) reproduces the exact input.

# COMMAND ----------

# Optional, if your workspace allows it: real Lakehouse Monitoring on the predictions table.
# from databricks.sdk import WorkspaceClient
# from databricks.sdk.service.catalog import MonitorInferenceLog, MonitorInferenceLogProblemType
# w = WorkspaceClient()
# w.quality_monitors.create(
#     table_name=table_name("prod", "predictions"),
#     assets_dir=f"/Workspace/Users/{user}/monitoring",
#     output_schema_name=f"{CATALOG}.prod",
#     inference_log=MonitorInferenceLog(
#         problem_type=MonitorInferenceLogProblemType.PROBLEM_TYPE_CLASSIFICATION,
#         prediction_col="prediction", timestamp_col="prediction_ts",
#         model_id_col="model_version", granularities=["1 day"],
#     ),
# )
