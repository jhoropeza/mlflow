# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Quality gate: challenger vs champion
# MAGIC
# MAGIC **What you learn:** `models:/...@alias` URIs, `mlflow.models.evaluate`, a fair gate (same holdout for both), moving `@champion`, and tagging the decision.
# MAGIC
# MAGIC Run it in any environment (`env` widget). In dev and staging the gate decides alone. In prod it also needs a human approval (notebook 03 sets it).
# MAGIC
# MAGIC **Say it in English:** *"Promotion is a metadata change, not a code change. The challenger and the champion are scored on the same holdout, and the champion alias only moves if the challenger is at least as good."*

# COMMAND ----------

# MAGIC %pip install -U "mlflow>=3.4" scikit-learn -q
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./common

# COMMAND ----------

dbutils.widgets.dropdown("env", "dev", ENVS)
dbutils.widgets.text("min_improvement", "0.0")
ENV = dbutils.widgets.get("env")
MIN_IMPROVEMENT = float(dbutils.widgets.get("min_improvement"))
MODEL = model_name(ENV)

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/poc_transformer_failure_{ENV}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 1 · `get_model_version_by_alias`
# MAGIC Which version does each alias point to right now?

# COMMAND ----------

challenger = client.get_model_version_by_alias(MODEL, "challenger")
champ_version = champion_version(ENV)
print(f"challenger: v{challenger.version} | champion: {'v' + champ_version if champ_version else 'none yet'}")

# In prod, require the human approval tag before anything else
if ENV == "prod":
    approval = challenger.tags.get("approval")
    assert approval == "approved", "Prod needs approval: run notebook 03 first (it sets the 'approval' tag)."

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 2 · `mlflow.models.evaluate`
# MAGIC Loads a model from its URI and computes standard classifier metrics on the holdout. Both runs are logged to MLflow, so the decision is auditable.

# COMMAND ----------

holdout = spark.table(table_name(ENV, "holdout")).toPandas()[FEATURES + [LABEL]]


def evaluate(alias: str) -> float:
    with mlflow.start_run(run_name=f"gate_{ENV}_{alias}"):
        result = mlflow.models.evaluate(
            model=f"models:/{MODEL}@{alias}",
            data=holdout,
            targets=LABEL,
            model_type="classifier",
        )
    return result.metrics["f1_score"]


challenger_f1 = evaluate("challenger")
champion_f1 = evaluate("champion") if champ_version else None
print(f"challenger F1 = {challenger_f1:.3f} | champion F1 = {champion_f1 if champion_f1 is None else round(champion_f1, 3)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Commands 3–4 · move `@champion` and tag the decision
# MAGIC We keep the previous champion in a tag, so a rollback (notebook 05) knows where to go back to.

# COMMAND ----------

passed = champion_f1 is None or challenger_f1 >= champion_f1 + MIN_IMPROVEMENT

if passed:
    if champ_version:
        client.set_model_version_tag(MODEL, challenger.version, "previous_champion", champ_version)
    client.set_registered_model_alias(MODEL, "champion", challenger.version)
    client.set_model_version_tag(MODEL, challenger.version, "gate", f"passed f1={challenger_f1:.3f}")
    client.delete_registered_model_alias(MODEL, "challenger")
    print(f"PROMOTED: {MODEL}@champion -> v{challenger.version}")
else:
    client.set_model_version_tag(MODEL, challenger.version, "gate", f"failed f1={challenger_f1:.3f}")
    print(f"REJECTED: champion stays at v{champ_version}")
