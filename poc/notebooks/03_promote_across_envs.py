# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Promote across environments: dev → staging → prod
# MAGIC
# MAGIC **What you learn:** `copy_model_version` between environments, human approval for prod, and the two strategies.
# MAGIC
# MAGIC Here we use **"deploy models"**: the exact artifact that passed dev is copied to staging, and the one that passed staging is copied to prod.
# MAGIC Databricks' default recommendation is **"deploy code"**: the same `01_train` notebook runs as a job in each environment (`env=prod`), driven by Git + CI/CD.
# MAGIC You can do both with this PoC: `01_train` already takes `env` as a parameter.
# MAGIC
# MAGIC **Say it in English:** *"Deploy code is the default because each environment trains on its own data and everything goes through Git. Deploy models makes sense when training is expensive: then I copy the exact version that was validated, so what reaches prod is byte-for-byte what we tested."*
# MAGIC
# MAGIC ### The full sequence you will run
# MAGIC 1. `01_train` env=dev → `02_validate_and_promote` env=dev
# MAGIC 2. **this notebook** from_env=dev → `02_validate_and_promote` env=staging
# MAGIC 3. **this notebook** from_env=staging, approved_by=your name → `02_validate_and_promote` env=prod

# COMMAND ----------

# MAGIC %pip install -U "mlflow>=3.4" scikit-learn -q
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./common

# COMMAND ----------

dbutils.widgets.dropdown("from_env", "dev", ["dev", "staging"])
dbutils.widgets.text("approved_by", "")
FROM_ENV = dbutils.widgets.get("from_env")
TO_ENV = {"dev": "staging", "staging": "prod"}[FROM_ENV]
APPROVED_BY = dbutils.widgets.get("approved_by").strip()
SRC, DST = model_name(FROM_ENV), model_name(TO_ENV)
print(f"{SRC}@champion  ->  {DST}@challenger")

if TO_ENV == "prod":
    assert APPROVED_BY, "Promoting to prod needs a human: fill the 'approved_by' widget."

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 1 · `copy_model_version`
# MAGIC Copies the version (artifact, signature, lineage) into the destination model. It gets a **new version number** there.

# COMMAND ----------

copied = client.copy_model_version(src_model_uri=f"models:/{SRC}@champion", dst_name=DST)
src_version = client.get_model_version_by_alias(SRC, "champion").version
print(f"copied {SRC} v{src_version} -> {DST} v{copied.version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Commands 2–3 · alias + tags (traceability and approval)
# MAGIC In a company, the approval would be the **MLflow 3 deployment job** approval task (an "Approve" button that sets a UC tag) or a pull request review. Here a tag plays that role.

# COMMAND ----------

client.set_registered_model_alias(DST, "challenger", copied.version)
client.set_model_version_tag(DST, copied.version, "promoted_from", f"{SRC} v{src_version}")
if TO_ENV == "prod":
    client.set_model_version_tag(DST, copied.version, "approval", "approved")
    client.set_model_version_tag(DST, copied.version, "approved_by", APPROVED_BY)

print(f"{DST}@challenger -> v{copied.version}. Next: run 02_validate_and_promote with env={TO_ENV}")
