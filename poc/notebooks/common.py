# Databricks notebook source
# MAGIC %md
# MAGIC # common: shared config and helpers
# MAGIC
# MAGIC The other notebooks load this one with `%run ./common`. Nothing here trains or registers anything.
# MAGIC
# MAGIC **Environments = schemas.** Free Edition gives you one catalog (`workspace`), so we use one schema per environment:
# MAGIC `workspace.dev`, `workspace.staging`, `workspace.prod`. In a company each environment is usually its own **catalog**
# MAGIC (`dev`, `staging`, `prod`) or even its own workspace, with different permissions. The commands are identical.

# COMMAND ----------

import numpy as np
import pandas as pd
import mlflow
from mlflow import MlflowClient

CATALOG = "workspace"
ENVS = ["dev", "staging", "prod"]
MODEL_SHORT_NAME = "transformer_failure"
FEATURES = ["oil_temp_c", "load_pct", "vibration_mm_s", "age_years", "dissolved_gas_ppm"]
LABEL = "failure_30d"

# Every model lives in Unity Catalog with a 3-level name: catalog.schema.model
mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()


def model_name(env: str) -> str:
    """Full Unity Catalog name of the model in one environment."""
    return f"{CATALOG}.{env}.{MODEL_SHORT_NAME}"


def table_name(env: str, table: str) -> str:
    return f"{CATALOG}.{env}.{table}"


def make_sensor_data(n: int = 2000, seed: int = 42, drift: bool = False) -> pd.DataFrame:
    """Synthetic readings from power transformers (energy use case).

    failure_30d = 1 means the transformer failed within 30 days of the reading.
    drift=True simulates a heat wave: hotter oil and higher load than in training.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "transformer_id": [f"TR-{i:05d}" for i in range(n)],
        "oil_temp_c": rng.normal(65, 8, n),
        "load_pct": rng.uniform(30, 100, n),
        "vibration_mm_s": rng.gamma(2.0, 1.5, n),
        "age_years": rng.integers(1, 40, n).astype(float),
        "dissolved_gas_ppm": rng.gamma(3.0, 40, n),
    })
    if drift:
        df["oil_temp_c"] += 12
        df["load_pct"] = np.clip(df["load_pct"] + 15, 0, 120)
    risk = (
        0.08 * (df["oil_temp_c"] - 65)
        + 0.03 * (df["load_pct"] - 65)
        + 0.35 * (df["vibration_mm_s"] - 3)
        + 0.05 * (df["age_years"] - 20)
        + 0.012 * (df["dissolved_gas_ppm"] - 120)
    )
    prob = 1 / (1 + np.exp(-(risk - 1.5)))
    df[LABEL] = (rng.uniform(0, 1, n) < prob).astype(int)
    return df


def champion_version(env: str):
    """Version number behind @champion, or None if there is no champion yet."""
    try:
        return str(client.get_model_version_by_alias(model_name(env), "champion").version)
    except Exception:
        return None
