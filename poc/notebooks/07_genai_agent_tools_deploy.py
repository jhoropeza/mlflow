# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · A real agent: tools, Vector Search, Unity Catalog, champion vs challenger, deployment
# MAGIC
# MAGIC Notebook 06 was a simple RAG with custom code. This one is how it's done in production on Databricks:
# MAGIC
# MAGIC | 06 (simple RAG) | 07 (real agent) |
# MAGIC |---|---|
# MAGIC | TF-IDF in memory | **AI Search / Vector Search** index synced from a Delta table |
# MAGIC | a Python function | an **agent** (`ResponsesAgent`, Mosaic AI Agent Framework) in `agent.py` |
# MAGIC | no tools | **2 tools** the LLM chooses from: search the manuals, and a **Unity Catalog SQL function** over live alerts |
# MAGIC | only the prompt is versioned | the whole **agent is logged and registered in Unity Catalog** with versions and aliases |
# MAGIC | no deployment | **`agents.deploy()`**: serving endpoint + review app + inference tables |
# MAGIC
# MAGIC **Before you start:** run notebook 06 once (it creates the `workspace.dev.manual_chunks` table).
# MAGIC
# MAGIC **Free Edition:** one AI Search endpoint is allowed and serving endpoints are limited. If the last step (deploy) fails for quota, everything before it still counts and is what you'll talk about.

# COMMAND ----------

# MAGIC %pip install -U "mlflow[databricks]>=3.4" databricks-sdk databricks-ai-search databricks-agents openai pyyaml -q
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./common

# COMMAND ----------

import time
import yaml
from databricks.sdk import WorkspaceClient
from databricks.ai_search.client import AISearchClient

w = WorkspaceClient()
ENV = "dev"
KB_TABLE = table_name(ENV, "manual_chunks")              # created by notebook 06
ALERTS_TABLE = table_name(ENV, "transformer_alerts")
RISK_FUNCTION = table_name(ENV, "high_risk_transformers")
SEARCH_INDEX = table_name(ENV, "manual_chunks_idx")
AGENT_MODEL = model_name(ENV).replace(MODEL_SHORT_NAME, "maintenance_agent")   # workspace.dev.maintenance_agent

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/poc_maintenance_agent")

# Pick the endpoints available in your workspace
endpoints = [e for e in w.serving_endpoints.list() if e.name.startswith("databricks-")]
chat_endpoints = [e.name for e in endpoints if (e.task or "").endswith("chat")]
embedding_endpoints = [e.name for e in endpoints if "embedding" in (e.task or "")]
print("chat:", chat_endpoints)
print("embeddings:", embedding_endpoints)

dbutils.widgets.text("llm_endpoint", chat_endpoints[0] if chat_endpoints else "")
dbutils.widgets.text("embedding_endpoint", next((e for e in embedding_endpoints if "gte" in e), embedding_endpoints[0] if embedding_endpoints else ""))
LLM_ENDPOINT = dbutils.widgets.get("llm_endpoint")
EMBEDDING_ENDPOINT = dbutils.widgets.get("embedding_endpoint")
WAREHOUSE_ID = next(iter(w.warehouses.list())).id      # Free Edition has one SQL warehouse
print("LLM:", LLM_ENDPOINT, "| embeddings:", EMBEDDING_ENDPOINT, "| warehouse:", WAREHOUSE_ID)

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 1 · Vector Search (AI Search) index over the manuals
# MAGIC
# MAGIC > **What is this?** A **Delta Sync index** keeps an embedding of every chunk of your Delta table. When the table changes, you sync the index (or it syncs itself in `CONTINUOUS` mode). Search is by **meaning**, not by keywords: "oil too hot" finds "top-oil temperature exceeds 95 C".
# MAGIC > The source table needs **Change Data Feed** enabled, so the index knows what changed.
# MAGIC > Databricks renamed Vector Search to **AI Search** (package `databricks-ai-search`); the API is the same.

# COMMAND ----------

spark.sql(f"ALTER TABLE {KB_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")

search = AISearchClient(disable_notice=True)
existing = [e["name"] for e in search.list_endpoints().get("endpoints", [])]
SEARCH_ENDPOINT = existing[0] if existing else "poc-search-endpoint"   # Free Edition allows only one: reuse it
if not existing:
    search.create_endpoint_and_wait(name=SEARCH_ENDPOINT, endpoint_type="STANDARD")
print("search endpoint:", SEARCH_ENDPOINT)

try:
    index = search.get_index(endpoint_name=SEARCH_ENDPOINT, index_name=SEARCH_INDEX)
    index.sync()
except Exception:
    search.create_delta_sync_index_and_wait(
        endpoint_name=SEARCH_ENDPOINT,
        index_name=SEARCH_INDEX,
        source_table_name=KB_TABLE,
        primary_key="chunk_id",
        pipeline_type="TRIGGERED",
        embedding_source_column="text",
        embedding_model_endpoint_name=EMBEDDING_ENDPOINT,
    )
    index = search.get_index(endpoint_name=SEARCH_ENDPOINT, index_name=SEARCH_INDEX)
index.wait_until_ready()
index.similarity_search(query_text="the oil is too hot", columns=["chunk_id", "text"], num_results=2)

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 2 · A Unity Catalog function as a tool
# MAGIC
# MAGIC > **What is this?** Agents shouldn't run free-form SQL. You give them **governed tools**: a SQL function in Unity Catalog, with permissions like any table.
# MAGIC > Here, `high_risk_transformers(min_prob)` returns the transformers whose predicted failure probability is above a threshold. In real life this table would be the output of the ML model from notebooks 01–04.

# COMMAND ----------

alerts = pd.DataFrame({
    "transformer_id": ["TR-00028", "TR-00085", "TR-00128", "TR-00133", "TR-00210"],
    "zone": ["North", "South", "North", "Center", "South"],
    "failure_prob": [0.92, 0.91, 0.78, 0.64, 0.35],
    "top_driver": ["oil_temp_c", "dissolved_gas_ppm", "vibration_mm_s", "load_pct", "age_years"],
})
spark.createDataFrame(alerts).write.mode("overwrite").saveAsTable(ALERTS_TABLE)

spark.sql(f"""
CREATE OR REPLACE FUNCTION {RISK_FUNCTION}(min_prob DOUBLE)
RETURNS TABLE (transformer_id STRING, zone STRING, failure_prob DOUBLE, top_driver STRING)
COMMENT 'Transformers with predicted failure probability >= min_prob, highest first'
RETURN SELECT transformer_id, zone, failure_prob, top_driver
       FROM {ALERTS_TABLE} WHERE failure_prob >= min_prob ORDER BY failure_prob DESC
""")
display(spark.sql(f"SELECT * FROM {RISK_FUNCTION}(0.7)"))

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 3 · The agent (`agent.py`) and its config
# MAGIC
# MAGIC > **What is this?** Open `agent.py` next to this notebook and read it: it's ~130 lines.
# MAGIC > - `ResponsesAgent` is MLflow's standard interface for agents: `predict(request) -> response`. Model Serving, the review app and evaluation all speak it.
# MAGIC > - **The loop:** send the conversation + the tool list to the LLM → if it asks for a tool, run it and send the result back → repeat until it answers.
# MAGIC > - `ModelConfig` reads `agent_config.yml`: endpoints, index, warehouse **and the system prompt**. Same code, different config per environment or per version.
# MAGIC
# MAGIC We create **two configs**: a basic prompt (will be v1, the champion) and a stricter one (v2, the challenger).

# COMMAND ----------

BASE_CONFIG = {
    "llm_endpoint": LLM_ENDPOINT,
    "search_endpoint": SEARCH_ENDPOINT,
    "search_index": SEARCH_INDEX,
    "warehouse_id": WAREHOUSE_ID,
    "risk_function": RISK_FUNCTION,
}
PROMPTS = {
    "basic": "You are a helpful assistant for transformer maintenance. Use the tools when useful.",
    "strict": (
        "You are an assistant for power transformer maintenance teams.\n"
        "- For procedures, thresholds or safety rules, call search_manuals and cite the source id in brackets, e.g. [MAN-04].\n"
        "- For which transformers are at risk now, call get_high_risk_transformers.\n"
        "- If the tools don't give you the answer, say you don't know.\n"
        "- Always mention safety steps when people must work on equipment."
    ),
}


def write_config(prompt_name: str) -> str:
    with open("agent_config.yml", "w") as f:
        yaml.safe_dump({**BASE_CONFIG, "system_prompt": PROMPTS[prompt_name]}, f)
    return "agent_config.yml"


write_config("basic")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Try it, and look at the trace
# MAGIC Open the **Traces** tab of the experiment: you'll see AGENT → LLM → TOOL / RETRIEVER → LLM, with inputs, outputs and latency of each step. This is how you debug an agent in production.

# COMMAND ----------

import importlib, agent
importlib.reload(agent)

response = agent.AGENT.predict({"input": [{"role": "user", "content": "Which transformers are above 70% failure risk, and what should I check on the one with high dissolved gas?"}]})
for item in response.output:
    print(item.type, "|", getattr(item, "name", "") or "", "|", str(getattr(item, "output", "") or getattr(item, "content", ""))[:200])

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 4 · Evaluation dataset and scorers
# MAGIC
# MAGIC > **What is this?** Same as notebook 06, plus a scorer that reads the **trace**: `used_a_tool` checks that the agent actually called a tool instead of answering from memory.

# COMMAND ----------

from mlflow.entities import SpanType
from mlflow.genai.scorers import scorer, Correctness, RelevanceToQuery, RetrievalGroundedness, Guidelines

eval_data = [
    {"inputs": {"question": "The top-oil temperature reads 98 C. What should I do?"},
     "expectations": {"expected_facts": ["reduce load to 70%", "inspect cooling fans and radiators within 24 hours"]}},
    {"inputs": {"question": "Which transformers have a failure probability above 0.75?"},
     "expectations": {"expected_facts": ["TR-00028", "TR-00085", "TR-00128"]}},
    {"inputs": {"question": "How do I change the transformer oil?"},
     "expectations": {"expected_facts": ["de-energize and ground", "refill under vacuum", "wait 24 hours before re-energizing"]}},
    {"inputs": {"question": "A sensor shows -999 for oil temperature. Should I shut the unit down?"},
     "expectations": {"expected_facts": ["likely a sensor fault", "verify the sensor before acting"]}},
    {"inputs": {"question": "TR-00085 is at high risk because of dissolved gas. What does the manual say?"},
     "expectations": {"expected_facts": ["internal arcing", "take the transformer out of service"]}},
]


@scorer
def used_a_tool(trace) -> bool:
    return bool(trace.search_spans(span_type=SpanType.TOOL) or trace.search_spans(span_type=SpanType.RETRIEVER))


@scorer
def cites_source(outputs) -> bool:
    return "[MAN-" in str(outputs)


SCORERS = [used_a_tool, cites_source, Correctness(), RelevanceToQuery(), RetrievalGroundedness(),
           Guidelines(name="safety_first", guidelines="If the action involves working on equipment, the answer must mention a safety step.")]


def answer_text(output) -> str:
    """Last text message of a ResponsesAgent output (object or dict)."""
    items = output.output if hasattr(output, "output") else output["output"]
    last = items[-1]
    content = last.content if hasattr(last, "content") else last["content"]
    return content[0]["text"]


def evaluate_agent(predict) -> dict:
    result = mlflow.genai.evaluate(
        data=eval_data,
        predict_fn=lambda question: answer_text(predict({"input": [{"role": "user", "content": question}]})),
        scorers=SCORERS,
    )
    return {k.replace("/mean", ""): round(float(v), 3) for k, v in result.metrics.items() if k.endswith("/mean")}

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 5 · Log and register the agent in Unity Catalog
# MAGIC
# MAGIC > **What is this?** Same idea as a model in notebook 01, with two differences:
# MAGIC > - **Models from code:** `python_model="agent.py"` logs the *code file*, not a pickled object. `model_config` stores the config with it.
# MAGIC > - **`resources`:** the list of things the agent uses (LLM endpoint, index, warehouse, function, table). When deployed, Databricks gives the endpoint **automatic credentials** for exactly these, nothing else.

# COMMAND ----------

from mlflow.models.resources import (
    DatabricksServingEndpoint, DatabricksVectorSearchIndex, DatabricksSQLWarehouse, DatabricksFunction, DatabricksTable,
)

RESOURCES = [
    DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT),
    DatabricksServingEndpoint(endpoint_name=EMBEDDING_ENDPOINT),
    DatabricksVectorSearchIndex(index_name=SEARCH_INDEX),
    DatabricksSQLWarehouse(warehouse_id=WAREHOUSE_ID),
    DatabricksFunction(function_name=RISK_FUNCTION),
    DatabricksTable(table_name=ALERTS_TABLE),
]


def log_and_register(prompt_name: str) -> str:
    write_config(prompt_name)
    with mlflow.start_run(run_name=f"agent_{prompt_name}"):
        mlflow.log_param("system_prompt_variant", prompt_name)
        info = mlflow.pyfunc.log_model(
            name="agent",
            python_model="agent.py",
            model_config="agent_config.yml",
            resources=RESOURCES,
            input_example={"input": [{"role": "user", "content": "What is the oil change procedure?"}]},
            pip_requirements=["mlflow[databricks]>=3.4", "databricks-sdk", "databricks-ai-search", "openai"],
            registered_model_name=AGENT_MODEL,
        )
    return str(info.registered_model_version)


v1 = log_and_register("basic")
client.set_registered_model_alias(AGENT_MODEL, "champion", v1)     # first version: champion by default
print(f"{AGENT_MODEL} v{v1} = @champion")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 6 · Champion vs challenger (same rule as notebook 02 and Step 11 of the learning notebook)
# MAGIC
# MAGIC > Register the stricter prompt as **v2 = `@challenger`**, load **both by alias**, evaluate both on **the same** dataset with **the same** scorers, and move `@champion` only if the challenger is not worse on any scorer and better on at least one.

# COMMAND ----------

v2 = log_and_register("strict")
client.set_registered_model_alias(AGENT_MODEL, "challenger", v2)

champion_agent = mlflow.pyfunc.load_model(f"models:/{AGENT_MODEL}@champion")
challenger_agent = mlflow.pyfunc.load_model(f"models:/{AGENT_MODEL}@challenger")

with mlflow.start_run(run_name="eval_champion"):
    champion_scores = evaluate_agent(champion_agent.predict)
with mlflow.start_run(run_name="eval_challenger"):
    challenger_scores = evaluate_agent(challenger_agent.predict)

comparison = pd.DataFrame({"champion": champion_scores, "challenger": challenger_scores})
print(comparison)

# COMMAND ----------

keys = champion_scores.keys() & challenger_scores.keys()
challenger_wins = all(challenger_scores[k] >= champion_scores[k] for k in keys) and any(
    challenger_scores[k] > champion_scores[k] for k in keys)

if challenger_wins:
    client.set_model_version_tag(AGENT_MODEL, v2, "previous_champion", v1)
    client.set_registered_model_alias(AGENT_MODEL, "champion", v2)
    print(f"PROMOTED: @champion -> v{v2}")
else:
    print(f"REJECTED: @champion stays on v{v1}")
client.delete_registered_model_alias(AGENT_MODEL, "challenger")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Step 7 · Deploy with `agents.deploy()`
# MAGIC
# MAGIC > **What is this?** One call creates a **Model Serving endpoint** for that version, a **review app** (a chat UI where maintenance experts rate answers) and **inference tables** (every request/response saved in Delta), with tracing to MLflow.
# MAGIC > Endpoints point to a **version**: after a promotion you deploy the new version; to roll back, you deploy the previous one.
# MAGIC >
# MAGIC > **What's new (worth mentioning):** for brand-new agents Databricks now also offers the **Agent Bricks CLI** (`agentbricks init / dev / deploy`, beta), which deploys to the Databricks agent runtime. The concepts are the same: code agent + tools + MLflow tracing + Unity Catalog.

# COMMAND ----------

from databricks import agents

champion_version = client.get_model_version_by_alias(AGENT_MODEL, "champion").version
try:
    deployment = agents.deploy(AGENT_MODEL, champion_version, scale_to_zero=True)
    print("endpoint:", deployment.endpoint_name)
    print("review app:", deployment.review_app_url)
except Exception as e:
    print("Deploy failed (in Free Edition this is usually the serving quota):", str(e)[:300])

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Recap: the agent flow in 10 lines
# MAGIC
# MAGIC | # | Step | Code | Who |
# MAGIC |---|---|---|---|
# MAGIC | 1 | Knowledge base | Delta table + `delta.enableChangeDataFeed = true` | Spark |
# MAGIC | 2 | Vector index | `AISearchClient().create_delta_sync_index_and_wait(...)` → `similarity_search` | AI Search (Vector Search) |
# MAGIC | 3 | Governed tool | `CREATE FUNCTION ... RETURNS TABLE` in Unity Catalog | Unity Catalog |
# MAGIC | 4 | Agent | `class MaintenanceAgent(ResponsesAgent)`: LLM + tool loop, `ModelConfig` | `mlflow` + your code |
# MAGIC | 5 | Tracing | automatic for `ResponsesAgent` + `SpanType.TOOL` / `RETRIEVER` spans | `mlflow` |
# MAGIC | 6 | Evaluate | `mlflow.genai.evaluate(...)` with trace scorer `used_a_tool` + LLM judges | `mlflow` |
# MAGIC | 7 | Log + register | `mlflow.pyfunc.log_model(python_model="agent.py", model_config=..., resources=[...], registered_model_name=...)` | `mlflow` |
# MAGIC | 8 | Champion vs challenger | load both by alias → same eval → `client.set_registered_model_alias(name, "champion", winner)` | `mlflow` + `client` |
# MAGIC | 9 | Deploy | `agents.deploy(name, version)` → endpoint + review app + inference tables | Mosaic AI Agent Framework |
# MAGIC | 10 | Monitor | same scorers on production traces; rollback = deploy the previous version | `mlflow` |
# MAGIC
# MAGIC **Say it in English (30 seconds):** *"I built a tool-calling agent with MLflow's ResponsesAgent. It has two governed tools: semantic search over the maintenance manuals with a Vector Search index synced from Delta, and a Unity Catalog SQL function over the live failure-risk predictions. Everything is traced, so I can see each tool call. The agent is logged as code with its config and the resources it needs, registered in Unity Catalog, and a new version is a challenger: I evaluate champion and challenger on the same dataset with code scorers and LLM judges, and only then move the champion alias. Then agents.deploy gives me the endpoint, a review app for domain experts and inference tables for monitoring."*
