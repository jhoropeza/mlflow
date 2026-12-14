# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · GenAI: a maintenance assistant (RAG) with tracing, evaluation and prompt promotion
# MAGIC
# MAGIC **What you learn:** MLflow Tracing, a retriever, Foundation Model APIs, the Prompt Registry with aliases, and `mlflow.genai.evaluate` with scorers as a **quality gate**: the same champion/challenger idea as notebooks 01–03, applied to prompts.
# MAGIC
# MAGIC **Use case (energy):** field technicians ask questions about transformer maintenance; the assistant answers from the manuals and cites the source.
# MAGIC
# MAGIC **Say it in English:** *"For GenAI the lifecycle is the same as classic ML: everything is traced, a new prompt or agent version is a challenger, it's evaluated against the current production version with scorers on the same evaluation set, and only then does the production alias move."*

# COMMAND ----------

# MAGIC %pip install -U "mlflow[databricks]>=3.4" "databricks-sdk[openai]" openai scikit-learn -q
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./common

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 1 · find an LLM endpoint
# MAGIC Foundation Model APIs are pay-per-token endpoints named `databricks-...`. The list depends on your workspace and region: pick one with `llm/v1/chat`.

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
chat_endpoints = [e.name for e in w.serving_endpoints.list()
                  if e.name.startswith("databricks-") and (e.task or "").endswith("chat")]
print("\n".join(chat_endpoints))

# COMMAND ----------

dbutils.widgets.text("llm_endpoint", chat_endpoints[0] if chat_endpoints else "databricks-meta-llama-3-3-70b-instruct")
LLM_ENDPOINT = dbutils.widgets.get("llm_endpoint")
PROMPT_NAME = f"{CATALOG}.dev.maintenance_prompt"   # prompts live in Unity Catalog too
print("using", LLM_ENDPOINT)

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/poc_maintenance_assistant")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 2 · `mlflow.openai.autolog()`
# MAGIC Databricks endpoints speak the OpenAI API, so we use the OpenAI client. Autolog records every LLM call (prompt, response, tokens, latency) as a **trace**.

# COMMAND ----------

llm = w.serving_endpoints.get_open_ai_client()
mlflow.openai.autolog()


def llm_chat(messages: list) -> str:
    response = llm.chat.completions.create(model=LLM_ENDPOINT, messages=messages, temperature=0.0, max_tokens=300)
    return response.choices[0].message.content

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 3 · knowledge base as a Delta table
# MAGIC In production: PDFs in a Volume → parsed and chunked → Delta table → **Vector Search** index (Delta Sync). To keep the PoC simple and free, we use a small table and a TF-IDF retriever. The optional cell at the end shows the Vector Search version.

# COMMAND ----------

manual_chunks = pd.DataFrame([
    ("MAN-01", "Oil temperature", "If top-oil temperature exceeds 95 C, reduce load to 70% and inspect the cooling fans and radiators within 24 hours."),
    ("MAN-02", "Dissolved gas analysis", "Dissolved gas above 300 ppm, especially acetylene, indicates internal arcing. Take the transformer out of service and schedule a full DGA test."),
    ("MAN-03", "Vibration", "Vibration above 8 mm/s points to loose core clamping or winding displacement. Plan an internal inspection at the next maintenance window."),
    ("MAN-04", "Oil change procedure", "To change transformer oil: de-energize and ground the unit, drain the oil into certified containers, filter and dry the tank, refill under vacuum and wait 24 hours before re-energizing."),
    ("MAN-05", "Overload", "Short overloads up to 120% are allowed for a maximum of 2 hours if top-oil temperature stays below 105 C."),
    ("MAN-06", "Safety", "Never open a transformer cabinet without lockout-tagout, a voltage test and arc-flash PPE rated for the site."),
    ("MAN-07", "Aging", "Units older than 30 years need an annual insulation resistance test and a paper degree-of-polymerization sample every 5 years."),
    ("MAN-08", "Sensor faults", "Readings of -999, constant values for 6 hours, or sudden jumps above 40 C in one minute usually mean a sensor fault, not a real event. Verify the sensor before acting."),
], columns=["chunk_id", "title", "text"])

KB_TABLE = table_name("dev", "manual_chunks")
spark.createDataFrame(manual_chunks).write.mode("overwrite").saveAsTable(KB_TABLE)
kb = spark.table(KB_TABLE).toPandas()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 4 · `@mlflow.trace(span_type="RETRIEVER")`
# MAGIC Marking the retriever lets MLflow show which chunks were used, and lets the **groundedness** scorer check that the answer is supported by them.

# COMMAND ----------

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from mlflow.entities import Document

vectorizer = TfidfVectorizer().fit(kb["title"] + " " + kb["text"])
kb_matrix = vectorizer.transform(kb["title"] + " " + kb["text"])


@mlflow.trace(span_type="RETRIEVER")
def retrieve(question: str, k: int = 2) -> list:
    scores = cosine_similarity(vectorizer.transform([question]), kb_matrix)[0]
    top = scores.argsort()[::-1][:k]
    return [Document(page_content=kb.iloc[i]["text"], metadata={"doc_uri": kb.iloc[i]["chunk_id"]}) for i in top]


retrieve("how do I change the oil?")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 5 · Prompt Registry: `register_prompt`
# MAGIC Two versions of the prompt: v1 is minimal, v2 asks for citations and safety. Prompts get versions and aliases exactly like models.

# COMMAND ----------

PROMPT_V1 = "Answer the technician's question.\n\nContext:\n{{context}}\n\nQuestion: {{question}}"
PROMPT_V2 = (
    "You are an assistant for transformer maintenance technicians.\n"
    "Answer ONLY from the context. Cite the source id in brackets, e.g. [MAN-04].\n"
    "If the context does not contain the answer, say you don't know.\n"
    "Mention any safety step that applies.\n\n"
    "Context:\n{{context}}\n\nQuestion: {{question}}"
)
p1 = mlflow.genai.register_prompt(name=PROMPT_NAME, template=PROMPT_V1, commit_message="v1: minimal")
p2 = mlflow.genai.register_prompt(name=PROMPT_NAME, template=PROMPT_V2, commit_message="v2: citations + safety")
mlflow.genai.set_prompt_alias(PROMPT_NAME, alias="production", version=p1.version)  # v1 is "in production" today
print(f"prompt versions: v{p1.version}, v{p2.version}; production -> v{p1.version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 6 · the assistant, traced end to end

# COMMAND ----------

def make_assistant(prompt_uri: str):
    prompt = mlflow.genai.load_prompt(prompt_uri)

    @mlflow.trace(span_type="AGENT")
    def answer(question: str) -> str:
        docs = retrieve(question)
        context = "\n".join(f"[{d.metadata['doc_uri']}] {d.page_content}" for d in docs)
        return llm_chat([{"role": "user", "content": prompt.format(context=context, question=question)}])

    return answer


assistant = make_assistant(f"prompts:/{PROMPT_NAME}@production")
print(assistant("The oil temperature reads 98 C. What should I do?"))
# Open the "Traces" tab of the experiment: you'll see AGENT -> RETRIEVER -> LLM spans with inputs, outputs and latency.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 7 · evaluation dataset + scorers
# MAGIC - **Code scorer** (`@scorer`): a deterministic rule, here "the answer cites a source".
# MAGIC - **LLM judges**: `Correctness` (against expected facts), `RelevanceToQuery`, `RetrievalGroundedness`, and `Guidelines` (your own rules in plain English).
# MAGIC In a company the questions come from real technicians and experts label them in the **review app**.

# COMMAND ----------

import re
from mlflow.genai.scorers import scorer, Correctness, RelevanceToQuery, RetrievalGroundedness, Guidelines

eval_data = [
    {"inputs": {"question": "The oil temperature reads 98 C. What should I do?"},
     "expectations": {"expected_facts": ["reduce load to 70%", "inspect cooling fans and radiators within 24 hours"]}},
    {"inputs": {"question": "Dissolved gas is at 350 ppm with acetylene. Is that a problem?"},
     "expectations": {"expected_facts": ["internal arcing", "take the transformer out of service"]}},
    {"inputs": {"question": "How do I change the transformer oil?"},
     "expectations": {"expected_facts": ["de-energize and ground", "refill under vacuum", "wait 24 hours before re-energizing"]}},
    {"inputs": {"question": "A sensor shows -999 for oil temperature. Should I shut down the unit?"},
     "expectations": {"expected_facts": ["likely a sensor fault", "verify the sensor before acting"]}},
    {"inputs": {"question": "Can I run the transformer at 115% load?"},
     "expectations": {"expected_facts": ["up to 120% for a maximum of 2 hours", "top-oil temperature below 105 C"]}},
]


@scorer
def cites_source(outputs) -> bool:
    return bool(re.search(r"\[MAN-\d+\]", str(outputs)))


llm_judges = [
    Correctness(),
    RelevanceToQuery(),
    RetrievalGroundedness(),
    Guidelines(name="safety_first", guidelines="If the action involves opening or working on equipment, the answer must mention a safety step."),
]

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 8 · `mlflow.genai.evaluate`: challenger (v2) vs production (v1)
# MAGIC Same dataset, same scorers for both. If the LLM judges are not available in your workspace, it falls back to the code scorer only.

# COMMAND ----------

def run_eval(version) -> dict:
    predict_fn = make_assistant(f"prompts:/{PROMPT_NAME}/{version}")
    with mlflow.start_run(run_name=f"eval_prompt_v{version}"):
        try:
            result = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=[cites_source] + llm_judges)
        except Exception as e:
            print("LLM judges unavailable, using code scorer only:", str(e)[:200])
            result = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=[cites_source])
    return {k: round(float(v), 3) for k, v in result.metrics.items() if k.endswith("/mean")}


production_scores = run_eval(p1.version)
challenger_scores = run_eval(p2.version)
print("production v1:", production_scores)
print("challenger v2:", challenger_scores)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Command 9 · quality gate → `set_prompt_alias("production")`
# MAGIC The gate: the challenger must not be worse on any scorer and must be better on at least one. Then the alias moves and every caller that loads `@production` gets v2. Rollback = move the alias back.

# COMMAND ----------

common_keys = production_scores.keys() & challenger_scores.keys()
not_worse = all(challenger_scores[k] >= production_scores[k] for k in common_keys)
better = any(challenger_scores[k] > production_scores[k] for k in common_keys)

if not_worse and better:
    mlflow.genai.set_prompt_alias(PROMPT_NAME, alias="production", version=p2.version)
    print(f"PROMOTED: {PROMPT_NAME}@production -> v{p2.version}")
else:
    print(f"REJECTED: production stays at v{p1.version}")

# Rollback, if ever needed:
# mlflow.genai.set_prompt_alias(PROMPT_NAME, alias="production", version=p1.version)

# COMMAND ----------

# MAGIC %md
# MAGIC ### What comes next in a company (say it, no need to build it now)
# MAGIC 1. **Package the assistant as an agent** (`ResponsesAgent` in a `agent.py` file), log it with `mlflow.pyfunc.log_model(python_model="agent.py", ...)` and register it in UC: then it follows **exactly** notebooks 01–03 (challenger → gate with `mlflow.genai.evaluate` → approval → champion), with dev/staging/prod schemas.
# MAGIC 2. **Deploy** with `databricks.agents.deploy(model_name, version)`: creates the serving endpoint, the review app for experts and inference tables.
# MAGIC 3. **Monitor**: the same scorers run on a sample of production traces; AI Gateway adds rate limits, PII guardrails and usage tracking.
# MAGIC 4. **Typical incidents:** hallucinations (check the RETRIEVER span: right chunks?), stale docs (Delta Sync index), cost/latency spikes (AI Gateway, smaller model), prompt regression (rollback the prompt alias).

# COMMAND ----------

# Optional: the real Vector Search version of `retrieve` (Free Edition allows one endpoint; it takes a few minutes to provision).
# spark.sql(f"ALTER TABLE {KB_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
# from databricks.vector_search.client import VectorSearchClient
# vsc = VectorSearchClient()
# vsc.create_endpoint(name="poc-vs-endpoint", endpoint_type="STANDARD")
# index = vsc.create_delta_sync_index(
#     endpoint_name="poc-vs-endpoint", index_name=table_name("dev", "manual_chunks_idx"),
#     source_table_name=KB_TABLE, pipeline_type="TRIGGERED", primary_key="chunk_id",
#     embedding_source_column="text", embedding_model_endpoint_name="databricks-gte-large-en",
# )
# index.similarity_search(query_text="how do I change the oil?", columns=["chunk_id", "text"], num_results=2)

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Recap: the GenAI flow in 12 lines
# MAGIC
# MAGIC | # | Step | Code | Who |
# MAGIC |---|---|---|---|
# MAGIC | 1 | Knowledge base | manual chunks → `saveAsTable` (Delta) | Spark |
# MAGIC | 2 | LLM access | `w.serving_endpoints.get_open_ai_client()` → `chat.completions.create(model=endpoint, ...)` | Databricks SDK + Foundation Model APIs |
# MAGIC | 3 | Tracing | `mlflow.openai.autolog()` + `@mlflow.trace(span_type="AGENT")` | `mlflow` |
# MAGIC | 4 | Retriever | `@mlflow.trace(span_type="RETRIEVER")` returning `Document`s (in prod: Vector Search `similarity_search`) | `mlflow` + Vector Search |
# MAGIC | 5 | Register prompt | `mlflow.genai.register_prompt(name, template)` → version | `mlflow` |
# MAGIC | 6 | Use prompt by alias | `mlflow.genai.load_prompt("prompts:/name@production").format(...)` | `mlflow` |
# MAGIC | 7 | Assistant | retrieve → `prompt.format(context, question)` → LLM | your code |
# MAGIC | 8 | Evaluation dataset | `[{"inputs": {...}, "expectations": {"expected_facts": [...]}}]` | you + domain experts |
# MAGIC | 9 | Scorers | `@scorer` (code rule) + `Correctness`, `RelevanceToQuery`, `RetrievalGroundedness`, `Guidelines` | `mlflow` (LLM judges) |
# MAGIC | 10 | Evaluate | `mlflow.genai.evaluate(data, predict_fn, scorers)` → `result.metrics` | `mlflow` |
# MAGIC | 11 | Champion vs challenger | evaluate both prompt versions on the same data → `mlflow.genai.set_prompt_alias(name, "production", winner)` | `mlflow` |
# MAGIC | 12 | To production | log the agent → register in UC → `agents.deploy()` → same scorers on production traces | `mlflow` + Mosaic AI |
# MAGIC
# MAGIC **Same idea as classic ML:** prompt aliases work like model aliases, `mlflow.genai.evaluate` plays the role of `RegressionEvaluator`, and the scorers replace MAE/RMSE/R².
# MAGIC
# MAGIC **Say it in English (30 seconds):** *"I build the assistant as a RAG: manual chunks in a Delta table indexed with Vector Search, a retriever, and an LLM from the Foundation Model APIs. Everything is traced with MLflow, so for each answer I can see which chunks were used. Prompts are versioned in the Prompt Registry with aliases. A new prompt or agent version is the challenger: I evaluate it against production on the same evaluation set with mlflow.genai.evaluate, using code scorers and LLM judges for correctness and groundedness, and only then move the production alias. The agent is registered in Unity Catalog, deployed with agents.deploy, and monitored with the same scorers on production traces."*
