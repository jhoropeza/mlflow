"""Maintenance agent for notebook 07.

A tool-calling agent built on MLflow's ResponsesAgent interface:
  - the LLM (Foundation Model API) decides which tool to call
  - search_manuals:            semantic search over maintenance manuals (AI Search / Vector Search index)
  - get_high_risk_transformers: calls a Unity Catalog SQL function over the alerts table

Settings (endpoint names, index, warehouse...) come from agent_config.yml through mlflow.models.ModelConfig,
so the same code runs in dev, staging and prod with a different config.
"""

import json
from typing import Any, Generator
from uuid import uuid4

import mlflow
from mlflow.entities import SpanType
from mlflow.models import ModelConfig
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)
from databricks.sdk import WorkspaceClient

try:  # the package was renamed from databricks-vectorsearch to databricks-ai-search
    from databricks.ai_search.client import AISearchClient as SearchClient
except ImportError:  # pragma: no cover
    from databricks.vector_search.client import VectorSearchClient as SearchClient

config = ModelConfig(development_config="agent_config.yml")
LLM_ENDPOINT = config.get("llm_endpoint")
SEARCH_ENDPOINT = config.get("search_endpoint")
SEARCH_INDEX = config.get("search_index")
WAREHOUSE_ID = config.get("warehouse_id")
RISK_FUNCTION = config.get("risk_function")
MAX_STEPS = 5

# The system prompt lives in the config too: changing it gives a new agent version without touching code
SYSTEM_PROMPT = config.get("system_prompt")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_manuals",
            "description": "Search the transformer maintenance manuals. Use it for procedures, thresholds and safety rules.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to look for in the manuals"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_high_risk_transformers",
            "description": "List transformers whose predicted failure probability is at least min_prob (0 to 1), highest first.",
            "parameters": {
                "type": "object",
                "properties": {"min_prob": {"type": "number", "description": "Minimum failure probability, e.g. 0.7"}},
                "required": ["min_prob"],
            },
        },
    },
]


class MaintenanceAgent(ResponsesAgent):
    def __init__(self):
        self.workspace = WorkspaceClient()
        self.llm = self.workspace.serving_endpoints.get_open_ai_client()
        self.index = SearchClient(disable_notice=True).get_index(
            endpoint_name=SEARCH_ENDPOINT, index_name=SEARCH_INDEX
        )

    # ---------- tools ----------
    @mlflow.trace(span_type=SpanType.RETRIEVER)
    def search_manuals(self, query: str) -> list[dict]:
        result = self.index.similarity_search(query_text=query, columns=["chunk_id", "text"], num_results=3)
        rows = result.get("result", {}).get("data_array", []) or []
        # Retriever format MLflow understands (lets the groundedness judge see the chunks)
        return [{"page_content": r[1], "metadata": {"doc_uri": r[0]}} for r in rows]

    @mlflow.trace(span_type=SpanType.TOOL)
    def get_high_risk_transformers(self, min_prob: float) -> list[dict]:
        response = self.workspace.statement_execution.execute_statement(
            warehouse_id=WAREHOUSE_ID,
            statement=f"SELECT * FROM {RISK_FUNCTION}({float(min_prob)})",
            wait_timeout="30s",
        )
        columns = [c.name for c in response.manifest.schema.columns]
        return [dict(zip(columns, row)) for row in (response.result.data_array or [])]

    def execute_tool(self, name: str, args: dict) -> str:
        if name == "search_manuals":
            docs = self.search_manuals(**args)
            return "\n".join(f"[{d['metadata']['doc_uri']}] {d['page_content']}" for d in docs) or "No results."
        if name == "get_high_risk_transformers":
            return json.dumps(self.get_high_risk_transformers(**args))
        return f"Unknown tool: {name}"

    # ---------- the agent loop (ResponsesAgent traces predict automatically) ----------
    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self.prep_msgs_for_cc_llm(
            [item.model_dump() for item in request.input]
        )
        outputs = []
        for _ in range(MAX_STEPS):
            response = self.llm.chat.completions.create(model=LLM_ENDPOINT, messages=messages, tools=TOOLS)
            message = response.choices[0].message
            if not message.tool_calls:  # the LLM answered: we're done
                outputs.append(self.create_text_output_item(text=message.content or "", id=str(uuid4())))
                break
            # The LLM wants tools: run each one and give it the results
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in message.tool_calls
                ],
            })
            for tc in message.tool_calls:
                result = self.execute_tool(tc.function.name, json.loads(tc.function.arguments or "{}"))
                outputs.append(self.create_function_call_item(
                    id=str(uuid4()), call_id=tc.id, name=tc.function.name, arguments=tc.function.arguments))
                outputs.append(self.create_function_call_output_item(call_id=tc.id, output=result))
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
        else:
            outputs.append(self.create_text_output_item(text="I could not finish in time.", id=str(uuid4())))
        return ResponsesAgentResponse(output=outputs)

    def predict_stream(self, request: ResponsesAgentRequest) -> Generator[ResponsesAgentStreamEvent, None, None]:
        for item in self.predict(request).output:
            yield ResponsesAgentStreamEvent(type="response.output_item.done", item=item)


mlflow.openai.autolog()
AGENT = MaintenanceAgent()
mlflow.models.set_model(AGENT)
